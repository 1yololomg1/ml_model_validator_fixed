"""
Central Message Bus
Thread-safe event dispatcher for coordinating all application components
"""

import queue
import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from threading import Lock, current_thread, main_thread
from datetime import datetime

from .event_types import EventType, Priority


@dataclass(order=True)
class Message:
    """
    Immutable message object with priority ordering.
    
    Messages are ordered by:
    1. Priority (lower number = higher priority)
    2. Timestamp (older messages first within same priority)
    
    Note: event_type is required and must be provided when creating messages.
    """
    # Required field (no default) - must come first in dataclass
    event_type: EventType = field(compare=False)
    
    # Fields for ordering (with defaults)
    priority: int = field(default=5, compare=True)
    timestamp: float = field(default_factory=time.time, compare=True)
    
    # Optional fields (with defaults)
    data: Any = field(default=None, compare=False)
    source: str = field(default=None, compare=False)
    message_id: str = field(default=None, compare=False)
    
    def __post_init__(self):
        if self.source is None:
            thread = current_thread()
            self.source = "main" if thread == main_thread() else thread.name
        
        if self.message_id is None:
            self.message_id = f"{self.event_type.name}_{id(self)}"
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for logging/debugging"""
        return {
            'message_id': self.message_id,
            'event_type': self.event_type.name,
            'priority': self.priority,
            'timestamp': datetime.fromtimestamp(self.timestamp).isoformat(),
            'source': self.source,
            'data_type': type(self.data).__name__ if self.data else None
        }


class MessageBus:
    """
    Thread-safe central message dispatcher.
    
    Core features:
    - Priority-based message handling
    - Automatic batching to prevent UI thrashing
    - Message history for debugging
    - Dead letter queue for failed messages
    - Statistics and monitoring
    - Graceful cancellation support
    
    Thread Safety:
    - All public methods are thread-safe
    - Messages are processed on the main thread
    - Background threads publish via thread-safe queue
    """
    
    def __init__(self, root, batch_size: int = 10, process_interval: int = 50):
        """
        Initialize message bus.
        
        Args:
            root: Tkinter root window (for main thread scheduling)
            batch_size: Maximum messages to process per cycle
            process_interval: Milliseconds between processing cycles
        """
        self.root = root
        self.batch_size = batch_size
        self.process_interval = process_interval
        
        # Message handling
        self.queue = queue.PriorityQueue()
        self.handlers: Dict[EventType, List[Callable]] = defaultdict(list)
        
        # History tracking (ring buffers)
        self.history: deque = deque(maxlen=1000)
        self.dead_letter_queue: deque = deque(maxlen=100)
        
        # State management
        self.running = True
        self.paused = False
        self.lock = Lock()
        
        # Statistics
        self.stats = {
            'messages_processed': 0,
            'messages_failed': 0,
            'messages_dropped': 0,
            'total_processing_time_ms': 0,
            'avg_processing_time_ms': 0,
            'messages_by_type': defaultdict(int),
            'messages_by_priority': defaultdict(int),
            'start_time': time.time()
        }
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("Message bus initialized")
        
        # Start processing loop
        self._start_processing()
    
    def subscribe(self, event_type: EventType, handler: Callable[[Any], None]) -> None:
        """
        Subscribe to an event type.
        
        Args:
            event_type: Event to listen for
            handler: Callback function(data) -> None
            
        Thread Safety: Yes
        """
        with self.lock:
            self.handlers[event_type].append(handler)
            self.logger.debug(f"Handler subscribed to {event_type.name}")
    
    def unsubscribe(self, event_type: EventType, handler: Callable) -> None:
        """
        Remove a handler subscription.
        
        Thread Safety: Yes
        """
        with self.lock:
            if handler in self.handlers[event_type]:
                self.handlers[event_type].remove(handler)
                self.logger.debug(f"Handler unsubscribed from {event_type.name}")
    
    def publish(
        self,
        event_type: EventType,
        data: Any = None,
        priority: Priority = Priority.NORMAL,
        source: str = None
    ) -> None:
        """
        Publish an event (thread-safe).
        
        Args:
            event_type: Type of event
            data: Event payload (should be immutable or thread-safe)
            priority: Message priority (Priority enum)
            source: Optional source identifier
            
        Thread Safety: Yes
        
        Example:
            bus.publish(
                EventType.ANALYSIS_COMPLETE,
                data={'accuracy': 0.95, 'grade': 'A'},
                priority=Priority.HIGH
            )
        """
        if not self.running:
            self.logger.warning(f"Cannot publish {event_type.name}: bus is shut down")
            return
        
        message = Message(
            priority=priority.value,
            event_type=event_type,
            data=data,
            source=source
        )
        
        try:
            self.queue.put(message)
            self.stats['messages_by_priority'][priority.name] += 1
            self.logger.debug(
                f"Published {event_type.name} "
                f"(priority={priority.name}, queue_size={self.queue.qsize()})"
            )
        except Exception as e:
            self.logger.error(f"Failed to publish message: {e}", exc_info=True)
            self.stats['messages_dropped'] += 1
    
    def _start_processing(self) -> None:
        """
        Start the message processing loop on main thread.
        
        This method schedules itself recursively using root.after()
        to process messages without blocking the UI.
        """
        if not self.running:
            return
        
        if not self.paused:
            self._process_batch()
        
        # Schedule next processing cycle
        self.root.after(self.process_interval, self._start_processing)
    
    def _process_batch(self) -> None:
        """
        Process up to batch_size messages.
        
        This prevents UI blocking by limiting messages per cycle.
        """
        processed = 0
        start_time = time.perf_counter()
        
        while processed < self.batch_size:
            try:
                message = self.queue.get_nowait()
                self._dispatch_message(message)
                processed += 1
            except queue.Empty:
                break
            except Exception as e:
                self.logger.error(f"Error processing message: {e}", exc_info=True)
        
        # Update statistics
        if processed > 0:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            self._update_stats(processed, elapsed_ms)
    
    def _dispatch_message(self, message: Message) -> None:
        """
        Dispatch message to all registered handlers.
        
        Handles exceptions in individual handlers to prevent
        one bad handler from breaking the entire system.
        """
        handlers = self.handlers.get(message.event_type, [])
        
        if not handlers:
            self.logger.debug(f"No handlers for {message.event_type.name}")
            return
        
        for handler in handlers:
            try:
                handler(message.data)
                self.history.append(message)
                self.stats['messages_by_type'][message.event_type.name] += 1
                
            except Exception as e:
                self.logger.error(
                    f"Handler error for {message.event_type.name}: {e}",
                    exc_info=True
                )
                self.dead_letter_queue.append({
                    'message': message.to_dict(),
                    'error': str(e),
                    'handler': f"{handler.__module__}.{handler.__name__}"
                })
                self.stats['messages_failed'] += 1
    
    def _update_stats(self, processed: int, elapsed_ms: float) -> None:
        """Update processing statistics"""
        self.stats['messages_processed'] += processed
        self.stats['total_processing_time_ms'] += elapsed_ms
        
        # Calculate moving average
        total = self.stats['messages_processed']
        if total > 0:
            self.stats['avg_processing_time_ms'] = (
                self.stats['total_processing_time_ms'] / total
            )
    
    def pause(self) -> None:
        """
        Pause message processing.
        
        Thread Safety: Yes
        """
        with self.lock:
            self.paused = True
            self.logger.info("Message bus paused")
    
    def resume(self) -> None:
        """
        Resume message processing.
        
        Thread Safety: Yes
        """
        with self.lock:
            self.paused = False
            self.logger.info("Message bus resumed")
    
    def clear_queue(self) -> int:
        """
        Clear all pending messages.
        
        Returns:
            Number of messages cleared
            
        Thread Safety: Yes
        """
        count = 0
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
                count += 1
            except queue.Empty:
                break
        
        if count > 0:
            self.logger.info(f"Cleared {count} messages from queue")
            self.stats['messages_dropped'] += count
        
        return count
    
    def get_stats(self) -> Dict:
        """
        Get current statistics.
        
        Returns:
            Dictionary with statistics
            
        Thread Safety: Yes
        """
        with self.lock:
            uptime_seconds = time.time() - self.stats['start_time']
            
            return {
                **self.stats,
                'queue_size': self.queue.qsize(),
                'dead_letters': len(self.dead_letter_queue),
                'is_paused': self.paused,
                'is_running': self.running,
                'uptime_seconds': round(uptime_seconds, 2),
                'messages_per_second': (
                    self.stats['messages_processed'] / uptime_seconds
                    if uptime_seconds > 0 else 0
                )
            }
    
    def get_recent_messages(self, count: int = 10) -> List[Dict]:
        """
        Get recent messages from history.
        
        Args:
            count: Number of messages to retrieve
            
        Returns:
            List of message dictionaries
            
        Thread Safety: Yes
        """
        with self.lock:
            recent = list(self.history)[-count:]
            return [msg.to_dict() for msg in recent]
    
    def get_dead_letters(self) -> List[Dict]:
        """
        Get messages that failed processing.
        
        Thread Safety: Yes
        """
        with self.lock:
            return list(self.dead_letter_queue)
    
    def shutdown(self) -> None:
        """
        Gracefully shutdown the message bus.
        
        Thread Safety: Yes
        """
        self.logger.info("Shutting down message bus...")
        
        with self.lock:
            self.running = False
        
        # Process any remaining messages
        remaining = self.queue.qsize()
        if remaining > 0:
            self.logger.info(f"Processing {remaining} remaining messages...")
            while not self.queue.empty():
                try:
                    message = self.queue.get_nowait()
                    self._dispatch_message(message)
                except queue.Empty:
                    break
        
        # Log final statistics
        stats = self.get_stats()
        self.logger.info(f"Message bus shutdown complete. Final stats: {stats}")
    
    def __repr__(self) -> str:
        """String representation for debugging"""
        return (
            f"MessageBus(queue_size={self.queue.qsize()}, "
            f"handlers={sum(len(h) for h in self.handlers.values())}, "
            f"processed={self.stats['messages_processed']}, "
            f"paused={self.paused})"
        )
