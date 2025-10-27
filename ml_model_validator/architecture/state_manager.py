"""
Application State Manager
Centralized state management with change notifications via message bus
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from enum import Enum, auto
from threading import Lock
import pandas as pd
import logging

from .event_types import EventType, Priority


class AppState(Enum):
    """Application states"""
    IDLE = auto()
    LOADING_FILE = auto()
    VALIDATING_DATA = auto()
    CONVERTING_MATRIX = auto()
    ANALYZING = auto()
    GRADING = auto()
    GENERATING_VISUALIZATIONS = auto()
    EXPORTING = auto()
    ERROR = auto()
    CANCELLED = auto()


@dataclass
class AnalysisResults:
    """Container for analysis results"""
    # Statistical tests
    chi_square_statistic: Optional[float] = None
    chi_square_pvalue: Optional[float] = None
    chi_square_dof: Optional[int] = None
    cramers_v: Optional[float] = None
    
    # Overall metrics
    accuracy: Optional[float] = None
    total_samples: Optional[int] = None
    
    # Per-class metrics
    per_class_metrics: Optional[Dict[str, Dict[str, float]]] = None
    
    # Aggregated metrics
    macro_precision: Optional[float] = None
    macro_recall: Optional[float] = None
    macro_f1: Optional[float] = None
    weighted_precision: Optional[float] = None
    weighted_recall: Optional[float] = None
    weighted_f1: Optional[float] = None
    
    # Grading
    reliability_grade: Optional[str] = None
    composite_score: Optional[float] = None
    grade_details: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'statistical_tests': {
                'chi_square': self.chi_square_statistic,
                'p_value': self.chi_square_pvalue,
                'degrees_of_freedom': self.chi_square_dof,
                'cramers_v': self.cramers_v
            },
            'overall_metrics': {
                'accuracy': self.accuracy,
                'total_samples': self.total_samples
            },
            'per_class_metrics': self.per_class_metrics,
            'aggregated_metrics': {
                'macro_precision': self.macro_precision,
                'macro_recall': self.macro_recall,
                'macro_f1': self.macro_f1,
                'weighted_precision': self.weighted_precision,
                'weighted_recall': self.weighted_recall,
                'weighted_f1': self.weighted_f1
            },
            'grading': {
                'grade': self.reliability_grade,
                'composite_score': self.composite_score,
                'details': self.grade_details
            }
        }


@dataclass
class VisualizationData:
    """Container for visualization objects"""
    heatmap_figure: Optional[Any] = None
    pie_charts: Optional[Dict[str, Any]] = None
    radar_chart: Optional[Any] = None
    
    def has_visualizations(self) -> bool:
        """Check if any visualizations are available"""
        return any([
            self.heatmap_figure is not None,
            self.pie_charts is not None,
            self.radar_chart is not None
        ])
    
    def clear(self) -> None:
        """Clear all visualizations"""
        self.heatmap_figure = None
        self.pie_charts = None
        self.radar_chart = None


@dataclass
class ApplicationState:
    """
    Central application state.
    
    This class holds all application data in one place,
    making state management predictable and testable.
    """
    
    # Current state
    state: AppState = AppState.IDLE
    
    # File information
    current_file_path: Optional[str] = None
    current_file_name: Optional[str] = None
    sheet_names: List[str] = field(default_factory=list)
    selected_sheet: Optional[str] = None
    
    # Data
    raw_data: Optional[pd.DataFrame] = None
    contingency_table: Optional[pd.DataFrame] = None
    confusion_matrix: Optional[pd.DataFrame] = None
    expected_frequencies: Optional[pd.DataFrame] = None
    
    # Analysis results
    results: AnalysisResults = field(default_factory=AnalysisResults)
    
    # Visualizations
    visualizations: VisualizationData = field(default_factory=VisualizationData)
    
    # Progress tracking
    progress_percent: float = 0.0
    progress_message: str = "Ready"
    
    # Status
    status_message: str = "Ready"
    is_busy: bool = False
    
    # Error handling
    last_error: Optional[str] = None
    error_traceback: Optional[str] = None
    error_details: Optional[Dict[str, Any]] = None
    
    def clear_all(self) -> None:
        """Clear all state"""
        self.state = AppState.IDLE
        self.current_file_path = None
        self.current_file_name = None
        self.sheet_names = []
        self.selected_sheet = None
        self.raw_data = None
        self.contingency_table = None
        self.confusion_matrix = None
        self.expected_frequencies = None
        self.results = AnalysisResults()
        self.visualizations.clear()
        self.progress_percent = 0.0
        self.progress_message = "Ready"
        self.status_message = "Ready"
        self.is_busy = False
        self.last_error = None
        self.error_traceback = None
        self.error_details = None
    
    def clear_results(self) -> None:
        """Clear analysis results but keep file data"""
        self.confusion_matrix = None
        self.expected_frequencies = None
        self.results = AnalysisResults()
        self.visualizations.clear()
        self.progress_percent = 0.0
        self.last_error = None
        self.error_traceback = None
        self.error_details = None
    
    def is_ready_for_analysis(self) -> bool:
        """Check if we have data ready for analysis"""
        return (
            self.contingency_table is not None and
            not self.is_busy and
            self.state not in [AppState.ERROR, AppState.ANALYZING]
        )
    
    def has_results(self) -> bool:
        """Check if analysis results are available"""
        return (
            self.confusion_matrix is not None and
            self.results.reliability_grade is not None
        )


class StateManager:
    """
    Thread-safe application state manager.
    
    Manages state updates and notifies listeners via message bus.
    All state modifications should go through this manager.
    """
    
    def __init__(self, message_bus):
        """
        Initialize state manager.
        
        Args:
            message_bus: MessageBus instance for notifications
        """
        self.state = ApplicationState()
        self.bus = message_bus
        self._lock = Lock()
        self.logger = logging.getLogger(__name__)
        
        self.logger.info("State manager initialized")
    
    def update(self, **kwargs) -> None:
        """
        Update state attributes and notify listeners.
        
        Args:
            **kwargs: State attributes to update
            
        Thread Safety: Yes
        
        Example:
            state_mgr.update(
                state=AppState.ANALYZING,
                progress_percent=45,
                progress_message="Computing metrics..."
            )
        """
        with self._lock:
            changes = {}
            
            for key, value in kwargs.items():
                if hasattr(self.state, key):
                    old_value = getattr(self.state, key)
                    setattr(self.state, key, value)
                    changes[key] = {'old': old_value, 'new': value}
                else:
                    self.logger.warning(f"Unknown state attribute: {key}")
            
            if changes:
                self.logger.debug(f"State updated: {list(changes.keys())}")
                
                # Notify of state change
                self.bus.publish(
                    EventType.STATE_CHANGED,
                    data={
                        'changes': changes,
                        'state': self.get_snapshot()
                    },
                    priority=Priority.NORMAL
                )
                
                # Publish specific state transitions
                if 'state' in changes:
                    new_state = changes['state']['new']
                    if new_state == AppState.IDLE:
                        self.bus.publish(EventType.STATE_IDLE, priority=Priority.NORMAL)
                    elif new_state in [AppState.ANALYZING, AppState.LOADING_FILE, 
                                       AppState.GENERATING_VISUALIZATIONS]:
                        self.bus.publish(EventType.STATE_BUSY, priority=Priority.NORMAL)
                    elif new_state == AppState.ERROR:
                        self.bus.publish(EventType.STATE_ERROR, priority=Priority.HIGH)
    
    def get(self) -> ApplicationState:
        """
        Get current state.
        
        Returns:
            Current application state
            
        Thread Safety: Yes
        Note: Returns the actual state object. For thread-safety across
              threads, use get_snapshot() instead.
        """
        with self._lock:
            return self.state
    
    def get_snapshot(self) -> Dict[str, Any]:
        """
        Get a thread-safe snapshot of current state.
        
        Returns:
            Dictionary representation of state
            
        Thread Safety: Yes
        """
        with self._lock:
            return {
                'state': self.state.state.name,
                'file_info': {
                    'path': self.state.current_file_path,
                    'name': self.state.current_file_name,
                    'sheets': self.state.sheet_names,
                    'selected_sheet': self.state.selected_sheet
                },
                'has_data': self.state.contingency_table is not None,
                'has_results': self.state.has_results(),
                'progress': {
                    'percent': self.state.progress_percent,
                    'message': self.state.progress_message
                },
                'status': {
                    'message': self.state.status_message,
                    'is_busy': self.state.is_busy,
                    'has_error': self.state.last_error is not None
                },
                'results_summary': {
                    'grade': self.state.results.reliability_grade,
                    'accuracy': self.state.results.accuracy,
                    'cramers_v': self.state.results.cramers_v
                } if self.state.has_results() else None
            }
    
    def set_busy(self, message: str = "Processing...") -> None:
        """
        Set application to busy state.
        
        Thread Safety: Yes
        """
        self.update(
            is_busy=True,
            status_message=message
        )
    
    def set_idle(self, message: str = "Ready") -> None:
        """
        Set application to idle state.
        
        Thread Safety: Yes
        """
        self.update(
            state=AppState.IDLE,
            is_busy=False,
            status_message=message,
            progress_percent=0.0
        )
    
    def set_error(self, error_message: str, traceback: str = None, 
                  details: Dict = None) -> None:
        """
        Set error state.
        
        Args:
            error_message: Human-readable error message
            traceback: Optional error traceback
            details: Optional additional error details
            
        Thread Safety: Yes
        """
        with self._lock:
            self.state.state = AppState.ERROR
            self.state.is_busy = False
            self.state.last_error = error_message
            self.state.error_traceback = traceback
            self.state.error_details = details or {}
            self.state.status_message = f"Error: {error_message}"
        
        self.logger.error(f"Application error: {error_message}")
        
        self.bus.publish(
            EventType.UI_ERROR_DISPLAY,
            data={
                'message': error_message,
                'traceback': traceback,
                'details': details
            },
            priority=Priority.CRITICAL
        )
    
    def clear_error(self) -> None:
        """
        Clear error state.
        
        Thread Safety: Yes
        """
        self.update(
            state=AppState.IDLE,
            last_error=None,
            error_traceback=None,
            error_details=None
        )
    
    def update_progress(self, percent: float, message: str = None) -> None:
        """
        Update progress.
        
        Args:
            percent: Progress percentage (0-100)
            message: Optional progress message
            
        Thread Safety: Yes
        """
        updates = {'progress_percent': max(0, min(100, percent))}
        if message:
            updates['progress_message'] = message
        
        self.update(**updates)
        
        self.bus.publish(
            EventType.UI_PROGRESS_UPDATE,
            data={
                'percent': percent,
                'message': message
            },
            priority=Priority.LOW
        )
    
    def clear_all(self) -> None:
        """
        Clear all state.
        
        Thread Safety: Yes
        """
        with self._lock:
            self.state.clear_all()
        
        self.bus.publish(
            EventType.UI_CLEAR_RESULTS,
            priority=Priority.NORMAL
        )
        
        self.logger.info("All state cleared")
    
    def clear_results(self) -> None:
        """
        Clear results but keep file data.
        
        Thread Safety: Yes
        """
        with self._lock:
            self.state.clear_results()
        
        self.bus.publish(
            EventType.UI_CLEAR_RESULTS,
            priority=Priority.NORMAL
        )
        
        self.logger.info("Results cleared")
    
    def __repr__(self) -> str:
        """String representation for debugging"""
        with self._lock:
            return (
                f"StateManager(state={self.state.state.name}, "
                f"busy={self.state.is_busy}, "
                f"has_results={self.state.has_results()})"
            )
