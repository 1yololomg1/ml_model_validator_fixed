"""
Logging Configuration
Centralized logging setup for the application
"""

import logging
import sys
from pathlib import Path
from datetime import datetime

from config import config


def setup_logger(name: str = None) -> logging.Logger:
    """
    Setup application logger with console and file handlers.
    
    Args:
        name: Logger name (default: root logger)
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    logger.setLevel(getattr(logging, config.LOG_LEVEL))
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        '%(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_formatter)
    
    # File handler
    log_file = config.paths.LOG_FILE
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(config.LOG_FORMAT, datefmt=config.LOG_DATE_FORMAT)
    file_handler.setFormatter(file_formatter)
    
    # Add handlers
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger


def log_exception(logger: logging.Logger, exc: Exception, context: str = ""):
    """
    Log an exception with context.
    
    Args:
        logger: Logger instance
        exc: Exception to log
        context: Additional context information
    """
    if context:
        logger.error(f"{context}: {exc}", exc_info=True)
    else:
        logger.error(f"Exception: {exc}", exc_info=True)
