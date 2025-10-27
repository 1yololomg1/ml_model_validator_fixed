"""
Event Type Definitions
All possible events in the application for type-safe messaging
"""

from enum import Enum, auto


class EventType(Enum):
    """
    All possible events in the ML Model Validator application.
    
    Event naming convention:
    - OBJECT_ACTION_STATE
    - Example: FILE_LOAD_COMPLETE
    """
    
    # Application lifecycle
    APP_STARTUP = auto()
    APP_READY = auto()
    APP_SHUTDOWN = auto()
    
    # File operations
    FILE_SELECTED = auto()
    FILE_LOAD_STARTED = auto()
    FILE_LOAD_PROGRESS = auto()
    FILE_LOAD_COMPLETE = auto()
    FILE_LOAD_ERROR = auto()
    FILE_VALIDATION_STARTED = auto()
    FILE_VALIDATION_COMPLETE = auto()
    FILE_VALIDATION_ERROR = auto()
    
    # Data validation
    DATA_VALIDATION_STARTED = auto()
    DATA_VALIDATION_PROGRESS = auto()
    DATA_VALIDATION_COMPLETE = auto()
    DATA_VALIDATION_ERROR = auto()
    DATA_VALIDATED = auto()
    
    # Matrix conversion
    MATRIX_CONVERSION_STARTED = auto()
    MATRIX_CONVERSION_COMPLETE = auto()
    MATRIX_CONVERSION_ERROR = auto()
    
    # Statistical analysis
    ANALYSIS_STARTED = auto()
    ANALYSIS_PROGRESS = auto()
    ANALYSIS_METRICS_CALCULATED = auto()
    ANALYSIS_CHI_SQUARE_COMPLETE = auto()
    ANALYSIS_CRAMERS_V_COMPLETE = auto()
    ANALYSIS_COMPLETE = auto()
    ANALYSIS_ERROR = auto()
    ANALYSIS_CANCELLED = auto()
    
    # Grading
    GRADING_STARTED = auto()
    GRADING_COMPLETE = auto()
    GRADING_ERROR = auto()
    
    # Visualization
    VIZ_STARTED = auto()
    VIZ_PROGRESS = auto()
    VIZ_HEATMAP_COMPLETE = auto()
    VIZ_PIE_CHARTS_COMPLETE = auto()
    VIZ_RADAR_COMPLETE = auto()
    VIZ_ALL_COMPLETE = auto()
    VIZ_ERROR = auto()
    
    # Export
    EXPORT_STARTED = auto()
    EXPORT_PROGRESS = auto()
    EXPORT_COMPLETE = auto()
    EXPORT_ERROR = auto()
    
    # UI updates
    UI_STATUS_UPDATE = auto()
    UI_PROGRESS_UPDATE = auto()
    UI_ERROR_DISPLAY = auto()
    UI_WARNING_DISPLAY = auto()
    UI_SUCCESS_DISPLAY = auto()
    UI_INFO_DISPLAY = auto()
    UI_CLEAR_RESULTS = auto()
    UI_SHOW_RESULTS = auto()
    UI_ENABLE_CONTROLS = auto()
    UI_DISABLE_CONTROLS = auto()
    
    # State changes
    STATE_CHANGED = auto()
    STATE_IDLE = auto()
    STATE_BUSY = auto()
    STATE_ERROR = auto()
    
    # Process management
    PROCESS_STARTED = auto()
    PROCESS_COMPLETE = auto()
    PROCESS_ERROR = auto()
    PROCESS_CANCELLED = auto()


class Priority(Enum):
    """Message priority levels"""
    CRITICAL = 1  # Errors, critical alerts
    HIGH = 2      # Important state changes
    NORMAL = 5    # Regular operations
    LOW = 8       # Progress updates
    DEBUG = 10    # Debug information
