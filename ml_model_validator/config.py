"""
ML Model Validator - Configuration
Professional-grade configuration management
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Tuple

@dataclass
class Paths:
    """Application paths"""
    APP_DIR: Path = Path.home() / ".ml_validator"
    LOG_FILE: Path = APP_DIR / "ml_validator.log"
    CACHE_DIR: Path = APP_DIR / "cache"
    EXPORT_DIR: Path = APP_DIR / "exports"
    
    def __post_init__(self):
        """Ensure directories exist"""
        for path in [self.APP_DIR, self.CACHE_DIR, self.EXPORT_DIR]:
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class MessageBusConfig:
    """Message bus configuration"""
    BATCH_SIZE: int = 10
    PROCESS_INTERVAL_MS: int = 50
    MAX_HISTORY: int = 1000
    MAX_DEAD_LETTERS: int = 100


@dataclass
class AnalysisConfig:
    """Analysis configuration"""
    MAX_WORKERS: int = 2
    PROCESS_TIMEOUT: int = 300  # 5 minutes
    MIN_SAMPLE_SIZE: int = 10
    MAX_CLASSES: int = 100


@dataclass
class GradingThresholds:
    """Grading system thresholds"""
    A: Dict[str, float] = None
    B: Dict[str, float] = None
    C: Dict[str, float] = None
    D: Dict[str, float] = None
    F: Dict[str, float] = None
    
    def __post_init__(self):
        self.A = {
            'accuracy': 0.95,
            'cramers_v': 0.80,
            'min_f1': 0.90,
            'p_value': 0.001
        }
        self.B = {
            'accuracy': 0.85,
            'cramers_v': 0.60,
            'min_f1': 0.80,
            'p_value': 0.01
        }
        self.C = {
            'accuracy': 0.75,
            'cramers_v': 0.40,
            'min_f1': 0.70,
            'p_value': 0.05
        }
        self.D = {
            'accuracy': 0.65,
            'cramers_v': 0.20,
            'min_f1': 0.60,
            'p_value': 0.10
        }
        self.F = {
            'accuracy': 0.00,
            'cramers_v': 0.00,
            'min_f1': 0.00,
            'p_value': 1.00
        }


@dataclass
class MetricWeights:
    """Weights for composite score calculation"""
    accuracy: float = 0.30
    cramers_v: float = 0.25
    min_f1: float = 0.25
    avg_precision: float = 0.10
    avg_recall: float = 0.10
    
    def __post_init__(self):
        """Validate weights sum to 1.0"""
        total = sum([
            self.accuracy,
            self.cramers_v,
            self.min_f1,
            self.avg_precision,
            self.avg_recall
        ])
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"Metric weights must sum to 1.0, got {total}")


@dataclass
class VisualizationConfig:
    """Visualization settings"""
    DPI: int = 300
    FIGURE_SIZE: Tuple[int, int] = (10, 8)
    HEATMAP_CMAP: str = "YlOrRd"
    FONT_SIZE: int = 10
    TITLE_SIZE: int = 14
    EXPORT_FORMAT: str = "png"


@dataclass
class UIConfig:
    """UI configuration"""
    WINDOW_TITLE: str = "ML Model Validator"
    WINDOW_SIZE: str = "1400x900"
    MIN_WINDOW_SIZE: Tuple[int, int] = (1200, 800)
    FONT_FAMILY: str = "Segoe UI"
    FONT_SIZE: int = 10
    PADDING: int = 10


class AppConfig:
    """Main application configuration"""
    
    def __init__(self):
        self.paths = Paths()
        self.message_bus = MessageBusConfig()
        self.analysis = AnalysisConfig()
        self.grading = GradingThresholds()
        self.metric_weights = MetricWeights()
        self.visualization = VisualizationConfig()
        self.ui = UIConfig()
        
        # Application metadata
        self.APP_NAME = "ML Model Validator"
        self.APP_VERSION = "1.0.0"
        self.APP_AUTHOR = "TraceSeis, Inc."
        
        # Logging configuration
        self.LOG_LEVEL = "INFO"
        self.LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        self.LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
        
        # Excel file configuration
        self.SUPPORTED_EXTENSIONS = ['.xlsx', '.xls', '.csv']
        self.MAX_FILE_SIZE_MB = 100
        
        # Export configuration
        self.EXPORT_FORMATS = ['Excel (.xlsx)', 'PDF Report', 'HTML Report', 'JSON']


# Global configuration instance
config = AppConfig()
