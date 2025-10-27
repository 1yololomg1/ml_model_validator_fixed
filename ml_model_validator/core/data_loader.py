"""
Data Loader
Excel file reading and initial validation
"""

import pandas as pd
import logging
from pathlib import Path
from typing import Tuple, List, Optional, Dict
import numpy as np

from config import config


class DataLoadError(Exception):
    """Raised when data loading fails"""
    pass


class DataLoader:
    """
    Handles loading data from Excel files.
    
    Supports:
    - Excel files (.xlsx, .xls)
    - CSV files (.csv)
    - Multi-sheet Excel files
    - Basic data validation
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def load_excel(self, file_path: str) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
        """
        Load Excel file and return all sheets.
        
        Args:
            file_path: Path to Excel file
            
        Returns:
            (sheet_data_dict, sheet_names)
            
        Raises:
            DataLoadError: If file cannot be loaded
        """
        path = Path(file_path)
        
        # Validate file exists
        if not path.exists():
            raise DataLoadError(f"File not found: {file_path}")
        
        # Validate file extension
        if path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
            raise DataLoadError(
                f"Unsupported file type: {path.suffix}. "
                f"Supported: {', '.join(config.SUPPORTED_EXTENSIONS)}"
            )
        
        # Validate file size
        file_size_mb = path.stat().st_size / (1024 * 1024)
        if file_size_mb > config.MAX_FILE_SIZE_MB:
            raise DataLoadError(
                f"File too large: {file_size_mb:.1f}MB. "
                f"Maximum: {config.MAX_FILE_SIZE_MB}MB"
            )
        
        try:
            if path.suffix.lower() == '.csv':
                # CSV files - single sheet
                df = pd.read_csv(file_path)
                sheet_data = {'Sheet1': df}
                sheet_names = ['Sheet1']
            else:
                # Excel files - may have multiple sheets
                excel_file = pd.ExcelFile(file_path)
                sheet_names = excel_file.sheet_names
                sheet_data = {}
                
                for sheet_name in sheet_names:
                    sheet_data[sheet_name] = pd.read_excel(
                        excel_file,
                        sheet_name=sheet_name
                    )
            
            self.logger.info(
                f"Loaded {file_path} with {len(sheet_names)} sheet(s): "
                f"{', '.join(sheet_names)}"
            )
            
            return sheet_data, sheet_names
            
        except Exception as e:
            self.logger.error(f"Failed to load {file_path}: {e}", exc_info=True)
            raise DataLoadError(f"Failed to load file: {e}")
    
    def validate_contingency_format(
        self,
        df: pd.DataFrame,
        require_columns: List[str] = None
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate that DataFrame is in contingency table format.
        
        Args:
            df: DataFrame to validate
            require_columns: Optional list of required column names
            
        Returns:
            (is_valid, error_message)
        """
        if df is None or df.empty:
            return False, "DataFrame is empty"
        
        # Check for minimum columns
        if len(df.columns) < 2:
            return False, "Need at least 2 columns (Actual, Predicted)"
        
        # Check for required columns if specified
        if require_columns:
            missing = [col for col in require_columns if col not in df.columns]
            if missing:
                return False, f"Missing required columns: {', '.join(missing)}"
        
        # Check for numeric data in count column (if present)
        # Typically: Actual, Predicted, Count
        if len(df.columns) >= 3:
            count_col = df.columns[2]
            if not pd.api.types.is_numeric_dtype(df[count_col]):
                return False, f"Count column '{count_col}' must be numeric"
            
            if (df[count_col] < 0).any():
                return False, "Count column cannot have negative values"
        
        # Check for null values
        if df.isnull().any().any():
            return False, "Data contains null values"
        
        return True, None
    
    def detect_contingency_columns(
        self,
        df: pd.DataFrame
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Auto-detect which columns are Actual, Predicted, and Count.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            (actual_col, predicted_col, count_col) or (None, None, None)
        """
        if df is None or df.empty or len(df.columns) < 2:
            return None, None, None
        
        columns = df.columns.tolist()
        actual_col = None
        predicted_col = None
        count_col = None
        
        # Look for columns with common names
        for col in columns:
            col_lower = str(col).lower()
            if 'actual' in col_lower or 'true' in col_lower or 'observed' in col_lower:
                actual_col = col
            elif 'predict' in col_lower or 'forecast' in col_lower or 'model' in col_lower:
                predicted_col = col
            elif 'count' in col_lower or 'frequency' in col_lower or 'n' == col_lower:
                count_col = col
        
        # If not found by name, use position heuristics
        if not actual_col:
            actual_col = columns[0]
        
        if not predicted_col:
            predicted_col = columns[1] if len(columns) > 1 else None
        
        if not count_col and len(columns) > 2:
            # Look for a numeric column that could be counts
            for col in columns[2:]:
                if pd.api.types.is_numeric_dtype(df[col]):
                    count_col = col
                    break
        
        self.logger.info(
            f"Detected columns - Actual: {actual_col}, "
            f"Predicted: {predicted_col}, Count: {count_col}"
        )
        
        return actual_col, predicted_col, count_col
    
    def preprocess_contingency_table(
        self,
        df: pd.DataFrame,
        actual_col: str,
        predicted_col: str,
        count_col: str = None
    ) -> pd.DataFrame:
        """
        Preprocess contingency table for analysis.
        
        Args:
            df: Input DataFrame
            actual_col: Name of actual values column
            predicted_col: Name of predicted values column
            count_col: Optional count column (if None, assumes each row is one observation)
            
        Returns:
            Cleaned DataFrame
            
        Raises:
            DataLoadError: If preprocessing fails
        """
        try:
            # Create a copy
            processed = df.copy()
            
            # If no count column, create one (each row is one observation)
            if count_col is None:
                processed['Count'] = 1
                count_col = 'Count'
            
            # Keep only required columns
            processed = processed[[actual_col, predicted_col, count_col]]
            
            # Rename for consistency
            processed.columns = ['Actual', 'Predicted', 'Count']
            
            # Convert to appropriate types
            processed['Actual'] = processed['Actual'].astype(str)
            processed['Predicted'] = processed['Predicted'].astype(str)
            processed['Count'] = pd.to_numeric(processed['Count'])
            
            # Remove null values
            processed = processed.dropna()
            
            # Remove zero counts
            processed = processed[processed['Count'] > 0]
            
            # Aggregate duplicate combinations
            processed = processed.groupby(
                ['Actual', 'Predicted'],
                as_index=False
            )['Count'].sum()
            
            # Validate minimum sample size
            total_samples = processed['Count'].sum()
            if total_samples < config.analysis.MIN_SAMPLE_SIZE:
                raise DataLoadError(
                    f"Insufficient data: {total_samples} samples. "
                    f"Minimum required: {config.analysis.MIN_SAMPLE_SIZE}"
                )
            
            self.logger.info(
                f"Preprocessed contingency table: {len(processed)} unique combinations, "
                f"{total_samples} total samples"
            )
            
            return processed
            
        except Exception as e:
            self.logger.error(f"Preprocessing failed: {e}", exc_info=True)
            raise DataLoadError(f"Failed to preprocess data: {e}")
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        Get summary statistics for a DataFrame.
        
        Args:
            df: DataFrame to summarize
            
        Returns:
            Dictionary with summary information
        """
        if df is None or df.empty:
            return {'error': 'No data'}
        
        summary = {
            'shape': df.shape,
            'rows': len(df),
            'columns': len(df.columns),
            'column_names': df.columns.tolist(),
            'column_types': df.dtypes.astype(str).to_dict(),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024 * 1024),
            'null_counts': df.isnull().sum().to_dict(),
            'has_nulls': df.isnull().any().any()
        }
        
        # Add numeric column statistics
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            summary['numeric_summary'] = df[numeric_cols].describe().to_dict()
        
        return summary
