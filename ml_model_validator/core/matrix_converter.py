"""
Matrix Converter
Converts contingency tables to confusion matrices
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Optional, List

from config import config


class MatrixConversionError(Exception):
    """Raised when matrix conversion fails"""
    pass


class MatrixConverter:
    """
    Converts contingency tables to confusion matrices.
    
    Confusion Matrix Format:
    - Rows: Actual classes
    - Columns: Predicted classes
    - Values: Counts
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def contingency_to_confusion(
        self,
        contingency_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Convert contingency table to confusion matrix.
        
        Args:
            contingency_df: DataFrame with columns [Actual, Predicted, Count]
            
        Returns:
            Confusion matrix (rows=actual, columns=predicted)
            
        Raises:
            MatrixConversionError: If conversion fails
        """
        try:
            # Validate input
            if contingency_df is None or contingency_df.empty:
                raise MatrixConversionError("Contingency table is empty")
            
            required_cols = ['Actual', 'Predicted', 'Count']
            missing = [col for col in required_cols if col not in contingency_df.columns]
            if missing:
                raise MatrixConversionError(f"Missing columns: {', '.join(missing)}")
            
            # Create confusion matrix via pivot
            confusion = pd.pivot_table(
                contingency_df,
                values='Count',
                index='Actual',
                columns='Predicted',
                fill_value=0,
                aggfunc='sum'
            )
            
            # Get all unique classes
            all_classes = sorted(
                set(confusion.index) | set(confusion.columns),
                key=str
            )
            
            # Validate number of classes
            if len(all_classes) < 2:
                raise MatrixConversionError(
                    f"Need at least 2 classes, found {len(all_classes)}"
                )
            
            if len(all_classes) > config.analysis.MAX_CLASSES:
                raise MatrixConversionError(
                    f"Too many classes: {len(all_classes)}. "
                    f"Maximum: {config.analysis.MAX_CLASSES}"
                )
            
            # Ensure square matrix with same classes in rows and columns
            confusion = confusion.reindex(
                index=all_classes,
                columns=all_classes,
                fill_value=0
            )
            
            # Convert to integers
            confusion = confusion.astype(int)
            
            # Validate result
            is_valid, error = self.validate_confusion_matrix(confusion)
            if not is_valid:
                raise MatrixConversionError(f"Invalid confusion matrix: {error}")
            
            self.logger.info(
                f"Converted to {confusion.shape[0]}x{confusion.shape[1]} confusion matrix"
            )
            
            return confusion
            
        except MatrixConversionError:
            raise
        except Exception as e:
            self.logger.error(f"Matrix conversion failed: {e}", exc_info=True)
            raise MatrixConversionError(f"Conversion failed: {e}")
    
    def validate_confusion_matrix(
        self,
        matrix: pd.DataFrame
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate confusion matrix format.
        
        Args:
            matrix: Confusion matrix to validate
            
        Returns:
            (is_valid, error_message)
        """
        # Check it's a DataFrame
        if not isinstance(matrix, pd.DataFrame):
            return False, "Must be a pandas DataFrame"
        
        # Check shape
        if matrix.shape[0] != matrix.shape[1]:
            return False, f"Must be square, got shape {matrix.shape}"
        
        if matrix.shape[0] < 2:
            return False, "Must have at least 2 classes"
        
        # Check values
        if not np.all(matrix >= 0):
            return False, "All values must be non-negative"
        
        if not np.all(matrix.dtypes == int):
            return False, "All values must be integers"
        
        # Check not empty
        if matrix.sum().sum() == 0:
            return False, "Matrix cannot be all zeros"
        
        # Check index and columns match
        if not matrix.index.equals(matrix.columns):
            return False, "Row and column labels must match"
        
        return True, None
    
    def extract_binary_components(
        self,
        confusion_matrix: pd.DataFrame,
        positive_class: str = None
    ) -> dict:
        """
        Extract TP, TN, FP, FN for binary classification.
        
        Args:
            confusion_matrix: 2x2 confusion matrix
            positive_class: Which class is "positive" (default: first class)
            
        Returns:
            Dictionary with TP, TN, FP, FN, positive_class, negative_class
            
        Raises:
            MatrixConversionError: If not binary
        """
        if confusion_matrix.shape != (2, 2):
            raise MatrixConversionError(
                f"Binary components require 2x2 matrix, got {confusion_matrix.shape}"
            )
        
        classes = list(confusion_matrix.index)
        
        if positive_class is None:
            positive_class = classes[0]
        elif positive_class not in classes:
            raise MatrixConversionError(
                f"Positive class '{positive_class}' not in matrix classes: {classes}"
            )
        
        negative_class = [c for c in classes if c != positive_class][0]
        
        # Extract values
        TP = int(confusion_matrix.loc[positive_class, positive_class])
        FN = int(confusion_matrix.loc[positive_class, negative_class])
        FP = int(confusion_matrix.loc[negative_class, positive_class])
        TN = int(confusion_matrix.loc[negative_class, negative_class])
        
        return {
            'TP': TP,
            'TN': TN,
            'FP': FP,
            'FN': FN,
            'positive_class': positive_class,
            'negative_class': negative_class,
            'total': TP + TN + FP + FN
        }
    
    def get_class_distribution(
        self,
        confusion_matrix: pd.DataFrame
    ) -> dict:
        """
        Get actual and predicted class distributions.
        
        Args:
            confusion_matrix: Confusion matrix
            
        Returns:
            Dictionary with actual and predicted counts per class
        """
        actual_counts = confusion_matrix.sum(axis=1).to_dict()
        predicted_counts = confusion_matrix.sum(axis=0).to_dict()
        total = confusion_matrix.sum().sum()
        
        return {
            'actual': actual_counts,
            'predicted': predicted_counts,
            'total_samples': int(total),
            'num_classes': len(confusion_matrix)
        }
    
    def get_confusion_matrix_summary(
        self,
        confusion_matrix: pd.DataFrame
    ) -> dict:
        """
        Get comprehensive summary of confusion matrix.
        
        Args:
            confusion_matrix: Confusion matrix
            
        Returns:
            Dictionary with summary statistics
        """
        distribution = self.get_class_distribution(confusion_matrix)
        
        # Calculate basic metrics
        correct = np.trace(confusion_matrix.values)
        total = distribution['total_samples']
        accuracy = correct / total if total > 0 else 0
        
        # Calculate per-class accuracy
        per_class_correct = {}
        per_class_total = {}
        per_class_accuracy = {}
        
        for cls in confusion_matrix.index:
            correct_for_class = confusion_matrix.loc[cls, cls]
            total_for_class = distribution['actual'][cls]
            
            per_class_correct[cls] = int(correct_for_class)
            per_class_total[cls] = int(total_for_class)
            per_class_accuracy[cls] = (
                correct_for_class / total_for_class
                if total_for_class > 0 else 0
            )
        
        return {
            'shape': confusion_matrix.shape,
            'classes': list(confusion_matrix.index),
            'total_samples': total,
            'correct_predictions': int(correct),
            'incorrect_predictions': int(total - correct),
            'overall_accuracy': round(accuracy, 4),
            'class_distribution': distribution,
            'per_class_correct': per_class_correct,
            'per_class_total': per_class_total,
            'per_class_accuracy': per_class_accuracy,
            'is_balanced': self._check_balance(distribution['actual'])
        }
    
    def _check_balance(self, class_counts: dict, threshold: float = 0.3) -> bool:
        """
        Check if classes are reasonably balanced.
        
        Args:
            class_counts: Dictionary of class counts
            threshold: Maximum allowed ratio difference
            
        Returns:
            True if balanced, False otherwise
        """
        counts = list(class_counts.values())
        if not counts:
            return True
        
        min_count = min(counts)
        max_count = max(counts)
        
        if max_count == 0:
            return True
        
        ratio = min_count / max_count
        return ratio >= (1 - threshold)
    
    def to_normalized_matrix(
        self,
        confusion_matrix: pd.DataFrame,
        normalize: str = 'true'
    ) -> pd.DataFrame:
        """
        Convert confusion matrix to normalized version.
        
        Args:
            confusion_matrix: Input confusion matrix
            normalize: 'true' (by actual class), 'pred' (by predicted class),
                      or 'all' (by total)
            
        Returns:
            Normalized confusion matrix (values 0-1)
        """
        if normalize == 'true':
            # Normalize by row (actual class)
            row_sums = confusion_matrix.sum(axis=1)
            normalized = confusion_matrix.div(row_sums, axis=0)
        elif normalize == 'pred':
            # Normalize by column (predicted class)
            col_sums = confusion_matrix.sum(axis=0)
            normalized = confusion_matrix.div(col_sums, axis=1)
        elif normalize == 'all':
            # Normalize by total
            total = confusion_matrix.sum().sum()
            normalized = confusion_matrix / total
        else:
            raise ValueError(
                f"Invalid normalize value: {normalize}. "
                "Must be 'true', 'pred', or 'all'"
            )
        
        return normalized.fillna(0)
