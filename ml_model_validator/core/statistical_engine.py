"""
Statistical Engine
Comprehensive statistical analysis and metric calculation
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple, Optional
import logging


class StatisticalAnalysisError(Exception):
    """Raised when statistical analysis fails"""
    pass


class StatisticalEngine:
    """
    Performs statistical analysis on confusion matrices.
    
    Calculates:
    - Chi-square test of independence
    - Cramer's V association strength
    - Accuracy metrics (overall and per-class)
    - Precision, Recall, F1-score (per-class and aggregated)
    - Specificity (per-class)
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def calculate_chi_square(
        self,
        confusion_matrix: pd.DataFrame
    ) -> Tuple[float, float, int, pd.DataFrame]:
        """
        Perform Chi-square test of independence.
        
        Tests whether predicted values are independent of actual values.
        A significant result (low p-value) indicates the model performs
        better than random guessing.
        
        Args:
            confusion_matrix: Confusion matrix
            
        Returns:
            (chi2_statistic, p_value, degrees_of_freedom, expected_frequencies)
            
        Raises:
            StatisticalAnalysisError: If calculation fails
        """
        try:
            chi2, p_value, dof, expected = stats.chi2_contingency(
                confusion_matrix.values
            )
            
            expected_df = pd.DataFrame(
                expected,
                index=confusion_matrix.index,
                columns=confusion_matrix.columns
            )
            
            self.logger.info(
                f"Chi-square test: χ²={chi2:.4f}, p={p_value:.4e}, "
                f"df={dof}"
            )
            
            return float(chi2), float(p_value), int(dof), expected_df
            
        except Exception as e:
            self.logger.error(f"Chi-square calculation failed: {e}", exc_info=True)
            raise StatisticalAnalysisError(f"Chi-square test failed: {e}")
    
    def calculate_cramers_v(
        self,
        confusion_matrix: pd.DataFrame
    ) -> float:
        """
        Calculate Cramer's V statistic.
        
        Cramer's V measures the strength of association between
        categorical variables (actual vs predicted).
        
        Range: [0, 1]
        - 0: No association (random predictions)
        - 1: Perfect association (perfect predictions)
        
        Interpretation guidelines:
        - 0.00-0.10: Negligible
        - 0.10-0.20: Weak
        - 0.20-0.40: Moderate
        - 0.40-0.60: Relatively strong
        - 0.60-0.80: Strong
        - 0.80-1.00: Very strong
        
        Formula: V = sqrt(χ² / (n * (k-1)))
        where n = sample size, k = min(rows, cols)
        
        Args:
            confusion_matrix: Confusion matrix
            
        Returns:
            Cramer's V value (0.0 to 1.0)
            
        Raises:
            StatisticalAnalysisError: If calculation fails
        """
        try:
            chi2, _, _, _ = stats.chi2_contingency(confusion_matrix.values)
            n = confusion_matrix.sum().sum()
            min_dim = min(confusion_matrix.shape) - 1
            
            if min_dim == 0 or n == 0:
                raise StatisticalAnalysisError("Invalid matrix dimensions for Cramer's V")
            
            cramers_v = np.sqrt(chi2 / (n * min_dim))
            
            self.logger.info(f"Cramer's V = {cramers_v:.4f}")
            
            return float(cramers_v)
            
        except StatisticalAnalysisError:
            raise
        except Exception as e:
            self.logger.error(f"Cramer's V calculation failed: {e}", exc_info=True)
            raise StatisticalAnalysisError(f"Cramer's V calculation failed: {e}")
    
    def calculate_overall_accuracy(
        self,
        confusion_matrix: pd.DataFrame
    ) -> float:
        """
        Calculate overall accuracy.
        
        Accuracy = Correct Predictions / Total Predictions
        
        Args:
            confusion_matrix: Confusion matrix
            
        Returns:
            Accuracy (0.0 to 1.0)
        """
        correct = np.trace(confusion_matrix.values)
        total = confusion_matrix.sum().sum()
        
        return float(correct / total) if total > 0 else 0.0
    
    def calculate_per_class_metrics(
        self,
        confusion_matrix: pd.DataFrame
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate precision, recall, F1, and specificity for each class.
        
        For multi-class problems, each class is treated as:
        - TP: Correctly predicted as this class
        - FP: Incorrectly predicted as this class
        - FN: This class incorrectly predicted as another class
        - TN: Other classes correctly not predicted as this class
        
        Args:
            confusion_matrix: Confusion matrix
            
        Returns:
            Dictionary mapping class names to metrics:
            {
                'Class_A': {
                    'precision': 0.85,
                    'recall': 0.90,
                    'f1': 0.87,
                    'specificity': 0.95,
                    'support': 100
                },
                ...
            }
        """
        classes = list(confusion_matrix.index)
        metrics = {}
        
        for class_label in classes:
            # True Positives: diagonal element for this class
            TP = confusion_matrix.loc[class_label, class_label]
            
            # False Positives: sum of column minus TP
            # (predicted as this class but actually other classes)
            FP = confusion_matrix[class_label].sum() - TP
            
            # False Negatives: sum of row minus TP
            # (actually this class but predicted as other classes)
            FN = confusion_matrix.loc[class_label].sum() - TP
            
            # True Negatives: total minus (TP + FP + FN)
            # (other classes correctly not predicted as this class)
            total = confusion_matrix.sum().sum()
            TN = total - (TP + FP + FN)
            
            # Calculate metrics
            precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            f1 = (
                2 * (precision * recall) / (precision + recall)
                if (precision + recall) > 0 else 0.0
            )
            specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
            
            metrics[class_label] = {
                'precision': round(float(precision), 4),
                'recall': round(float(recall), 4),
                'f1': round(float(f1), 4),
                'specificity': round(float(specificity), 4),
                'support': int(TP + FN),  # Actual count of this class
                'TP': int(TP),
                'FP': int(FP),
                'FN': int(FN),
                'TN': int(TN)
            }
        
        self.logger.info(f"Calculated metrics for {len(classes)} classes")
        
        return metrics
    
    def calculate_aggregated_metrics(
        self,
        per_class_metrics: Dict[str, Dict[str, float]]
    ) -> Dict[str, float]:
        """
        Calculate macro and weighted average metrics.
        
        Macro average: Simple average across classes (treats all classes equally)
        Weighted average: Weighted by support (gives more weight to larger classes)
        
        Args:
            per_class_metrics: Per-class metrics from calculate_per_class_metrics()
            
        Returns:
            Dictionary with macro and weighted averages for precision, recall, F1
        """
        if not per_class_metrics:
            return {}
        
        # Extract values
        precisions = [m['precision'] for m in per_class_metrics.values()]
        recalls = [m['recall'] for m in per_class_metrics.values()]
        f1_scores = [m['f1'] for m in per_class_metrics.values()]
        supports = [m['support'] for m in per_class_metrics.values()]
        
        total_support = sum(supports)
        
        # Macro averages (unweighted)
        macro_precision = sum(precisions) / len(precisions)
        macro_recall = sum(recalls) / len(recalls)
        macro_f1 = sum(f1_scores) / len(f1_scores)
        
        # Weighted averages
        weighted_precision = sum(
            p * s for p, s in zip(precisions, supports)
        ) / total_support if total_support > 0 else 0
        
        weighted_recall = sum(
            r * s for r, s in zip(recalls, supports)
        ) / total_support if total_support > 0 else 0
        
        weighted_f1 = sum(
            f * s for f, s in zip(f1_scores, supports)
        ) / total_support if total_support > 0 else 0
        
        # Find min/max F1 scores
        min_f1 = min(f1_scores)
        max_f1 = max(f1_scores)
        
        return {
            'macro_precision': round(float(macro_precision), 4),
            'macro_recall': round(float(macro_recall), 4),
            'macro_f1': round(float(macro_f1), 4),
            'weighted_precision': round(float(weighted_precision), 4),
            'weighted_recall': round(float(weighted_recall), 4),
            'weighted_f1': round(float(weighted_f1), 4),
            'min_f1': round(float(min_f1), 4),
            'max_f1': round(float(max_f1), 4)
        }
    
    def perform_complete_analysis(
        self,
        confusion_matrix: pd.DataFrame
    ) -> Dict:
        """
        Perform complete statistical analysis.
        
        Args:
            confusion_matrix: Confusion matrix
            
        Returns:
            Dictionary with all analysis results
            
        Raises:
            StatisticalAnalysisError: If analysis fails
        """
        try:
            self.logger.info("Starting complete statistical analysis")
            
            # Chi-square test
            chi2, p_value, dof, expected_freq = self.calculate_chi_square(
                confusion_matrix
            )
            
            # Cramer's V
            cramers_v = self.calculate_cramers_v(confusion_matrix)
            
            # Overall accuracy
            accuracy = self.calculate_overall_accuracy(confusion_matrix)
            
            # Per-class metrics
            per_class = self.calculate_per_class_metrics(confusion_matrix)
            
            # Aggregated metrics
            aggregated = self.calculate_aggregated_metrics(per_class)
            
            # Total samples
            total_samples = int(confusion_matrix.sum().sum())
            
            results = {
                'chi_square': {
                    'statistic': chi2,
                    'p_value': p_value,
                    'degrees_of_freedom': dof,
                    'expected_frequencies': expected_freq,
                    'is_significant': p_value < 0.05
                },
                'cramers_v': {
                    'value': cramers_v,
                    'interpretation': self._interpret_cramers_v(cramers_v)
                },
                'accuracy': {
                    'overall': accuracy,
                    'percentage': round(accuracy * 100, 2)
                },
                'per_class_metrics': per_class,
                'aggregated_metrics': aggregated,
                'sample_info': {
                    'total_samples': total_samples,
                    'num_classes': len(confusion_matrix),
                    'class_names': list(confusion_matrix.index)
                }
            }
            
            self.logger.info("Complete statistical analysis finished successfully")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Complete analysis failed: {e}", exc_info=True)
            raise StatisticalAnalysisError(f"Analysis failed: {e}")
    
    def _interpret_cramers_v(self, value: float) -> str:
        """
        Interpret Cramer's V value.
        
        Args:
            value: Cramer's V value (0-1)
            
        Returns:
            Interpretation string
        """
        if value < 0.10:
            return "Negligible association"
        elif value < 0.20:
            return "Weak association"
        elif value < 0.40:
            return "Moderate association"
        elif value < 0.60:
            return "Relatively strong association"
        elif value < 0.80:
            return "Strong association"
        else:
            return "Very strong association"
