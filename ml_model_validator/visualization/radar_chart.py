"""
Radar Chart Generator
Multi-metric visualization using radar/spider charts
"""

import matplotlib.pyplot as plt
import matplotlib.figure
import numpy as np
from typing import Dict, List
import logging

from config import config


class RadarChartGenerator:
    """
    Generates radar (spider) charts for multi-metric visualization.
    
    Shows model performance across multiple dimensions:
    - Accuracy
    - Precision (macro avg)
    - Recall (macro avg)
    - F1 Score (macro avg)
    - Cramer's V (association strength)
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.config = config.visualization
    
    def generate_metrics_radar(
        self,
        accuracy: float,
        cramers_v: float,
        aggregated_metrics: Dict[str, float]
    ) -> matplotlib.figure.Figure:
        """
        Generate radar chart showing overall model performance.
        
        Args:
            accuracy: Overall accuracy (0-1)
            cramers_v: Cramer's V statistic (0-1)
            aggregated_metrics: Dict with macro_precision, macro_recall, macro_f1
            
        Returns:
            Matplotlib figure
        """
        try:
            self.logger.info("Generating metrics radar chart")
            
            # Prepare data
            categories = [
                'Accuracy',
                'Precision\n(Macro)',
                'Recall\n(Macro)',
                'F1 Score\n(Macro)',
                "Cramer's V"
            ]
            
            values = [
                accuracy,
                aggregated_metrics.get('macro_precision', 0),
                aggregated_metrics.get('macro_recall', 0),
                aggregated_metrics.get('macro_f1', 0),
                cramers_v
            ]
            
            # Number of variables
            num_vars = len(categories)
            
            # Compute angle for each axis
            angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
            
            # Complete the circle
            values += values[:1]
            angles += angles[:1]
            
            # Create figure
            fig, ax = plt.subplots(
                figsize=(10, 10),
                subplot_kw=dict(projection='polar'),
                dpi=self.config.DPI
            )
            
            # Plot data
            ax.plot(angles, values, 'o-', linewidth=2, color='#3498db', label='Model Performance')
            ax.fill(angles, values, alpha=0.25, color='#3498db')
            
            # Add reference circles
            ax.set_ylim(0, 1)
            ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=self.config.FONT_SIZE - 2)
            
            # Set category labels
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(categories, fontsize=self.config.FONT_SIZE)
            
            # Add grid
            ax.grid(True, linestyle='--', alpha=0.7)
            
            # Add title
            ax.set_title(
                'Model Performance Metrics',
                fontsize=self.config.TITLE_SIZE,
                pad=20,
                y=1.08
            )
            
            # Add legend
            ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=self.config.FONT_SIZE)
            
            plt.tight_layout()
            
            self.logger.info("Metrics radar chart generated successfully")
            
            return fig
            
        except Exception as e:
            self.logger.error(
                f"Radar chart generation failed: {e}",
                exc_info=True
            )
            raise
    
    def generate_per_class_radar(
        self,
        per_class_metrics: Dict[str, Dict[str, float]],
        max_classes: int = 6
    ) -> matplotlib.figure.Figure:
        """
        Generate radar chart comparing multiple classes.
        
        Args:
            per_class_metrics: Per-class metrics dictionary
            max_classes: Maximum number of classes to display
            
        Returns:
            Matplotlib figure
        """
        try:
            self.logger.info("Generating per-class radar chart")
            
            # Limit to max_classes
            classes = list(per_class_metrics.keys())[:max_classes]
            
            # Metrics to compare
            metric_names = ['Precision', 'Recall', 'F1 Score', 'Specificity']
            num_vars = len(metric_names)
            
            # Compute angles
            angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
            angles += angles[:1]
            
            # Create figure
            fig, ax = plt.subplots(
                figsize=(12, 10),
                subplot_kw=dict(projection='polar'),
                dpi=self.config.DPI
            )
            
            # Color palette
            colors = plt.cm.Set2(np.linspace(0, 1, len(classes)))
            
            # Plot each class
            for idx, class_name in enumerate(classes):
                metrics = per_class_metrics[class_name]
                values = [
                    metrics['precision'],
                    metrics['recall'],
                    metrics['f1'],
                    metrics['specificity']
                ]
                values += values[:1]  # Complete the circle
                
                ax.plot(
                    angles,
                    values,
                    'o-',
                    linewidth=2,
                    label=f'{class_name} (n={metrics["support"]})',
                    color=colors[idx]
                )
                ax.fill(angles, values, alpha=0.15, color=colors[idx])
            
            # Configure axes
            ax.set_ylim(0, 1)
            ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_yticklabels(
                ['0.2', '0.4', '0.6', '0.8', '1.0'],
                fontsize=self.config.FONT_SIZE - 2
            )
            
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(metric_names, fontsize=self.config.FONT_SIZE)
            
            # Grid
            ax.grid(True, linestyle='--', alpha=0.7)
            
            # Title
            ax.set_title(
                'Per-Class Performance Comparison',
                fontsize=self.config.TITLE_SIZE,
                pad=20,
                y=1.08
            )
            
            # Legend
            ax.legend(
                loc='upper left',
                bbox_to_anchor=(1.2, 1.1),
                fontsize=self.config.FONT_SIZE - 1
            )
            
            if len(per_class_metrics) > max_classes:
                fig.text(
                    0.5,
                    0.02,
                    f'Showing top {max_classes} of {len(per_class_metrics)} classes',
                    ha='center',
                    fontsize=self.config.FONT_SIZE
                )
            
            plt.tight_layout()
            
            self.logger.info("Per-class radar chart generated successfully")
            
            return fig
            
        except Exception as e:
            self.logger.error(
                f"Per-class radar chart generation failed: {e}",
                exc_info=True
            )
            raise
    
    def generate_comparison_radar(
        self,
        accuracy: float,
        cramers_v: float,
        aggregated_metrics: Dict[str, float],
        target_grades: Dict[str, float] = None
    ) -> matplotlib.figure.Figure:
        """
        Generate radar chart comparing current performance to grade thresholds.
        
        Args:
            accuracy: Current accuracy
            cramers_v: Current Cramer's V
            aggregated_metrics: Current aggregated metrics
            target_grades: Optional grade thresholds to compare against
            
        Returns:
            Matplotlib figure
        """
        try:
            self.logger.info("Generating comparison radar chart")
            
            # Default to 'B' grade thresholds if not specified
            if target_grades is None:
                target_grades = {
                    'accuracy': config.grading.B['accuracy'],
                    'cramers_v': config.grading.B['cramers_v'],
                    'f1': config.grading.B['min_f1']
                }
            
            # Prepare data
            categories = ['Accuracy', 'Precision', 'Recall', 'F1 Score', "Cramer's V"]
            
            current_values = [
                accuracy,
                aggregated_metrics.get('macro_precision', 0),
                aggregated_metrics.get('macro_recall', 0),
                aggregated_metrics.get('macro_f1', 0),
                cramers_v
            ]
            
            target_values = [
                target_grades.get('accuracy', 0.85),
                target_grades.get('f1', 0.80),
                target_grades.get('f1', 0.80),
                target_grades.get('f1', 0.80),
                target_grades.get('cramers_v', 0.60)
            ]
            
            num_vars = len(categories)
            angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
            
            # Complete circle
            current_values += current_values[:1]
            target_values += target_values[:1]
            angles += angles[:1]
            
            # Create figure
            fig, ax = plt.subplots(
                figsize=(10, 10),
                subplot_kw=dict(projection='polar'),
                dpi=self.config.DPI
            )
            
            # Plot target threshold
            ax.plot(
                angles,
                target_values,
                'o--',
                linewidth=2,
                color='#95a5a6',
                label='Grade B Target',
                alpha=0.7
            )
            ax.fill(angles, target_values, alpha=0.1, color='#95a5a6')
            
            # Plot current performance
            ax.plot(
                angles,
                current_values,
                'o-',
                linewidth=2,
                color='#3498db',
                label='Current Performance'
            )
            ax.fill(angles, current_values, alpha=0.25, color='#3498db')
            
            # Configure axes
            ax.set_ylim(0, 1)
            ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_yticklabels(
                ['0.2', '0.4', '0.6', '0.8', '1.0'],
                fontsize=self.config.FONT_SIZE - 2
            )
            
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(categories, fontsize=self.config.FONT_SIZE)
            
            # Grid
            ax.grid(True, linestyle='--', alpha=0.7)
            
            # Title
            ax.set_title(
                'Performance vs. Target Metrics',
                fontsize=self.config.TITLE_SIZE,
                pad=20,
                y=1.08
            )
            
            # Legend
            ax.legend(
                loc='upper right',
                bbox_to_anchor=(1.3, 1.1),
                fontsize=self.config.FONT_SIZE
            )
            
            plt.tight_layout()
            
            self.logger.info("Comparison radar chart generated successfully")
            
            return fig
            
        except Exception as e:
            self.logger.error(
                f"Comparison radar chart generation failed: {e}",
                exc_info=True
            )
            raise
