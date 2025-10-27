"""
Pie Chart Generator
Visualizes class distributions
"""

import matplotlib.pyplot as plt
import matplotlib.figure
import pandas as pd
import numpy as np
from typing import Dict, Tuple
import logging

from config import config


class PieChartGenerator:
    """
    Generates pie charts for class distribution visualization.
    
    Creates charts showing:
    - Actual class distribution
    - Predicted class distribution
    - Comparison between actual and predicted
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.config = config.visualization
    
    def generate_distribution_charts(
        self,
        confusion_matrix: pd.DataFrame
    ) -> matplotlib.figure.Figure:
        """
        Generate pie charts showing actual vs predicted distributions.
        
        Args:
            confusion_matrix: Confusion matrix
            
        Returns:
            Figure with two pie charts
        """
        try:
            self.logger.info("Generating distribution pie charts")
            
            # Calculate distributions
            actual_counts = confusion_matrix.sum(axis=1)
            predicted_counts = confusion_matrix.sum(axis=0)
            
            # Create figure with two subplots
            fig, (ax1, ax2) = plt.subplots(
                1, 2,
                figsize=(14, 6),
                dpi=self.config.DPI
            )
            
            # Color palette
            colors = plt.cm.Set3(np.linspace(0, 1, len(confusion_matrix)))
            
            # Left: Actual distribution
            wedges1, texts1, autotexts1 = ax1.pie(
                actual_counts,
                labels=actual_counts.index,
                autopct='%1.1f%%',
                startangle=90,
                colors=colors,
                textprops={'fontsize': self.config.FONT_SIZE}
            )
            ax1.set_title(
                'Actual Class Distribution',
                fontsize=self.config.TITLE_SIZE,
                pad=20
            )
            
            # Right: Predicted distribution
            wedges2, texts2, autotexts2 = ax2.pie(
                predicted_counts,
                labels=predicted_counts.index,
                autopct='%1.1f%%',
                startangle=90,
                colors=colors,
                textprops={'fontsize': self.config.FONT_SIZE}
            )
            ax2.set_title(
                'Predicted Class Distribution',
                fontsize=self.config.TITLE_SIZE,
                pad=20
            )
            
            # Make percentage text bold
            for autotext in autotexts1 + autotexts2:
                autotext.set_color('white')
                autotext.set_weight('bold')
            
            # Add sample counts as legend
            total_actual = int(actual_counts.sum())
            total_predicted = int(predicted_counts.sum())
            
            fig.text(
                0.5,
                0.02,
                f'Total Samples: {total_actual}',
                ha='center',
                fontsize=self.config.FONT_SIZE + 1
            )
            
            plt.tight_layout()
            
            self.logger.info("Distribution pie charts generated successfully")
            
            return fig
            
        except Exception as e:
            self.logger.error(
                f"Pie chart generation failed: {e}",
                exc_info=True
            )
            raise
    
    def generate_per_class_accuracy_chart(
        self,
        per_class_metrics: Dict[str, Dict[str, float]]
    ) -> matplotlib.figure.Figure:
        """
        Generate pie chart showing distribution of per-class F1 scores.
        
        Args:
            per_class_metrics: Per-class metrics dictionary
            
        Returns:
            Figure with accuracy breakdown
        """
        try:
            self.logger.info("Generating per-class accuracy pie chart")
            
            # Extract data
            classes = list(per_class_metrics.keys())
            f1_scores = [metrics['f1'] for metrics in per_class_metrics.values()]
            supports = [metrics['support'] for metrics in per_class_metrics.values()]
            
            # Create figure
            fig, ax = plt.subplots(
                figsize=(10, 8),
                dpi=self.config.DPI
            )
            
            # Color code by performance
            colors = []
            for f1 in f1_scores:
                if f1 >= 0.90:
                    colors.append('#2ecc71')  # Green - excellent
                elif f1 >= 0.75:
                    colors.append('#f39c12')  # Orange - good
                elif f1 >= 0.60:
                    colors.append('#e67e22')  # Dark orange - moderate
                else:
                    colors.append('#e74c3c')  # Red - poor
            
            # Create pie chart
            wedges, texts, autotexts = ax.pie(
                supports,
                labels=[
                    f'{cls}\n(F1: {f1:.2f})'
                    for cls, f1 in zip(classes, f1_scores)
                ],
                autopct=lambda pct: f'{pct:.1f}%\n({int(pct/100 * sum(supports))} samples)',
                startangle=90,
                colors=colors,
                textprops={'fontsize': self.config.FONT_SIZE - 1}
            )
            
            # Bold percentage text
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_weight('bold')
            
            ax.set_title(
                'Class Distribution with F1 Scores',
                fontsize=self.config.TITLE_SIZE,
                pad=20
            )
            
            # Add legend for color coding
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='#2ecc71', label='Excellent (F1 ≥ 0.90)'),
                Patch(facecolor='#f39c12', label='Good (F1 ≥ 0.75)'),
                Patch(facecolor='#e67e22', label='Moderate (F1 ≥ 0.60)'),
                Patch(facecolor='#e74c3c', label='Poor (F1 < 0.60)')
            ]
            ax.legend(
                handles=legend_elements,
                loc='upper left',
                bbox_to_anchor=(1, 1),
                fontsize=self.config.FONT_SIZE
            )
            
            plt.tight_layout()
            
            self.logger.info("Per-class accuracy pie chart generated successfully")
            
            return fig
            
        except Exception as e:
            self.logger.error(
                f"Per-class accuracy chart generation failed: {e}",
                exc_info=True
            )
            raise
    
    def generate_all_pie_charts(
        self,
        confusion_matrix: pd.DataFrame,
        per_class_metrics: Dict[str, Dict[str, float]]
    ) -> Dict[str, matplotlib.figure.Figure]:
        """
        Generate all pie chart visualizations.
        
        Args:
            confusion_matrix: Confusion matrix
            per_class_metrics: Per-class metrics
            
        Returns:
            Dictionary of figure names to figures
        """
        try:
            charts = {}
            
            # Distribution charts
            charts['distribution'] = self.generate_distribution_charts(
                confusion_matrix
            )
            
            # Per-class accuracy chart
            charts['per_class_accuracy'] = self.generate_per_class_accuracy_chart(
                per_class_metrics
            )
            
            self.logger.info(f"Generated {len(charts)} pie charts")
            
            return charts
            
        except Exception as e:
            self.logger.error(
                f"Pie chart generation failed: {e}",
                exc_info=True
            )
            raise
