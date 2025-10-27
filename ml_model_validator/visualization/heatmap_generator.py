"""
Confusion Matrix Heatmap Generator
Professional visualization of confusion matrices
"""

import matplotlib.pyplot as plt
import matplotlib.figure
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional, Tuple
import logging

from config import config


class HeatmapGenerator:
    """
    Generates professional confusion matrix heatmaps.
    
    Features:
    - Color-coded cells showing prediction accuracy
    - Annotations with counts and percentages
    - Normalized and non-normalized views
    - High-resolution export-ready figures
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.config = config.visualization
    
    def generate_heatmap(
        self,
        confusion_matrix: pd.DataFrame,
        normalize: bool = False,
        title: str = "Confusion Matrix"
    ) -> matplotlib.figure.Figure:
        """
        Generate confusion matrix heatmap.
        
        Args:
            confusion_matrix: Confusion matrix to visualize
            normalize: If True, show percentages instead of counts
            title: Figure title
            
        Returns:
            Matplotlib figure
        """
        try:
            self.logger.info(f"Generating heatmap (normalize={normalize})")
            
            # Create figure
            fig, ax = plt.subplots(
                figsize=self.config.FIGURE_SIZE,
                dpi=self.config.DPI
            )
            
            # Prepare data
            if normalize:
                # Normalize by row (actual class)
                data = confusion_matrix.div(
                    confusion_matrix.sum(axis=1),
                    axis=0
                )
                fmt = '.2%'
                cbar_label = 'Percentage'
            else:
                data = confusion_matrix
                fmt = 'd'
                cbar_label = 'Count'
            
            # Create heatmap
            sns.heatmap(
                data,
                annot=True,
                fmt=fmt,
                cmap=self.config.HEATMAP_CMAP,
                cbar_kws={'label': cbar_label},
                square=True,
                linewidths=0.5,
                linecolor='white',
                ax=ax,
                vmin=0,
                vmax=None if not normalize else 1.0
            )
            
            # Set labels
            ax.set_xlabel('Predicted Class', fontsize=self.config.FONT_SIZE + 2)
            ax.set_ylabel('Actual Class', fontsize=self.config.FONT_SIZE + 2)
            ax.set_title(title, fontsize=self.config.TITLE_SIZE, pad=20)
            
            # Rotate labels for readability
            ax.set_xticklabels(
                ax.get_xticklabels(),
                rotation=45,
                ha='right',
                fontsize=self.config.FONT_SIZE
            )
            ax.set_yticklabels(
                ax.get_yticklabels(),
                rotation=0,
                fontsize=self.config.FONT_SIZE
            )
            
            # Add diagonal emphasis (correct predictions)
            for i in range(len(confusion_matrix)):
                ax.add_patch(plt.Rectangle(
                    (i, i),
                    1,
                    1,
                    fill=False,
                    edgecolor='darkgreen',
                    linewidth=2.5
                ))
            
            # Tight layout
            plt.tight_layout()
            
            self.logger.info("Heatmap generated successfully")
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Heatmap generation failed: {e}", exc_info=True)
            raise
    
    def generate_comparison_heatmap(
        self,
        confusion_matrix: pd.DataFrame,
        title: str = "Confusion Matrix Analysis"
    ) -> matplotlib.figure.Figure:
        """
        Generate side-by-side comparison of counts and percentages.
        
        Args:
            confusion_matrix: Confusion matrix
            title: Overall figure title
            
        Returns:
            Figure with two heatmaps
        """
        try:
            self.logger.info("Generating comparison heatmap")
            
            # Create figure with two subplots
            fig, (ax1, ax2) = plt.subplots(
                1, 2,
                figsize=(self.config.FIGURE_SIZE[0] * 1.8, self.config.FIGURE_SIZE[1]),
                dpi=self.config.DPI
            )
            
            # Left: Counts
            sns.heatmap(
                confusion_matrix,
                annot=True,
                fmt='d',
                cmap=self.config.HEATMAP_CMAP,
                cbar_kws={'label': 'Count'},
                square=True,
                linewidths=0.5,
                linecolor='white',
                ax=ax1
            )
            ax1.set_xlabel('Predicted', fontsize=self.config.FONT_SIZE + 2)
            ax1.set_ylabel('Actual', fontsize=self.config.FONT_SIZE + 2)
            ax1.set_title('Counts', fontsize=self.config.TITLE_SIZE)
            ax1.set_xticklabels(
                ax1.get_xticklabels(),
                rotation=45,
                ha='right'
            )
            
            # Right: Percentages
            normalized = confusion_matrix.div(
                confusion_matrix.sum(axis=1),
                axis=0
            )
            sns.heatmap(
                normalized,
                annot=True,
                fmt='.1%',
                cmap=self.config.HEATMAP_CMAP,
                cbar_kws={'label': 'Percentage'},
                square=True,
                linewidths=0.5,
                linecolor='white',
                ax=ax2,
                vmin=0,
                vmax=1.0
            )
            ax2.set_xlabel('Predicted', fontsize=self.config.FONT_SIZE + 2)
            ax2.set_ylabel('Actual', fontsize=self.config.FONT_SIZE + 2)
            ax2.set_title('Percentages (by Actual Class)', fontsize=self.config.TITLE_SIZE)
            ax2.set_xticklabels(
                ax2.get_xticklabels(),
                rotation=45,
                ha='right'
            )
            
            # Overall title
            fig.suptitle(
                title,
                fontsize=self.config.TITLE_SIZE + 2,
                y=1.02
            )
            
            plt.tight_layout()
            
            self.logger.info("Comparison heatmap generated successfully")
            
            return fig
            
        except Exception as e:
            self.logger.error(
                f"Comparison heatmap generation failed: {e}",
                exc_info=True
            )
            raise
    
    def add_accuracy_annotation(
        self,
        fig: matplotlib.figure.Figure,
        accuracy: float
    ) -> matplotlib.figure.Figure:
        """
        Add overall accuracy annotation to figure.
        
        Args:
            fig: Matplotlib figure
            accuracy: Overall accuracy (0-1)
            
        Returns:
            Modified figure
        """
        # Add text box with accuracy
        fig.text(
            0.99,
            0.01,
            f'Overall Accuracy: {accuracy:.1%}',
            ha='right',
            va='bottom',
            fontsize=self.config.FONT_SIZE + 2,
            bbox=dict(
                boxstyle='round',
                facecolor='wheat',
                alpha=0.5
            )
        )
        
        return fig
