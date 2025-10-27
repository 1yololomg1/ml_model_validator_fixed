"""
Analysis Worker
Process-based worker for heavy statistical analysis and visualization generation
"""

import pandas as pd
from typing import Dict, Any
import logging

from core import (
    MatrixConverter,
    StatisticalEngine,
    ModelGradingSystem
)
from visualization import (
    HeatmapGenerator,
    PieChartGenerator,
    RadarChartGenerator
)


def run_complete_analysis(contingency_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Run complete analysis in a separate process.
    
    This function is designed to be called via multiprocessing.Process
    to avoid blocking the main thread/UI.
    
    Args:
        contingency_df: Contingency table DataFrame
        
    Returns:
        Dictionary with all analysis results and visualizations
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting complete analysis in worker process")
    
    try:
        results = {}
        
        # Step 1: Convert to confusion matrix
        converter = MatrixConverter()
        confusion_matrix = converter.contingency_to_confusion(contingency_df)
        results['confusion_matrix'] = confusion_matrix
        results['matrix_summary'] = converter.get_confusion_matrix_summary(confusion_matrix)
        
        # Step 2: Statistical analysis
        stats_engine = StatisticalEngine()
        analysis_results = stats_engine.perform_complete_analysis(confusion_matrix)
        results['statistical_analysis'] = analysis_results
        
        # Step 3: Grading
        grading_system = ModelGradingSystem()
        grade, grade_details = grading_system.calculate_grade(
            accuracy=analysis_results['accuracy']['overall'],
            cramers_v=analysis_results['cramers_v']['value'],
            per_class_metrics=analysis_results['per_class_metrics'],
            chi_square_p_value=analysis_results['chi_square']['p_value']
        )
        results['grade'] = grade
        results['grade_details'] = grade_details
        
        # Step 4: Generate visualizations
        heatmap_gen = HeatmapGenerator()
        pie_gen = PieChartGenerator()
        radar_gen = RadarChartGenerator()
        
        visualizations = {}
        
        # Heatmap
        visualizations['heatmap'] = heatmap_gen.generate_heatmap(
            confusion_matrix,
            normalize=False,
            title=f"Confusion Matrix (Grade: {grade})"
        )
        
        # Heatmap with accuracy annotation
        visualizations['heatmap'] = heatmap_gen.add_accuracy_annotation(
            visualizations['heatmap'],
            analysis_results['accuracy']['overall']
        )
        
        # Comparison heatmap
        visualizations['heatmap_comparison'] = heatmap_gen.generate_comparison_heatmap(
            confusion_matrix,
            title=f"Confusion Matrix Analysis (Grade: {grade})"
        )
        
        # Pie charts
        pie_charts = pie_gen.generate_all_pie_charts(
            confusion_matrix,
            analysis_results['per_class_metrics']
        )
        visualizations.update(pie_charts)
        
        # Radar chart
        visualizations['radar_metrics'] = radar_gen.generate_metrics_radar(
            accuracy=analysis_results['accuracy']['overall'],
            cramers_v=analysis_results['cramers_v']['value'],
            aggregated_metrics=analysis_results['aggregated_metrics']
        )
        
        # Per-class radar (if not too many classes)
        if len(confusion_matrix) <= 8:
            visualizations['radar_per_class'] = radar_gen.generate_per_class_radar(
                analysis_results['per_class_metrics']
            )
        
        # Comparison radar
        visualizations['radar_comparison'] = radar_gen.generate_comparison_radar(
            accuracy=analysis_results['accuracy']['overall'],
            cramers_v=analysis_results['cramers_v']['value'],
            aggregated_metrics=analysis_results['aggregated_metrics']
        )
        
        results['visualizations'] = visualizations
        
        logger.info(f"Complete analysis finished successfully. Grade: {grade}")
        
        return results
        
    except Exception as e:
        logger.error(f"Analysis worker failed: {e}", exc_info=True)
        raise
