"""
Grading System
A-F reliability grading for ML models based on multiple statistical metrics
"""

import logging
from typing import Dict, Tuple, List, Optional

from config import config


class GradingError(Exception):
    """Raised when grading fails"""
    pass


class ModelGradingSystem:
    """
    Assigns A-F reliability grades to ML classification models.
    
    Grading is based on:
    - Overall accuracy
    - Cramer's V (association strength)
    - Minimum F1 score across classes
    - Chi-square p-value
    - Average precision and recall
    
    Grade Meanings:
    - A: Outstanding (>95% accuracy, strong associations, excellent per-class performance)
    - B: Good (>85% accuracy, good associations, solid per-class performance)
    - C: Acceptable (>75% accuracy, moderate associations, acceptable per-class performance)
    - D: Poor (>65% accuracy, weak associations, poor per-class performance)
    - F: Failing (<65% accuracy or near-random performance)
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.thresholds = config.grading
        self.weights = config.metric_weights
    
    def calculate_grade(
        self,
        accuracy: float,
        cramers_v: float,
        per_class_metrics: Dict[str, Dict[str, float]],
        chi_square_p_value: float
    ) -> Tuple[str, Dict]:
        """
        Calculate reliability grade based on multiple metrics.
        
        Args:
            accuracy: Overall accuracy (0-1)
            cramers_v: Cramer's V statistic (0-1)
            per_class_metrics: Per-class precision, recall, F1
            chi_square_p_value: Chi-square test p-value
            
        Returns:
            (grade, details) where details contains:
                - composite_score: Weighted average score (0-1)
                - criteria_met: Which grade criteria were satisfied
                - weaknesses: List of identified weaknesses
                - recommendations: Actionable recommendations
                - grade_explanation: What the grade means
                
        Raises:
            GradingError: If grading fails
        """
        try:
            self.logger.info("Calculating reliability grade")
            
            # Extract aggregate metrics from per-class data
            f1_scores = [m['f1'] for m in per_class_metrics.values()]
            min_f1 = min(f1_scores) if f1_scores else 0.0
            max_f1 = max(f1_scores) if f1_scores else 0.0
            avg_precision = (
                sum(m['precision'] for m in per_class_metrics.values()) 
                / len(per_class_metrics)
            )
            avg_recall = (
                sum(m['recall'] for m in per_class_metrics.values()) 
                / len(per_class_metrics)
            )
            
            # Calculate composite score
            composite_score = self._calculate_composite_score(
                accuracy=accuracy,
                cramers_v=cramers_v,
                min_f1=min_f1,
                avg_precision=avg_precision,
                avg_recall=avg_recall
            )
            
            # Determine grade
            grade = self._determine_grade(
                accuracy=accuracy,
                cramers_v=cramers_v,
                min_f1=min_f1,
                chi_square_p_value=chi_square_p_value
            )
            
            # Identify weaknesses
            weaknesses = self._identify_weaknesses(
                accuracy=accuracy,
                cramers_v=cramers_v,
                min_f1=min_f1,
                chi_square_p_value=chi_square_p_value,
                per_class_metrics=per_class_metrics
            )
            
            # Generate recommendations
            recommendations = self._generate_recommendations(
                grade=grade,
                weaknesses=weaknesses,
                per_class_metrics=per_class_metrics
            )
            
            # Get criteria met for this grade
            criteria_met = self._get_criteria_met(
                grade=grade,
                accuracy=accuracy,
                cramers_v=cramers_v,
                min_f1=min_f1,
                chi_square_p_value=chi_square_p_value
            )
            
            details = {
                'composite_score': round(composite_score, 4),
                'metrics_used': {
                    'accuracy': round(accuracy, 4),
                    'cramers_v': round(cramers_v, 4),
                    'min_f1': round(min_f1, 4),
                    'max_f1': round(max_f1, 4),
                    'avg_precision': round(avg_precision, 4),
                    'avg_recall': round(avg_recall, 4),
                    'chi_square_p_value': chi_square_p_value
                },
                'criteria_met': criteria_met,
                'weaknesses': weaknesses,
                'recommendations': recommendations,
                'grade_explanation': self._get_grade_explanation(grade),
                'next_grade_requirements': self._get_next_grade_requirements(
                    grade, accuracy, cramers_v, min_f1, chi_square_p_value
                )
            }
            
            self.logger.info(
                f"Grade calculated: {grade} (composite score: {composite_score:.2f})"
            )
            
            return grade, details
            
        except Exception as e:
            self.logger.error(f"Grading failed: {e}", exc_info=True)
            raise GradingError(f"Failed to calculate grade: {e}")
    
    def _calculate_composite_score(
        self,
        accuracy: float,
        cramers_v: float,
        min_f1: float,
        avg_precision: float,
        avg_recall: float
    ) -> float:
        """Calculate weighted composite score"""
        score = (
            self.weights.accuracy * accuracy +
            self.weights.cramers_v * cramers_v +
            self.weights.min_f1 * min_f1 +
            self.weights.avg_precision * avg_precision +
            self.weights.avg_recall * avg_recall
        )
        return float(score)
    
    def _determine_grade(
        self,
        accuracy: float,
        cramers_v: float,
        min_f1: float,
        chi_square_p_value: float
    ) -> str:
        """
        Determine letter grade based on thresholds.
        
        All criteria for a grade must be met.
        """
        # Check each grade in descending order
        for grade in ['A', 'B', 'C', 'D', 'F']:
            thresholds = getattr(self.thresholds, grade)
            
            if (accuracy >= thresholds['accuracy'] and
                cramers_v >= thresholds['cramers_v'] and
                min_f1 >= thresholds['min_f1'] and
                chi_square_p_value <= thresholds['p_value']):
                return grade
        
        # Should never reach here, but default to F
        return 'F'
    
    def _identify_weaknesses(
        self,
        accuracy: float,
        cramers_v: float,
        min_f1: float,
        chi_square_p_value: float,
        per_class_metrics: Dict
    ) -> List[str]:
        """Identify specific weaknesses in the model"""
        weaknesses = []
        
        # Check overall accuracy
        if accuracy < 0.75:
            weaknesses.append(
                f"Low overall accuracy ({accuracy:.1%}) - "
                "consider collecting more training data or improving features"
            )
        elif accuracy < 0.85:
            weaknesses.append(
                f"Moderate accuracy ({accuracy:.1%}) - "
                "some improvement possible"
            )
        
        # Check Cramer's V
        if cramers_v < 0.40:
            weaknesses.append(
                f"Weak association strength (Cramer's V = {cramers_v:.2f}) - "
                "predictions only moderately better than random"
            )
        elif cramers_v < 0.60:
            weaknesses.append(
                f"Moderate association (Cramer's V = {cramers_v:.2f}) - "
                "room for improvement"
            )
        
        # Check minimum F1
        if min_f1 < 0.70:
            # Find the worst class
            worst_class = min(
                per_class_metrics.items(),
                key=lambda x: x[1]['f1']
            )
            weaknesses.append(
                f"Poor performance on '{worst_class[0]}' class "
                f"(F1 = {worst_class[1]['f1']:.2f}) - "
                "consider class-specific improvements or rebalancing"
            )
        elif min_f1 < 0.80:
            worst_class = min(
                per_class_metrics.items(),
                key=lambda x: x[1]['f1']
            )
            weaknesses.append(
                f"'{worst_class[0]}' class performance could be improved "
                f"(F1 = {worst_class[1]['f1']:.2f})"
            )
        
        # Check statistical significance
        if chi_square_p_value > 0.05:
            weaknesses.append(
                f"Not statistically significant (p = {chi_square_p_value:.4f}) - "
                "model may not be better than random guessing"
            )
        elif chi_square_p_value > 0.01:
            weaknesses.append(
                f"Weak statistical significance (p = {chi_square_p_value:.4f})"
            )
        
        # Check for imbalanced per-class performance
        f1_scores = [m['f1'] for m in per_class_metrics.values()]
        f1_std = (
            sum((f - sum(f1_scores)/len(f1_scores))**2 for f in f1_scores) 
            / len(f1_scores)
        ) ** 0.5
        
        if f1_std > 0.15:
            weaknesses.append(
                f"Inconsistent performance across classes "
                f"(F1 std dev = {f1_std:.2f}) - "
                "some classes perform much better than others"
            )
        
        return weaknesses
    
    def _generate_recommendations(
        self,
        grade: str,
        weaknesses: List[str],
        per_class_metrics: Dict
    ) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        if grade == 'A':
            recommendations.append(
                "✓ Excellent model reliability - safe for production deployment"
            )
            recommendations.append(
                "✓ Continue monitoring performance on new data"
            )
            return recommendations
        
        if grade == 'B':
            recommendations.append(
                "✓ Good model performance - suitable for most production use cases"
            )
            if weaknesses:
                recommendations.append(
                    "• Consider minor improvements before critical applications"
                )
        
        # Specific recommendations based on weaknesses
        if any('accuracy' in w.lower() for w in weaknesses):
            recommendations.extend([
                "• Collect more training data, especially for underrepresented scenarios",
                "• Try feature engineering to create more informative features",
                "• Consider ensemble methods or more sophisticated algorithms"
            ])
        
        if any('cramer' in w.lower() for w in weaknesses):
            recommendations.extend([
                "• Review feature selection - current features may have weak predictive power",
                "• Consider domain expert input for better features",
                "• Verify data quality and preprocessing steps"
            ])
        
        if any('class' in w.lower() for w in weaknesses):
            # Find problematic classes
            poor_classes = [
                name for name, metrics in per_class_metrics.items()
                if metrics['f1'] < 0.75
            ]
            if poor_classes:
                recommendations.append(
                    f"• Focus on improving {', '.join(poor_classes)} "
                    f"class(es) through:"
                )
                recommendations.extend([
                    "  - Collecting more samples for these classes",
                    "  - Using class weights or resampling techniques",
                    "  - Reviewing class definitions for clarity"
                ])
        
        if any('significant' in w.lower() for w in weaknesses):
            recommendations.extend([
                "• Verify data quality - ensure labels are correct",
                "• Check if the problem is actually predictable from available features",
                "• Consider if a different modeling approach is needed"
            ])
        
        if grade in ['D', 'F']:
            recommendations.insert(0,
                "⚠ WARNING: Model is not reliable enough for deployment"
            )
            recommendations.extend([
                "• Fundamental improvements needed before use in production",
                "• Consider starting over with different features or algorithm",
                "• Consult with domain experts to understand the problem better",
                "• Verify that the prediction task is feasible given available data"
            ])
        
        return recommendations
    
    def _get_criteria_met(
        self,
        grade: str,
        accuracy: float,
        cramers_v: float,
        min_f1: float,
        chi_square_p_value: float
    ) -> Dict[str, bool]:
        """Check which criteria are met for the assigned grade"""
        thresholds = getattr(self.thresholds, grade)
        
        return {
            'accuracy': accuracy >= thresholds['accuracy'],
            'cramers_v': cramers_v >= thresholds['cramers_v'],
            'min_f1': min_f1 >= thresholds['min_f1'],
            'p_value': chi_square_p_value <= thresholds['p_value']
        }
    
    def _get_grade_explanation(self, grade: str) -> str:
        """Get detailed explanation of what the grade means"""
        explanations = {
            'A': (
                "Outstanding: This model demonstrates excellent reliability with "
                ">95% accuracy, strong statistical associations, and consistent "
                "high performance across all classes. Safe for deployment in "
                "production systems."
            ),
            'B': (
                "Good: This model shows good reliability with >85% accuracy and "
                "solid performance across classes. Suitable for most production "
                "applications with appropriate monitoring."
            ),
            'C': (
                "Acceptable: This model has acceptable reliability with >75% accuracy. "
                "Usable in production with caution. Some classes may need improvement. "
                "Recommend ongoing evaluation and refinement."
            ),
            'D': (
                "Poor: This model shows poor reliability with >65% accuracy but "
                "significant weaknesses. Not recommended for production use without "
                "substantial improvements. Consider it a baseline that needs work."
            ),
            'F': (
                "Failing: This model is not reliable for deployment. Performance is "
                "at or near random guessing levels. Fundamental changes are needed - "
                "different features, more data, better algorithm, or verification that "
                "the task is actually predictable."
            )
        }
        return explanations.get(grade, "Unknown grade")
    
    def _get_next_grade_requirements(
        self,
        current_grade: str,
        accuracy: float,
        cramers_v: float,
        min_f1: float,
        chi_square_p_value: float
    ) -> Optional[Dict]:
        """Show what's needed to reach the next grade"""
        if current_grade == 'A':
            return None  # Already at the top
        
        grade_order = ['F', 'D', 'C', 'B', 'A']
        current_idx = grade_order.index(current_grade)
        next_grade = grade_order[current_idx + 1]
        next_thresholds = getattr(self.thresholds, next_grade)
        
        gaps = {}
        
        if accuracy < next_thresholds['accuracy']:
            gap = next_thresholds['accuracy'] - accuracy
            gaps['accuracy'] = {
                'current': round(accuracy, 4),
                'needed': next_thresholds['accuracy'],
                'gap': round(gap, 4),
                'gap_percent': round(gap * 100, 2)
            }
        
        if cramers_v < next_thresholds['cramers_v']:
            gaps['cramers_v'] = {
                'current': round(cramers_v, 4),
                'needed': next_thresholds['cramers_v'],
                'gap': round(next_thresholds['cramers_v'] - cramers_v, 4)
            }
        
        if min_f1 < next_thresholds['min_f1']:
            gaps['min_f1'] = {
                'current': round(min_f1, 4),
                'needed': next_thresholds['min_f1'],
                'gap': round(next_thresholds['min_f1'] - min_f1, 4)
            }
        
        if chi_square_p_value > next_thresholds['p_value']:
            gaps['p_value'] = {
                'current': chi_square_p_value,
                'needed': next_thresholds['p_value'],
                'note': 'Need more statistically significant results'
            }
        
        return {
            'next_grade': next_grade,
            'gaps': gaps,
            'summary': (
                f"To reach grade {next_grade}, you need to improve: "
                f"{', '.join(gaps.keys())}"
            ) if gaps else f"Grade {next_grade} requirements already met!"
        }
