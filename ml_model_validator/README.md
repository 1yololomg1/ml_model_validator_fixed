# ML Model Validator

Professional-grade statistical validation and reliability grading tool for machine learning classification models.

## Overview

ML Model Validator provides comprehensive statistical analysis of classification model performance through:

- **Confusion Matrix Analysis**: Automatic conversion from contingency tables
- **Statistical Tests**: Chi-square test of independence and Cramer's V association strength
- **Performance Metrics**: Accuracy, precision, recall, F1-score, specificity (overall and per-class)
- **Reliability Grading**: A-F letter grades based on multiple statistical criteria
- **Professional Visualizations**: Heatmaps, pie charts, and radar charts
- **Actionable Recommendations**: Specific guidance for model improvement

## Features

### Statistical Analysis
- Chi-square test of independence with p-values
- Cramer's V association strength measurement
- Per-class precision, recall, F1-score, and specificity
- Macro and weighted aggregated metrics
- Comprehensive confusion matrix analysis

### Reliability Grading System
- **Grade A**: Outstanding (>95% accuracy, strong associations, excellent per-class performance)
- **Grade B**: Good (>85% accuracy, good associations, solid performance)
- **Grade C**: Acceptable (>75% accuracy, moderate associations)
- **Grade D**: Poor (>65% accuracy, weak associations)
- **Grade F**: Failing (near-random performance)

### Architecture
- Message bus system for thread-safe UI updates
- Process-based analysis to avoid UI blocking
- Comprehensive error handling and logging
- Professional code structure following industry standards

## Installation

### Requirements
- Python 3.8 or higher
- Windows, macOS, or Linux

### Setup

1. **Clone or download this repository**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   python main.py
   ```

## Usage

### Input File Format

The application accepts Excel files (.xlsx, .xls) or CSV files containing contingency tables with the following structure:

| Actual | Predicted | Count |
|--------|-----------|-------|
| Class1 | Class1    | 50    |
| Class1 | Class2    | 10    |
| Class2 | Class1    | 5     |
| Class2 | Class2    | 35    |

**Column names** can vary - the application auto-detects columns containing:
- Actual/true/observed values
- Predicted/forecast values
- Count/frequency values (optional - if missing, each row is treated as one observation)

### Step-by-Step

1. **Launch the application:**
   ```bash
   python main.py
   ```

2. **Load your data:**
   - Click "Browse..." button
   - Select your Excel/CSV file containing the contingency table
   - The application will automatically detect and validate the format

3. **Run analysis:**
   - Click "Analyze Model" button
   - The application will:
     * Convert contingency table to confusion matrix
     * Calculate all statistical metrics
     * Assign reliability grade
     * Generate visualizations
     * Provide recommendations

4. **Review results:**
   - **Summary Tab**: Overall grade, key metrics, and composite score
   - **Detailed Metrics Tab**: Per-class performance breakdown
   - **Recommendations Tab**: Specific improvement suggestions

### Example Output

```
═══════════════════════════════════════
  RELIABILITY GRADE: B
═══════════════════════════════════════

Good: This model shows good reliability with >85% accuracy and
solid performance across classes. Suitable for most production
applications with appropriate monitoring.

KEY METRICS:
──────────────────────────────────────
Overall Accuracy:     87.50%
Cramer's V:           0.6847 (Strong association)
Chi-square p-value:   0.000001
Total Samples:        1000
Number of Classes:    3

AGGREGATED METRICS:
──────────────────────────────────────
Macro Precision:      0.8654
Macro Recall:         0.8701
Macro F1:             0.8677
```

## File Structure

```
ml_model_validator/
├── main.py                         # Application entry point
├── config.py                       # Configuration settings
├── requirements.txt                # Python dependencies
├── architecture/                   # Core architecture
│   ├── message_bus.py             # Thread-safe event dispatcher
│   ├── state_manager.py           # Centralized state management
│   └── event_types.py             # Event type definitions
├── core/                           # Business logic
│   ├── data_loader.py             # Excel/CSV file handling
│   ├── matrix_converter.py        # Contingency → Confusion matrix
│   ├── statistical_engine.py      # Statistical calculations
│   └── grading_system.py          # A-F reliability grading
├── visualization/                  # Chart generation
│   ├── heatmap_generator.py       # Confusion matrix heatmaps
│   ├── pie_charts.py              # Class distribution charts
│   └── radar_chart.py             # Multi-metric radar charts
├── analysis/                       # Process-based analysis
│   └── analysis_worker.py         # Heavy computation worker
└── utils/                          # Utilities
    └── logger.py                  # Logging configuration
```

## Technical Details

### Threading Architecture

The application uses a sophisticated message bus architecture to ensure thread safety:

- **Main Thread**: Handles all UI operations (Tkinter requirement)
- **Background Threads**: Load files and coordinate analysis
- **Separate Processes**: Perform heavy statistical computation

All cross-thread communication flows through the central `MessageBus`, ensuring thread safety without scattered `after()` calls.

### Performance

- Non-blocking UI during analysis
- Efficient processing of large datasets
- Automatic memory management
- Progress tracking for long operations

### Logging

All operations are logged to:
- Console: INFO level and above
- File: `~/.ml_validator/ml_validator.log` (DEBUG level)

### Configuration

Key settings can be modified in `config.py`:
- Grading thresholds
- Metric weights
- Visualization parameters
- File size limits
- UI appearance

## Dependencies

- **pandas**: Data manipulation
- **numpy**: Numerical operations
- **scipy**: Statistical tests
- **matplotlib**: Visualization
- **seaborn**: Enhanced visualizations
- **openpyxl**: Excel file support
- **tkinter**: GUI (included with Python)

## Troubleshooting

### Common Issues

1. **"No module named 'tkinter'"**
   - Solution: Install Python with Tkinter support
   - Ubuntu/Debian: `sudo apt-get install python3-tk`
   - macOS: Tkinter is included with Python

2. **"File format not recognized"**
   - Ensure file is .xlsx, .xls, or .csv
   - Verify file contains required columns (Actual, Predicted, Count)

3. **"Insufficient data" error**
   - Minimum 10 samples required
   - Check for null values or zero counts

4. **Application freezes**
   - Should not occur due to thread-safe architecture
   - If it does, check log file for errors

### Support

For issues or questions:
1. Check the log file: `~/.ml_validator/ml_validator.log`
2. Review error messages in the UI
3. Verify input data format

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

The codebase follows:
- PEP 8 style guidelines
- Type hints throughout
- Comprehensive docstrings
- Professional error handling

### Contributing

When contributing:
1. Follow existing code structure
2. Add type hints to all functions
3. Include docstrings
4. Test with sample data
5. Update documentation

## License

Commercial software by TraceSeis, Inc.

## Version History

- **1.0.0** (2025-01-26): Initial release
  - Complete statistical analysis engine
  - A-F grading system
  - Professional visualizations
  - Thread-safe message bus architecture

## Acknowledgments

Built using industry-standard practices for:
- Statistical analysis (scipy, statsmodels)
- Data processing (pandas, numpy)
- Visualization (matplotlib, seaborn)
- Professional software architecture
