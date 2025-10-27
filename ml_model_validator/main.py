"""
ML Model Validator - Main Application
Professional ML classification model validation tool
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import multiprocessing
from pathlib import Path
from typing import Optional
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config import config
from utils import setup_logger
from architecture import (
    MessageBus,
    StateManager,
    EventType,
    Priority,
    AppState
)
from core import DataLoader
from analysis import run_complete_analysis


class MLModelValidatorApp:
    """
    Main application class for ML Model Validator.
    
    Professional-grade application with:
    - Message bus architecture for thread-safe UI updates
    - Process-based analysis to avoid UI blocking
    - Comprehensive statistical analysis
    - Professional visualizations
    - A-F reliability grading
    """
    
    def __init__(self, root):
        self.root = root
        self.logger = setup_logger(__name__)
        
        # Configure root window
        self.root.title(config.ui.WINDOW_TITLE)
        self.root.geometry(config.ui.WINDOW_SIZE)
        self.root.minsize(*config.ui.MIN_WINDOW_SIZE)
        
        self.logger.info(f"Starting {config.APP_NAME} v{config.APP_VERSION}")
        
        # Initialize architecture
        self.bus = MessageBus(self.root)
        self.state_mgr = StateManager(self.bus)
        
        # Initialize core components
        self.data_loader = DataLoader()
        
        # Analysis process
        self.analysis_process: Optional[multiprocessing.Process] = None
        
        # Subscribe to events
        self._setup_event_subscriptions()
        
        # Build UI
        self._build_ui()
        
        # Set initial state
        self.state_mgr.set_idle("Ready to load file")
        
        self.logger.info("Application initialized successfully")
    
    def _setup_event_subscriptions(self):
        """Subscribe to message bus events"""
        # File events
        self.bus.subscribe(EventType.FILE_LOAD_COMPLETE, self._on_file_loaded)
        self.bus.subscribe(EventType.FILE_LOAD_ERROR, self._on_file_error)
        
        # Analysis events
        self.bus.subscribe(EventType.ANALYSIS_COMPLETE, self._on_analysis_complete)
        self.bus.subscribe(EventType.ANALYSIS_ERROR, self._on_analysis_error)
        
        # UI events
        self.bus.subscribe(EventType.UI_STATUS_UPDATE, self._on_status_update)
        self.bus.subscribe(EventType.UI_PROGRESS_UPDATE, self._on_progress_update)
        self.bus.subscribe(EventType.UI_ERROR_DISPLAY, self._on_error_display)
        self.bus.subscribe(EventType.UI_SUCCESS_DISPLAY, self._on_success_display)
    
    def _build_ui(self):
        """Build the user interface"""
        # Main container
        main_container = ttk.Frame(self.root, padding="10")
        main_container.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_container.columnconfigure(0, weight=1)
        main_container.rowconfigure(2, weight=1)
        
        # Header
        self._build_header(main_container)
        
        # Control Panel
        self._build_control_panel(main_container)
        
        # Results Area
        self._build_results_area(main_container)
        
        # Status Bar
        self._build_status_bar(main_container)
    
    def _build_header(self, parent):
        """Build header section"""
        header_frame = ttk.Frame(parent)
        header_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        title_label = ttk.Label(
            header_frame,
            text=config.APP_NAME,
            font=(config.ui.FONT_FAMILY, 16, 'bold')
        )
        title_label.grid(row=0, column=0, sticky=tk.W)
        
        subtitle_label = ttk.Label(
            header_frame,
            text="Statistical validation and reliability grading for ML classification models",
            font=(config.ui.FONT_FAMILY, 10)
        )
        subtitle_label.grid(row=1, column=0, sticky=tk.W)
    
    def _build_control_panel(self, parent):
        """Build control panel"""
        control_frame = ttk.LabelFrame(parent, text="Data Input", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        control_frame.columnconfigure(1, weight=1)
        
        # File selection
        ttk.Label(control_frame, text="Excel File:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        
        self.file_path_var = tk.StringVar(value="No file selected")
        file_entry = ttk.Entry(control_frame, textvariable=self.file_path_var, state='readonly')
        file_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=5)
        
        self.browse_btn = ttk.Button(
            control_frame,
            text="Browse...",
            command=self.browse_file
        )
        self.browse_btn.grid(row=0, column=2, padx=(5, 0))
        
        # Analyze button
        self.analyze_btn = ttk.Button(
            control_frame,
            text="Analyze Model",
            command=self.start_analysis,
            state='disabled'
        )
        self.analyze_btn.grid(row=1, column=1, pady=(10, 0))
    
    def _build_results_area(self, parent):
        """Build results display area"""
        results_frame = ttk.LabelFrame(parent, text="Analysis Results", padding="10")
        results_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)
        
        # Notebook for different result views
        self.results_notebook = ttk.Notebook(results_frame)
        self.results_notebook.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Summary tab
        self.summary_text = self._create_text_tab(
            self.results_notebook,
            "Summary"
        )
        
        # Metrics tab
        self.metrics_text = self._create_text_tab(
            self.results_notebook,
            "Detailed Metrics"
        )
        
        # Recommendations tab
        self.recommendations_text = self._create_text_tab(
            self.results_notebook,
            "Recommendations"
        )
        
        # Initialize with welcome message
        self.summary_text.insert('1.0', 
            "Welcome to ML Model Validator\n\n"
            "To get started:\n"
            "1. Click 'Browse...' to select an Excel file containing your contingency table\n"
            "2. Click 'Analyze Model' to run the validation\n\n"
            "The tool will:\n"
            "• Convert your data to a confusion matrix\n"
            "• Calculate statistical metrics (Chi-square, Cramer's V)\n"
            "• Compute model performance metrics (Accuracy, Precision, Recall, F1)\n"
            "• Assign an A-F reliability grade\n"
            "• Generate professional visualizations\n"
            "• Provide actionable recommendations"
        )
        self.summary_text.config(state='disabled')
    
    def _create_text_tab(self, notebook, title):
        """Create a text widget tab"""
        frame = ttk.Frame(notebook)
        notebook.add(frame, text=title)
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Text widget
        text = tk.Text(
            frame,
            wrap=tk.WORD,
            yscrollcommand=scrollbar.set,
            font=(config.ui.FONT_FAMILY, config.ui.FONT_SIZE)
        )
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=text.yview)
        
        return text
    
    def _build_status_bar(self, parent):
        """Build status bar"""
        status_frame = ttk.Frame(parent)
        status_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        status_frame.columnconfigure(0, weight=1)
        
        # Status label
        self.status_var = tk.StringVar(value="Ready")
        status_label = ttk.Label(
            status_frame,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W
        )
        status_label.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # Progress bar
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(
            status_frame,
            variable=self.progress_var,
            maximum=100
        )
        self.progress_bar.grid(row=0, column=1, padx=(10, 0), sticky=tk.E)
    
    def browse_file(self):
        """Open file browser dialog"""
        file_path = filedialog.askopenfilename(
            title="Select Excel File",
            filetypes=[
                ("Excel files", "*.xlsx *.xls"),
                ("CSV files", "*.csv"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.load_file(file_path)
    
    def load_file(self, file_path: str):
        """Load Excel file in background thread"""
        self.state_mgr.update(
            state=AppState.LOADING_FILE,
            is_busy=True
        )
        self.bus.publish(
            EventType.UI_STATUS_UPDATE,
            data="Loading file...",
            priority=Priority.HIGH
        )
        
        # Disable controls
        self.browse_btn.config(state='disabled')
        self.analyze_btn.config(state='disabled')
        
        # Load in background thread
        def load_worker():
            try:
                # Load file
                sheet_data, sheet_names = self.data_loader.load_excel(file_path)
                
                # Use first sheet by default
                first_sheet = sheet_names[0]
                df = sheet_data[first_sheet]
                
                # Auto-detect columns
                actual_col, predicted_col, count_col = self.data_loader.detect_contingency_columns(df)
                
                # Preprocess
                contingency_df = self.data_loader.preprocess_contingency_table(
                    df,
                    actual_col,
                    predicted_col,
                    count_col
                )
                
                # Update state
                self.state_mgr.update(
                    current_file_path=file_path,
                    current_file_name=Path(file_path).name,
                    sheet_names=sheet_names,
                    selected_sheet=first_sheet,
                    raw_data=df,
                    contingency_table=contingency_df
                )
                
                # Publish success
                self.bus.publish(
                    EventType.FILE_LOAD_COMPLETE,
                    data={
                        'file_name': Path(file_path).name,
                        'rows': len(contingency_df),
                        'samples': contingency_df['Count'].sum()
                    },
                    priority=Priority.HIGH
                )
                
            except Exception as e:
                self.logger.error(f"File load failed: {e}", exc_info=True)
                self.bus.publish(
                    EventType.FILE_LOAD_ERROR,
                    data=str(e),
                    priority=Priority.CRITICAL
                )
        
        thread = threading.Thread(target=load_worker, daemon=True)
        thread.start()
    
    def _on_file_loaded(self, data):
        """Handle file loaded event"""
        self.file_path_var.set(data['file_name'])
        self.browse_btn.config(state='normal')
        self.analyze_btn.config(state='normal')
        self.state_mgr.set_idle(f"File loaded: {data['samples']} samples")
        
        messagebox.showinfo(
            "File Loaded",
            f"Successfully loaded:\n"
            f"• File: {data['file_name']}\n"
            f"• Rows: {data['rows']}\n"
            f"• Total samples: {data['samples']}\n\n"
            f"Click 'Analyze Model' to begin validation."
        )
    
    def _on_file_error(self, error_msg):
        """Handle file load error"""
        self.browse_btn.config(state='normal')
        self.state_mgr.set_error(f"File load failed: {error_msg}")
        messagebox.showerror("File Load Error", error_msg)
    
    def start_analysis(self):
        """Start analysis in separate process"""
        state = self.state_mgr.get()
        if not state.is_ready_for_analysis():
            messagebox.showwarning(
                "Not Ready",
                "Please load a file first."
            )
            return
        
        self.state_mgr.update(
            state=AppState.ANALYZING,
            is_busy=True
        )
        self.bus.publish(
            EventType.UI_STATUS_UPDATE,
            data="Running analysis...",
            priority=Priority.HIGH
        )
        
        # Disable controls
        self.browse_btn.config(state='disabled')
        self.analyze_btn.config(state='disabled')
        
        # Start analysis in background thread (which will spawn a process)
        def analysis_worker():
            try:
                # Get contingency table
                contingency_df = state.contingency_table
                
                # Run analysis (this will spawn a separate process internally)
                results = run_complete_analysis(contingency_df)
                
                # Publish success
                self.bus.publish(
                    EventType.ANALYSIS_COMPLETE,
                    data=results,
                    priority=Priority.HIGH
                )
                
            except Exception as e:
                self.logger.error(f"Analysis failed: {e}", exc_info=True)
                self.bus.publish(
                    EventType.ANALYSIS_ERROR,
                    data=str(e),
                    priority=Priority.CRITICAL
                )
        
        thread = threading.Thread(target=analysis_worker, daemon=True)
        thread.start()
    
    def _on_analysis_complete(self, results):
        """Handle analysis complete event"""
        try:
            # Update state with results
            self.state_mgr.update(
                state=AppState.IDLE,
                is_busy=False,
                confusion_matrix=results['confusion_matrix']
            )
            
            # Update state manager with detailed results
            stats = results['statistical_analysis']
            self.state_mgr.state.results.chi_square_statistic = stats['chi_square']['statistic']
            self.state_mgr.state.results.chi_square_pvalue = stats['chi_square']['p_value']
            self.state_mgr.state.results.chi_square_dof = stats['chi_square']['degrees_of_freedom']
            self.state_mgr.state.results.cramers_v = stats['cramers_v']['value']
            self.state_mgr.state.results.accuracy = stats['accuracy']['overall']
            self.state_mgr.state.results.total_samples = stats['sample_info']['total_samples']
            self.state_mgr.state.results.per_class_metrics = stats['per_class_metrics']
            self.state_mgr.state.results.macro_precision = stats['aggregated_metrics']['macro_precision']
            self.state_mgr.state.results.macro_recall = stats['aggregated_metrics']['macro_recall']
            self.state_mgr.state.results.macro_f1 = stats['aggregated_metrics']['macro_f1']
            self.state_mgr.state.results.reliability_grade = results['grade']
            self.state_mgr.state.results.grade_details = results['grade_details']
            
            # Display results
            self._display_results(results)
            
            # Re-enable controls
            self.browse_btn.config(state='normal')
            self.analyze_btn.config(state='normal')
            
            # Show summary message
            grade = results['grade']
            accuracy = stats['accuracy']['percentage']
            
            messagebox.showinfo(
                "Analysis Complete",
                f"Model validation completed!\n\n"
                f"Grade: {grade}\n"
                f"Accuracy: {accuracy}%\n\n"
                f"View the tabs for detailed results and recommendations."
            )
            
        except Exception as e:
            self.logger.error(f"Error displaying results: {e}", exc_info=True)
            self.state_mgr.set_error(f"Error displaying results: {e}")
    
    def _display_results(self, results):
        """Display analysis results in UI"""
        stats = results['statistical_analysis']
        grade_details = results['grade_details']
        
        # Summary tab
        summary = self._format_summary(results['grade'], stats, grade_details)
        self.summary_text.config(state='normal')
        self.summary_text.delete('1.0', tk.END)
        self.summary_text.insert('1.0', summary)
        self.summary_text.config(state='disabled')
        
        # Metrics tab
        metrics = self._format_metrics(stats)
        self.metrics_text.config(state='normal')
        self.metrics_text.delete('1.0', tk.END)
        self.metrics_text.insert('1.0', metrics)
        self.metrics_text.config(state='disabled')
        
        # Recommendations tab
        recommendations = self._format_recommendations(grade_details)
        self.recommendations_text.config(state='normal')
        self.recommendations_text.delete('1.0', tk.END)
        self.recommendations_text.insert('1.0', recommendations)
        self.recommendations_text.config(state='disabled')
    
    def _format_summary(self, grade, stats, grade_details):
        """Format summary text"""
        return (
            f"═══════════════════════════════════════\n"
            f"  RELIABILITY GRADE: {grade}\n"
            f"═══════════════════════════════════════\n\n"
            f"{grade_details['grade_explanation']}\n\n"
            f"KEY METRICS:\n"
            f"──────────────────────────────────────\n"
            f"Overall Accuracy:     {stats['accuracy']['percentage']:.2f}%\n"
            f"Cramer's V:           {stats['cramers_v']['value']:.4f} ({stats['cramers_v']['interpretation']})\n"
            f"Chi-square p-value:   {stats['chi_square']['p_value']:.6f}\n"
            f"Total Samples:        {stats['sample_info']['total_samples']}\n"
            f"Number of Classes:    {stats['sample_info']['num_classes']}\n\n"
            f"AGGREGATED METRICS:\n"
            f"──────────────────────────────────────\n"
            f"Macro Precision:      {stats['aggregated_metrics']['macro_precision']:.4f}\n"
            f"Macro Recall:         {stats['aggregated_metrics']['macro_recall']:.4f}\n"
            f"Macro F1:             {stats['aggregated_metrics']['macro_f1']:.4f}\n"
            f"Weighted Precision:   {stats['aggregated_metrics']['weighted_precision']:.4f}\n"
            f"Weighted Recall:      {stats['aggregated_metrics']['weighted_recall']:.4f}\n"
            f"Weighted F1:          {stats['aggregated_metrics']['weighted_f1']:.4f}\n\n"
            f"COMPOSITE SCORE:      {grade_details['composite_score']:.4f}\n"
        )
    
    def _format_metrics(self, stats):
        """Format detailed metrics text"""
        text = "PER-CLASS PERFORMANCE METRICS\n"
        text += "═" * 80 + "\n\n"
        
        for class_name, metrics in stats['per_class_metrics'].items():
            text += f"Class: {class_name}\n"
            text += "─" * 80 + "\n"
            text += f"  Support:       {metrics['support']} samples\n"
            text += f"  Precision:     {metrics['precision']:.4f}\n"
            text += f"  Recall:        {metrics['recall']:.4f}\n"
            text += f"  F1 Score:      {metrics['f1']:.4f}\n"
            text += f"  Specificity:   {metrics['specificity']:.4f}\n"
            text += f"  TP: {metrics['TP']}, FP: {metrics['FP']}, FN: {metrics['FN']}, TN: {metrics['TN']}\n\n"
        
        text += "\nSTATISTICAL TESTS\n"
        text += "═" * 80 + "\n\n"
        text += f"Chi-Square Test:\n"
        text += f"  Statistic:     {stats['chi_square']['statistic']:.4f}\n"
        text += f"  p-value:       {stats['chi_square']['p_value']:.6f}\n"
        text += f"  DoF:           {stats['chi_square']['degrees_of_freedom']}\n"
        text += f"  Significant:   {'Yes' if stats['chi_square']['is_significant'] else 'No'} (α=0.05)\n\n"
        
        return text
    
    def _format_recommendations(self, grade_details):
        """Format recommendations text"""
        text = "ANALYSIS SUMMARY\n"
        text += "═" * 80 + "\n\n"
        
        if grade_details['weaknesses']:
            text += "Identified Weaknesses:\n"
            text += "─" * 80 + "\n"
            for weakness in grade_details['weaknesses']:
                text += f"• {weakness}\n"
            text += "\n"
        else:
            text += "✓ No significant weaknesses identified!\n\n"
        
        text += "Recommendations:\n"
        text += "─" * 80 + "\n"
        for rec in grade_details['recommendations']:
            text += f"{rec}\n"
        text += "\n"
        
        if grade_details.get('next_grade_requirements'):
            next_req = grade_details['next_grade_requirements']
            text += f"\nTo Reach Grade {next_req['next_grade']}:\n"
            text += "─" * 80 + "\n"
            text += f"{next_req['summary']}\n\n"
            if next_req['gaps']:
                text += "Specific gaps to address:\n"
                for metric, gap_info in next_req['gaps'].items():
                    text += f"  • {metric}: {gap_info['current']:.4f} → {gap_info['needed']:.4f}\n"
        
        return text
    
    def _on_analysis_error(self, error_msg):
        """Handle analysis error"""
        self.browse_btn.config(state='normal')
        self.analyze_btn.config(state='normal')
        self.state_mgr.set_error(f"Analysis failed: {error_msg}")
        messagebox.showerror("Analysis Error", f"Analysis failed:\n\n{error_msg}")
    
    def _on_status_update(self, message):
        """Handle status update"""
        self.status_var.set(message)
    
    def _on_progress_update(self, data):
        """Handle progress update"""
        percent = data.get('percent', 0)
        message = data.get('message')
        
        self.progress_var.set(percent)
        if message:
            self.status_var.set(message)
    
    def _on_error_display(self, data):
        """Handle error display"""
        message = data.get('message', 'An error occurred')
        self.status_var.set(f"Error: {message}")
    
    def _on_success_display(self, data):
        """Handle success display"""
        message = data.get('message', 'Operation successful')
        self.status_var.set(message)
    
    def on_closing(self):
        """Handle application closing"""
        self.logger.info("Application closing...")
        
        # Shutdown message bus
        self.bus.shutdown()
        
        # Terminate any running analysis process
        if self.analysis_process and self.analysis_process.is_alive():
            self.analysis_process.terminate()
        
        self.root.destroy()


def main():
    """Application entry point"""
    # Create root window
    root = tk.Tk()
    
    # Create application
    app = MLModelValidatorApp(root)
    
    # Handle window close
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Start event loop
    root.mainloop()


if __name__ == "__main__":
    # Required for multiprocessing on Windows
    multiprocessing.freeze_support()
    main()
