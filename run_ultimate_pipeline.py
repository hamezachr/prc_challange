#!/usr/bin/env python3
"""
Ultimate Pipeline Runner for PRC 2025 Challenge
==============================================

This script provides a simple interface to run the complete
fuel prediction pipeline for the PRC 2025 challenge.

Usage:
    python run_ultimate_pipeline.py --mode train
    python run_ultimate_pipeline.py --mode predict
    python run_ultimate_pipeline.py --mode full

Author: AI Assistant
Version: 1.0
"""

import os
import sys
import argparse
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
import threading
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global progress tracking
class ProgressTracker:
    def __init__(self):
        self.phases = {}
        self.current_phase = None
        self.total_phases = 0
        self.completed_phases = 0
        self.start_time = None
        self.historical_data = self.load_historical_data()
        
    def load_historical_data(self):
        """Load historical timing data for better ETA predictions"""
        try:
            with open('pipeline_timing_history.json', 'r') as f:
                return json.load(f)
        except:
            return {}
    
    def save_historical_data(self):
        """Save timing data for future ETA predictions"""
        try:
            with open('pipeline_timing_history.json', 'w') as f:
                json.dump(self.historical_data, f, indent=2)
        except:
            pass
    
    def start_pipeline(self, total_phases):
        """Start tracking the overall pipeline"""
        self.start_time = time.time()
        self.total_phases = total_phases
        self.completed_phases = 0
        
    def start_phase(self, phase_name, estimated_duration=None):
        """Start tracking a specific phase"""
        self.current_phase = phase_name
        self.phases[phase_name] = {
            'start_time': time.time(),
            'estimated_duration': estimated_duration or self.get_historical_estimate(phase_name),
            'status': 'running'
        }
        self.log_phase_progress()
        
    def complete_phase(self, phase_name):
        """Mark a phase as completed"""
        if phase_name in self.phases:
            phase_data = self.phases[phase_name]
            actual_duration = time.time() - phase_data['start_time']
            phase_data['actual_duration'] = actual_duration
            phase_data['status'] = 'completed'
            
            # Update historical data
            self.historical_data[phase_name] = actual_duration
            
            self.completed_phases += 1
            self.log_phase_completion(phase_name, actual_duration)
            
    def get_historical_estimate(self, phase_name):
        """Get estimated duration based on historical data"""
        return self.historical_data.get(phase_name, 60)  # Default 1 minute
        
    def get_eta(self):
        """Calculate estimated time of arrival for pipeline completion"""
        if not self.start_time or self.total_phases == 0:
            return None
            
        elapsed = time.time() - self.start_time
        
        if self.completed_phases == 0:
            # Use historical data for initial estimate
            total_estimated = sum(self.get_historical_estimate(f"phase_{i}") for i in range(self.total_phases))
            return total_estimated
        
        # Calculate based on current progress
        avg_time_per_phase = elapsed / self.completed_phases
        remaining_phases = self.total_phases - self.completed_phases
        
        # Add current phase remaining time
        current_remaining = 0
        if self.current_phase and self.current_phase in self.phases:
            phase_data = self.phases[self.current_phase]
            phase_elapsed = time.time() - phase_data['start_time']
            estimated_total = phase_data['estimated_duration']
            current_remaining = max(0, estimated_total - phase_elapsed)
        
        return (remaining_phases * avg_time_per_phase) + current_remaining
    
    def get_progress_percentage(self):
        """Get overall progress percentage"""
        if self.total_phases == 0:
            return 0
        return (self.completed_phases / self.total_phases) * 100
    
    def log_phase_progress(self):
        """Log current phase progress with visual progress bar and ETA"""
        eta = self.get_eta()
        progress = self.get_progress_percentage()
        
        # Create visual progress bar
        bar_length = 30
        filled_length = int(bar_length * progress / 100)
        bar = '█' * filled_length + '░' * (bar_length - filled_length)
        
        if eta:
            eta_str = format_duration(eta)
            eta_time = datetime.now() + timedelta(seconds=eta)
            logger.info(f"📊 Progress: [{bar}] {progress:.1f}% | ETA: {eta_str} | Completion: {eta_time.strftime('%H:%M:%S')}")
        else:
            logger.info(f"📊 Progress: [{bar}] {progress:.1f}%")
    
    def log_phase_completion(self, phase_name, duration):
        """Log phase completion with updated ETA"""
        eta = self.get_eta()
        progress = self.get_progress_percentage()
        
        logger.info(f"✅ {phase_name} completed in {format_duration(duration)}")
        
        if eta and self.completed_phases < self.total_phases:
            eta_time = datetime.now() + timedelta(seconds=eta)
            logger.info(f"📊 Overall Progress: {progress:.1f}% | Remaining: {format_duration(eta)} | ETA: {eta_time.strftime('%H:%M:%S')}")
        elif self.completed_phases == self.total_phases:
            total_time = time.time() - self.start_time
            logger.info(f"🎉 All phases completed! Total time: {format_duration(total_time)}")
            self.save_historical_data()
    
    def get_progress_info(self):
        """Get comprehensive progress information"""
        return {
            'percentage': self.get_progress_percentage(),
            'completed_phases': self.completed_phases,
            'total_phases': self.total_phases,
            'current_phase': self.current_phase,
            'eta_seconds': self.get_eta(),
            'elapsed_time': time.time() - self.start_time if self.start_time else 0,
            'is_running': getattr(self, 'is_running', True)
        }

# Global progress tracker instance
progress_tracker = ProgressTracker()
progress_tracker.is_running = True

def format_duration(seconds):
    """Format duration in seconds to human-readable format"""
    if seconds < 60:
        return f"{seconds:.1f} seconds"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f} minutes"
    else:
        hours = seconds / 3600
        return f"{hours:.1f} hours"

def log_phase_start(phase_name, estimated_duration=None):
    """Log the start of a phase with timestamp and progress tracking"""
    logger.info("=" * 80)
    logger.info(f"🚀 STARTING: {phase_name}")
    logger.info(f"⏰ Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if estimated_duration:
        logger.info(f"⏳ Estimated duration: {format_duration(estimated_duration)}")
    logger.info("=" * 80)
    
    # Start tracking this phase
    progress_tracker.start_phase(phase_name, estimated_duration)
    return time.time()

def log_phase_end(phase_name, start_time):
    """Log the end of a phase with duration and update progress"""
    end_time = time.time()
    duration = end_time - start_time
    logger.info("=" * 80)
    logger.info(f"✅ COMPLETED: {phase_name}")
    logger.info(f"⏱️  Duration: {format_duration(duration)}")
    logger.info(f"🏁 End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)
    
    # Complete tracking for this phase
    progress_tracker.complete_phase(phase_name)
    return duration

def setup_logging(verbose=False):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
        ]
    )

def setup_paths(base_dir):
    """Setup and validate data paths"""
    start_time = log_phase_start("Data Path Validation", 5)  # 5 seconds estimated
    
    base_path = Path(base_dir)
    
    paths = {
        'fuel_train': base_path / 'fuel_train.parquet',
        'flightlist_train': base_path / 'flightlist_train.parquet',
        'flights_train': base_path / 'flights_train',
        'apt': base_path / 'apt.parquet',
        'fuel_rank_submission': base_path / 'fuel_rank_submission.parquet',
        'flight_list_rank': base_path / 'flight_list_rank.parquet',
        'flights_rank': base_path / 'flights_rank'
    }
    
    # Validate training data paths
    missing_files = []
    for name, path in paths.items():
        if not path.exists():
            missing_files.append(str(path))
    
    if missing_files:
        logger.error("Missing required files:")
        for file in missing_files:
            logger.error(f"  {file}")
        return None
    
    logger.info("All required data files found!")
    log_phase_end("Data Path Validation", start_time)
    return paths

def run_training_pipeline(paths, args):
    """Run the complete training pipeline"""
    # Estimate training duration based on mode
    estimated_duration = 300  # 5 minutes for basic training
    if args.comprehensive:
        estimated_duration = 2700  # 45 minutes for comprehensive mode
    elif args.optimize_hyperparams:
        estimated_duration = 1200  # 20 minutes with hyperparameter optimization
    
    pipeline_start = log_phase_start("Complete Training Pipeline", estimated_duration)
    
    # Import training script
    setup_start = time.time()
    logger.info("📦 Importing training modules...")
    from train_and_validate import main as train_main
    logger.info(f"✅ Modules imported in {format_duration(time.time() - setup_start)}")
    
    # Prepare arguments for training script
    logger.info("⚙️  Preparing training arguments...")
    train_args = [
        '--fuel_train', str(paths['fuel_train']),
        '--flightlist_train', str(paths['flightlist_train']),
        '--flights_train', str(paths['flights_train']),
        '--apt', str(paths['apt']),
        '--output_dir', args.output_dir
    ]
    
    # Add optional flags
    enabled_features = []
    if args.run_analysis:
        train_args.append('--run_analysis')
        enabled_features.append("Data Analysis")
    if args.optimize_hyperparams:
        train_args.append('--optimize_hyperparams')
        enabled_features.append("Hyperparameter Optimization")
    if args.run_cv:
        train_args.append('--run_cv')
        enabled_features.append("Cross-Validation")
    if args.run_physics_validation:
        train_args.append('--run_physics_validation')
        enabled_features.append("Physics Validation")
    if args.run_robustness:
        train_args.append('--run_robustness')
        enabled_features.append("Robustness Testing")
    
    if enabled_features:
        logger.info(f"🔧 Enabled features: {', '.join(enabled_features)}")
    else:
        logger.info("🔧 Running basic training (no optional features)")
    
    # Set sys.argv for the training script
    original_argv = sys.argv
    sys.argv = ['train_and_validate.py'] + train_args
    
    try:
        # Run training
        training_start = time.time()
        logger.info("🎯 Starting model training...")
        exit_code = train_main()
        training_duration = time.time() - training_start
        
        if exit_code == 0:
            logger.info(f"✅ Model training completed in {format_duration(training_duration)}")
            log_phase_end("Complete Training Pipeline", pipeline_start)
            return True
        else:
            logger.error(f"❌ Training failed after {format_duration(training_duration)}")
            return False
    except Exception as e:
        training_duration = time.time() - pipeline_start
        logger.error(f"❌ Training pipeline failed after {format_duration(training_duration)}: {e}")
        return False
    finally:
        sys.argv = original_argv

def run_prediction_pipeline(paths, args):
    """Run the prediction pipeline"""
    # Estimate prediction duration
    estimated_duration = 120  # 2 minutes for basic prediction
    if args.generate_report:
        estimated_duration = 300  # 5 minutes with report generation
    
    pipeline_start = log_phase_start("Prediction Pipeline", estimated_duration)
    
    # Import prediction script
    setup_start = time.time()
    logger.info("📦 Importing prediction modules...")
    from predict_submission import main as predict_main
    logger.info(f"✅ Modules imported in {format_duration(time.time() - setup_start)}")
    
    # Check if trained model exists
    model_path = Path(args.output_dir) / 'ultimate_fuel_predictor.pkl'
    if not model_path.exists():
        logger.error(f"Trained model not found: {model_path}")
        logger.error("Please run training first!")
        return False
    
    # Prepare arguments for prediction script
    logger.info("⚙️  Preparing prediction arguments...")
    predict_args = [
        '--fuel_template', str(paths['fuel_rank_submission']),
        '--flightlist_rank', str(paths['flight_list_rank']),
        '--flights_dir', str(paths['flights_rank']),
        '--apt', str(paths['apt']),
        '--model_path', str(model_path),
        '--submission_output', args.submission_output,
        '--team_name', args.team_name,
        '--version', str(args.version)
    ]
    
    if args.generate_report:
        predict_args.append('--generate_report')
        logger.info("📊 Report generation enabled")
    
    logger.info(f"🎯 Using model: {model_path}")
    logger.info(f"📝 Output file: {args.submission_output}")
    
    # Set sys.argv for the prediction script
    original_argv = sys.argv
    sys.argv = ['predict_submission.py'] + predict_args
    
    try:
        # Run prediction
        prediction_start = time.time()
        logger.info("🔮 Starting prediction generation...")
        exit_code = predict_main()
        prediction_duration = time.time() - prediction_start
        
        if exit_code == 0:
            logger.info(f"✅ Predictions generated in {format_duration(prediction_duration)}")
            log_phase_end("Prediction Pipeline", pipeline_start)
            return True
        else:
            logger.error(f"❌ Prediction failed after {format_duration(prediction_duration)}")
            return False
    except Exception as e:
        prediction_duration = time.time() - pipeline_start
        logger.error(f"❌ Prediction pipeline failed after {format_duration(prediction_duration)}: {e}")
        return False
    finally:
        sys.argv = original_argv

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Ultimate Pipeline Runner for PRC 2025')
    
    # Mode selection
    parser.add_argument('--mode', choices=['train', 'predict', 'full'], required=True,
                       help='Pipeline mode: train, predict, or full')
    
    # Data directory
    parser.add_argument('--data_dir', default='.',
                       help='Directory containing all data files')
    
    # Output settings
    parser.add_argument('--output_dir', default='ultimate_results',
                       help='Output directory for results')
    parser.add_argument('--submission_output', default='ultimate_submission.parquet',
                       help='Output path for submission file')
    parser.add_argument('--team_name', default='UltimateAI',
                       help='Team name for submission')
    parser.add_argument('--version', type=int, default=1,
                       help='Submission version number')
    
    # Training options
    parser.add_argument('--run_analysis', action='store_true',
                       help='Run comprehensive data analysis')
    parser.add_argument('--optimize_hyperparams', action='store_true',
                       help='Run hyperparameter optimization')
    parser.add_argument('--run_cv', action='store_true',
                       help='Run cross-validation')
    parser.add_argument('--run_physics_validation', action='store_true',
                       help='Run physics-based validation')
    parser.add_argument('--run_robustness', action='store_true',
                       help='Run robustness testing')
    
    # Prediction options
    parser.add_argument('--generate_report', action='store_true',
                       help='Generate detailed prediction report')
    
    # Quick mode flags
    parser.add_argument('--quick', action='store_true',
                       help='Quick mode: minimal validation and optimization')
    parser.add_argument('--comprehensive', action='store_true',
                       help='Comprehensive mode: all validations and optimizations')
    
    # Logging options
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    return parser.parse_args()

def main():
    """Main function to run the ultimate fuel prediction pipeline"""
    # Start overall pipeline timing
    total_start = time.time()
    logger.info("🚀 " + "=" * 60)
    logger.info("🚀 ULTIMATE FUEL PREDICTION PIPELINE STARTED")
    logger.info("🚀 " + "=" * 60)
    
    args = parse_arguments()
    
    # Setup logging
    setup_logging(args.verbose if hasattr(args, 'verbose') else False)
    
    logger.info(f"⚙️  Pipeline Configuration:")
    logger.info(f"   📁 Mode: {args.mode}")
    logger.info(f"   📂 Data directory: {args.data_dir}")
    logger.info(f"   📤 Output directory: {args.output_dir}")
    logger.info(f"   🕐 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Calculate total phases for progress tracking
    total_phases = 1  # Data Path Validation
    if args.mode in ['train', 'full']:
        total_phases += 1  # Training Pipeline
        if args.comprehensive:
            total_phases += 4  # Additional phases for comprehensive mode
    if args.mode in ['predict', 'full']:
        total_phases += 1  # Prediction Pipeline
    
    # Initialize progress tracking
    progress_tracker.start_pipeline(total_phases)
    logger.info(f"📊 Pipeline will run {total_phases} phases")
    logger.info("")
    
    # Start progress monitoring thread for real-time updates
    def progress_monitor():
        """Monitor and log progress every 30 seconds with visual indicators"""
        while progress_tracker.is_running:
            time.sleep(30)  # Update every 30 seconds
            if progress_tracker.is_running:
                progress_info = progress_tracker.get_progress_info()
                if progress_info['current_phase']:
                    # Create visual progress bar
                    bar_length = 30
                    filled_length = int(bar_length * progress_info['percentage'] / 100)
                    bar = '█' * filled_length + '░' * (bar_length - filled_length)
                    
                    logger.info(f"📈 Progress Update: [{bar}] {progress_info['percentage']:.1f}% complete")
                    if progress_info['eta_seconds'] > 0:
                        eta_time = datetime.now() + timedelta(seconds=progress_info['eta_seconds'])
                        logger.info(f"⏳ Estimated completion: {eta_time.strftime('%H:%M:%S')} (in {format_duration(progress_info['eta_seconds'])})")
                    logger.info(f"🔄 Current phase: {progress_info['current_phase']}")
                    logger.info(f"⏱️  Elapsed time: {format_duration(progress_info['elapsed_time'])}")
                    logger.info("")
    
    # Start monitoring thread
    monitor_thread = threading.Thread(target=progress_monitor, daemon=True)
    monitor_thread.start()
    
    # Set mode-specific defaults
    if args.quick:
        # Quick mode: minimal processing
        pass
    elif args.comprehensive:
        # Comprehensive mode: all features
        args.run_analysis = True
        args.optimize_hyperparams = True
        args.run_cv = True
        args.run_physics_validation = True
        args.run_robustness = True
        args.generate_report = True
    
    # Setup paths
    logger.info("Setting up data paths...")
    paths = setup_paths(args.data_dir)
    if paths is None:
        logger.error("❌ Pipeline failed during path validation!")
        return 1
    
    # Create output directory
    output_setup_start = time.time()
    logger.info("📁 Creating output directory...")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    logger.info(f"✅ Output directory ready in {format_duration(time.time() - output_setup_start)}")
    
    success = True
    
    # Run pipeline based on mode
    if args.mode in ['train', 'full']:
        logger.info("\n" + "🎯 " + "=" * 50)
        logger.info("🎯 TRAINING PHASE")
        logger.info("🎯 " + "=" * 50)
        success = run_training_pipeline(paths, args)
        
        if not success:
            logger.error("Training pipeline failed!")
            return 1
    
    if args.mode in ['predict', 'full']:
        logger.info("\n" + "🔮 " + "=" * 50)
        logger.info("🔮 PREDICTION PHASE")
        logger.info("🔮 " + "=" * 50)
        success = run_prediction_pipeline(paths, args)
        
        if not success:
            logger.error("Prediction pipeline failed!")
            return 1
    
    # Finalize progress tracking
    progress_tracker.is_running = False
    
    # Final summary
    total_duration = time.time() - total_start
    logger.info("\n" + "🏁 " + "=" * 60)
    if success:
        logger.info(f"🏁 PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info(f"🏁 Total execution time: {format_duration(total_duration)}")
        logger.info(f"🏁 Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Show final progress statistics
        final_progress = progress_tracker.get_progress_info()
        logger.info(f"📊 Final Progress: {final_progress['percentage']:.1f}% complete")
        logger.info(f"📈 Phases completed: {final_progress['completed_phases']}/{final_progress['total_phases']}")
        logger.info("🏁 " + "=" * 60)
        
        if args.mode in ['train', 'full']:
            model_path = output_dir / 'ultimate_fuel_predictor.pkl'
            logger.info(f"Trained model: {model_path}")
        
        if args.mode in ['predict', 'full']:
            logger.info(f"Submission file: {args.submission_output}")
        
        logger.info("Ready for PRC 2025 competition!")
        return 0
    else:
        logger.error(f"🏁 PIPELINE FAILED!")
        logger.error(f"🏁 Total execution time: {format_duration(total_duration)}")
        logger.error(f"🏁 Failed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.error("🏁 " + "=" * 60)
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)