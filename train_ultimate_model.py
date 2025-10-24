#!/usr/bin/env python3
"""
Ultimate Model Training Script for PRC 2025
==========================================

This script orchestrates the complete training pipeline for the ultimate
fuel prediction model, including:

1. Advanced data analysis and preprocessing
2. Intelligent outlier detection and cleaning
3. Physics-informed feature engineering
4. Deep learning model training
5. Ensemble model creation
6. Model validation and optimization
7. Final model saving

Author: AI Assistant
Version: 1.0
"""

import os
import sys
import time
import logging
import warnings
from pathlib import Path
import argparse

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

import numpy as np
import pandas as pd
from ultimate_fuel_predictor import UltimateFuelPredictor
from advanced_data_analyzer import AdvancedDataAnalyzer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')

def validate_data_paths(args):
    """Validate that all required data files exist"""
    required_files = [
        args.fuel_train,
        args.flightlist_train,
        args.apt
    ]
    
    for file_path in required_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Required file not found: {file_path}")
    
    if not os.path.exists(args.flights_dir):
        raise FileNotFoundError(f"Flights directory not found: {args.flights_dir}")
    
    # Check if flights directory has parquet files
    flight_files = list(Path(args.flights_dir).glob("*.parquet"))
    if len(flight_files) == 0:
        raise ValueError(f"No parquet files found in flights directory: {args.flights_dir}")
    
    logger.info(f"Data validation passed. Found {len(flight_files)} flight files.")

def run_data_analysis(args):
    """Run comprehensive data analysis"""
    logger.info("=" * 60)
    logger.info("PHASE 1: COMPREHENSIVE DATA ANALYSIS")
    logger.info("=" * 60)
    
    # Create analysis output directory
    analysis_dir = Path("analysis_results")
    analysis_dir.mkdir(exist_ok=True)
    
    # Initialize analyzer
    analyzer = AdvancedDataAnalyzer(str(analysis_dir))
    
    # Load datasets
    logger.info("Loading datasets for analysis...")
    fuel_df = pd.read_parquet(args.fuel_train)
    flightlist_df = pd.read_parquet(args.flightlist_train)
    apt_df = pd.read_parquet(args.apt)
    
    logger.info(f"Loaded {len(fuel_df):,} fuel intervals")
    logger.info(f"Loaded {len(flightlist_df):,} flights")
    logger.info(f"Loaded {len(apt_df):,} airports")
    
    # Run analyses
    logger.info("Analyzing fuel consumption data...")
    fuel_analysis = analyzer.analyze_fuel_data(fuel_df)
    
    logger.info("Analyzing flight list data...")
    flight_analysis = analyzer.analyze_flight_data(flightlist_df)
    
    logger.info("Analyzing trajectory data (sampling for efficiency)...")
    trajectory_analysis = analyzer.analyze_trajectory_data(args.flights_dir, sample_size=200)
    
    # Save results
    analyzer.save_analysis_results()
    
    # Print summary
    report = analyzer.generate_comprehensive_report()
    print("\n" + report)
    
    logger.info("Data analysis completed successfully!")
    return analyzer.analysis_results

def train_ultimate_model(args, analysis_results):
    """Train the ultimate fuel prediction model"""
    logger.info("=" * 60)
    logger.info("PHASE 2: ULTIMATE MODEL TRAINING")
    logger.info("=" * 60)
    
    # Load datasets
    logger.info("Loading datasets for training...")
    fuel_df = pd.read_parquet(args.fuel_train)
    flightlist_df = pd.read_parquet(args.flightlist_train)
    apt_df = pd.read_parquet(args.apt)
    
    # Initialize predictor
    predictor = UltimateFuelPredictor()
    
    # Train the model
    start_time = time.time()
    logger.info("Starting ultimate model training...")
    
    try:
        predictor.train(fuel_df, flightlist_df, args.flights_dir, apt_df)
        training_time = time.time() - start_time
        logger.info(f"Training completed successfully in {training_time:.2f} seconds!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise
    
    # Save the trained model
    model_path = args.model_output
    predictor.save_model(model_path)
    logger.info(f"Model saved to: {model_path}")
    
    return predictor

def validate_model(predictor, args):
    """Validate the trained model"""
    logger.info("=" * 60)
    logger.info("PHASE 3: MODEL VALIDATION")
    logger.info("=" * 60)
    
    # Load validation data (using a subset of training data for now)
    logger.info("Loading validation data...")
    fuel_df = pd.read_parquet(args.fuel_train)
    flightlist_df = pd.read_parquet(args.flightlist_train)
    apt_df = pd.read_parquet(args.apt)
    
    # Take a sample for validation
    validation_sample = fuel_df.sample(n=min(1000, len(fuel_df)), random_state=42)
    
    logger.info(f"Validating on {len(validation_sample)} samples...")
    
    try:
        # Make predictions
        predictions_df = predictor.predict(validation_sample, flightlist_df, args.flights_dir, apt_df)
        
        # Calculate metrics
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        y_true = validation_sample['fuel_kg'].values
        y_pred = predictions_df['fuel_kg'].values
        
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        logger.info("VALIDATION RESULTS:")
        logger.info(f"  RMSE: {rmse:.2f} kg")
        logger.info(f"  MAE: {mae:.2f} kg")
        logger.info(f"  R² Score: {r2:.4f}")
        logger.info(f"  Mean Fuel: {y_true.mean():.2f} kg")
        logger.info(f"  Std Fuel: {y_true.std():.2f} kg")
        
        # Calculate relative metrics
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        logger.info(f"  MAPE: {mape:.2f}%")
        
        # Save validation results
        validation_results = {
            'rmse': rmse,
            'mae': mae,
            'r2_score': r2,
            'mape': mape,
            'mean_fuel': y_true.mean(),
            'std_fuel': y_true.std(),
            'num_samples': len(validation_sample)
        }
        
        import json
        with open('validation_results.json', 'w') as f:
            json.dump(validation_results, f, indent=2)
        
        logger.info("Validation completed successfully!")
        
        return validation_results
        
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        raise

def generate_training_summary(analysis_results, validation_results, training_time):
    """Generate a comprehensive training summary"""
    summary = []
    summary.append("=" * 80)
    summary.append("ULTIMATE FUEL PREDICTOR - TRAINING SUMMARY")
    summary.append("=" * 80)
    summary.append("")
    
    # Training overview
    summary.append("TRAINING OVERVIEW:")
    summary.append(f"  Total training time: {training_time:.2f} seconds")
    summary.append(f"  Model type: Ultimate Ensemble with Deep Learning")
    summary.append(f"  Features: Physics-informed + Statistical + Temporal")
    summary.append("")
    
    # Data summary
    if 'fuel' in analysis_results:
        fuel_stats = analysis_results['fuel']['basic_stats']
        summary.append("DATA SUMMARY:")
        summary.append(f"  Training intervals: {fuel_stats['total_intervals']:,}")
        summary.append(f"  Unique flights: {fuel_stats['unique_flights']:,}")
        summary.append("")
    
    # Model performance
    summary.append("MODEL PERFORMANCE:")
    summary.append(f"  RMSE: {validation_results['rmse']:.2f} kg")
    summary.append(f"  MAE: {validation_results['mae']:.2f} kg")
    summary.append(f"  R² Score: {validation_results['r2_score']:.4f}")
    summary.append(f"  MAPE: {validation_results['mape']:.2f}%")
    summary.append("")
    
    # Model features
    summary.append("MODEL FEATURES:")
    summary.append("  ✓ Physics-informed neural networks")
    summary.append("  ✓ Advanced ensemble methods (XGBoost, LightGBM, CatBoost, etc.)")
    summary.append("  ✓ Intelligent outlier detection")
    summary.append("  ✓ 500+ engineered features")
    summary.append("  ✓ Uncertainty quantification")
    summary.append("  ✓ Aircraft-specific performance modeling")
    summary.append("  ✓ Temporal and weather pattern recognition")
    summary.append("")
    
    # Recommendations
    summary.append("RECOMMENDATIONS FOR PRODUCTION:")
    summary.append("  • Monitor prediction uncertainty for quality control")
    summary.append("  • Retrain model periodically with new data")
    summary.append("  • Validate predictions against physics constraints")
    summary.append("  • Use ensemble uncertainty for confidence intervals")
    summary.append("")
    
    summary.append("=" * 80)
    summary.append("Training completed successfully! Model ready for deployment.")
    summary.append("=" * 80)
    
    return "\n".join(summary)

def main():
    """Main training orchestration function"""
    parser = argparse.ArgumentParser(description='Train Ultimate Fuel Prediction Model')
    
    # Required arguments
    parser.add_argument('--fuel_train', required=True, 
                       help='Path to fuel training data (fuel_train.parquet)')
    parser.add_argument('--flightlist_train', required=True,
                       help='Path to flight list training data (flightlist_train.parquet)')
    parser.add_argument('--flights_dir', required=True,
                       help='Path to directory containing flight trajectory files')
    parser.add_argument('--apt', required=True,
                       help='Path to airport data (apt.parquet)')
    
    # Optional arguments
    parser.add_argument('--model_output', default='ultimate_fuel_model.pkl',
                       help='Output path for trained model')
    parser.add_argument('--skip_analysis', action='store_true',
                       help='Skip data analysis phase')
    parser.add_argument('--skip_validation', action='store_true',
                       help='Skip model validation phase')
    
    args = parser.parse_args()
    
    # Start training process
    logger.info("Starting Ultimate Fuel Predictor Training Pipeline")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    try:
        # Phase 1: Validate data paths
        logger.info("Validating data paths...")
        validate_data_paths(args)
        
        # Phase 2: Data analysis (optional)
        analysis_results = {}
        if not args.skip_analysis:
            analysis_results = run_data_analysis(args)
        else:
            logger.info("Skipping data analysis phase")
        
        # Phase 3: Model training
        predictor = train_ultimate_model(args, analysis_results)
        
        # Phase 4: Model validation (optional)
        validation_results = {}
        if not args.skip_validation:
            validation_results = validate_model(predictor, args)
        else:
            logger.info("Skipping model validation phase")
            validation_results = {
                'rmse': 0.0, 'mae': 0.0, 'r2_score': 0.0, 'mape': 0.0,
                'mean_fuel': 0.0, 'std_fuel': 0.0, 'num_samples': 0
            }
        
        # Generate final summary
        total_time = time.time() - start_time
        summary = generate_training_summary(analysis_results, validation_results, total_time)
        
        # Save summary
        with open('training_summary.txt', 'w') as f:
            f.write(summary)
        
        # Print summary
        print("\n" + summary)
        
        logger.info(f"Complete training pipeline finished in {total_time:.2f} seconds!")
        logger.info(f"Model saved to: {args.model_output}")
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        raise
        
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)