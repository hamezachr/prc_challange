#!/usr/bin/env python3
"""
Ultimate Prediction Script for PRC 2025 Submission
=================================================

This script generates competition submissions using the trained ultimate
fuel prediction model.

Features:
- Load trained ultimate model
- Process ranking phase data
- Generate predictions with uncertainty quantification
- Create properly formatted submission file
- Validate submission format
- Generate prediction confidence report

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

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('prediction.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')

def validate_prediction_data(args):
    """Validate that all required prediction data files exist"""
    required_files = [
        args.fuel_template,
        args.flightlist_rank,
        args.apt,
        args.model_path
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
    
    logger.info(f"Prediction data validation passed. Found {len(flight_files)} flight files.")

def load_prediction_data(args):
    """Load all required data for prediction"""
    logger.info("Loading prediction datasets...")
    
    # Load fuel template (intervals to predict)
    fuel_template_df = pd.read_parquet(args.fuel_template)
    logger.info(f"Loaded {len(fuel_template_df):,} intervals to predict")
    
    # Load flight list for ranking phase
    flightlist_df = pd.read_parquet(args.flightlist_rank)
    logger.info(f"Loaded {len(flightlist_df):,} ranking flights")
    
    # Load airport data
    apt_df = pd.read_parquet(args.apt)
    logger.info(f"Loaded {len(apt_df):,} airports")
    
    # Validate data consistency
    template_flights = set(fuel_template_df['flight_id'].unique())
    available_flights = set(flightlist_df['flight_id'].unique())
    
    missing_flights = template_flights - available_flights
    if missing_flights:
        logger.warning(f"Found {len(missing_flights)} flights in template but not in flight list")
    
    # Check trajectory file availability
    trajectory_files = set(f.stem for f in Path(args.flights_dir).glob("*.parquet"))
    missing_trajectories = template_flights - trajectory_files
    if missing_trajectories:
        logger.warning(f"Found {len(missing_trajectories)} flights without trajectory data")
    
    return fuel_template_df, flightlist_df, apt_df

def load_trained_model(model_path):
    """Load the trained ultimate model"""
    logger.info(f"Loading trained model from: {model_path}")
    
    predictor = UltimateFuelPredictor()
    predictor.load_model(model_path)
    
    if not predictor.is_trained:
        raise ValueError("Loaded model is not properly trained!")
    
    logger.info("Model loaded successfully!")
    return predictor

def generate_predictions(predictor, fuel_template_df, flightlist_df, flights_dir, apt_df):
    """Generate predictions using the ultimate model"""
    logger.info("=" * 60)
    logger.info("GENERATING ULTIMATE PREDICTIONS")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # Make predictions
    logger.info(f"Predicting fuel consumption for {len(fuel_template_df):,} intervals...")
    
    try:
        predictions_df = predictor.predict(fuel_template_df, flightlist_df, flights_dir, apt_df)
        
        prediction_time = time.time() - start_time
        logger.info(f"Predictions completed in {prediction_time:.2f} seconds!")
        
        # Analyze predictions
        analyze_predictions(predictions_df)
        
        return predictions_df
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise

def analyze_predictions(predictions_df):
    """Analyze the generated predictions"""
    logger.info("PREDICTION ANALYSIS:")
    
    fuel_predictions = predictions_df['fuel_kg']
    
    # Basic statistics
    logger.info(f"  Total predictions: {len(fuel_predictions):,}")
    logger.info(f"  Mean fuel: {fuel_predictions.mean():.2f} kg")
    logger.info(f"  Median fuel: {fuel_predictions.median():.2f} kg")
    logger.info(f"  Std fuel: {fuel_predictions.std():.2f} kg")
    logger.info(f"  Min fuel: {fuel_predictions.min():.2f} kg")
    logger.info(f"  Max fuel: {fuel_predictions.max():.2f} kg")
    
    # Check for invalid predictions
    negative_predictions = (fuel_predictions < 0).sum()
    zero_predictions = (fuel_predictions == 0).sum()
    extreme_predictions = (fuel_predictions > 50000).sum()
    
    if negative_predictions > 0:
        logger.warning(f"  Found {negative_predictions} negative predictions!")
    if zero_predictions > 0:
        logger.warning(f"  Found {zero_predictions} zero predictions!")
    if extreme_predictions > 0:
        logger.warning(f"  Found {extreme_predictions} extremely high predictions (>50,000 kg)!")
    
    # Uncertainty analysis (if available)
    if 'uncertainty' in predictions_df.columns:
        uncertainties = predictions_df['uncertainty']
        logger.info(f"  Mean uncertainty: {uncertainties.mean():.2f} kg")
        logger.info(f"  Median uncertainty: {uncertainties.median():.2f} kg")
        
        # High uncertainty predictions
        high_uncertainty = (uncertainties > uncertainties.quantile(0.95)).sum()
        logger.info(f"  High uncertainty predictions (>95th percentile): {high_uncertainty}")

def validate_submission_format(submission_df):
    """Validate that submission follows the required format"""
    logger.info("Validating submission format...")
    
    required_columns = ['idx', 'flight_id', 'start', 'end', 'fuel_kg']
    
    # Check required columns
    missing_columns = set(required_columns) - set(submission_df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    # Check data types and values
    if not pd.api.types.is_integer_dtype(submission_df['idx']):
        logger.warning("'idx' column should be integer type")
    
    if not pd.api.types.is_string_dtype(submission_df['flight_id']):
        logger.warning("'flight_id' column should be string type")
    
    # Check for missing values
    missing_values = submission_df[required_columns].isnull().sum()
    if missing_values.any():
        logger.warning(f"Found missing values: {missing_values[missing_values > 0].to_dict()}")
    
    # Check fuel values
    fuel_values = submission_df['fuel_kg']
    if (fuel_values < 0).any():
        negative_count = (fuel_values < 0).sum()
        logger.error(f"Found {negative_count} negative fuel values!")
        # Fix negative values
        submission_df.loc[fuel_values < 0, 'fuel_kg'] = 0.1
        logger.info("Fixed negative fuel values by setting them to 0.1 kg")
    
    if fuel_values.isnull().any():
        null_count = fuel_values.isnull().sum()
        logger.error(f"Found {null_count} null fuel values!")
        # Fix null values
        submission_df.loc[fuel_values.isnull(), 'fuel_kg'] = fuel_values.median()
        logger.info(f"Fixed null fuel values by setting them to median ({fuel_values.median():.2f} kg)")
    
    logger.info("Submission format validation completed!")
    return submission_df

def create_submission_file(predictions_df, output_path, team_name="UltimateAI", version=1):
    """Create the final submission file"""
    logger.info("Creating submission file...")
    
    # Select required columns for submission
    submission_columns = ['idx', 'flight_id', 'start', 'end', 'fuel_kg']
    submission_df = predictions_df[submission_columns].copy()
    
    # Validate and fix submission format
    submission_df = validate_submission_format(submission_df)
    
    # Sort by idx to ensure proper order
    submission_df = submission_df.sort_values('idx').reset_index(drop=True)
    
    # Create filename with team name and version
    output_path = Path(output_path)
    if output_path.suffix != '.parquet':
        filename = f"{team_name}_v{version}.parquet"
        output_path = output_path.parent / filename
    
    # Save submission
    submission_df.to_parquet(output_path, index=False)
    
    logger.info(f"Submission saved to: {output_path}")
    logger.info(f"Submission contains {len(submission_df):,} predictions")
    
    return output_path

def generate_prediction_report(predictions_df, output_dir="prediction_results"):
    """Generate a comprehensive prediction report"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    report = []
    report.append("=" * 80)
    report.append("ULTIMATE FUEL PREDICTOR - PREDICTION REPORT")
    report.append("=" * 80)
    report.append("")
    
    # Prediction overview
    fuel_predictions = predictions_df['fuel_kg']
    report.append("PREDICTION OVERVIEW:")
    report.append(f"  Total predictions: {len(fuel_predictions):,}")
    report.append(f"  Unique flights: {predictions_df['flight_id'].nunique():,}")
    report.append("")
    
    # Statistical summary
    report.append("FUEL CONSUMPTION STATISTICS:")
    report.append(f"  Mean: {fuel_predictions.mean():.2f} kg")
    report.append(f"  Median: {fuel_predictions.median():.2f} kg")
    report.append(f"  Standard deviation: {fuel_predictions.std():.2f} kg")
    report.append(f"  Minimum: {fuel_predictions.min():.2f} kg")
    report.append(f"  Maximum: {fuel_predictions.max():.2f} kg")
    report.append(f"  25th percentile: {fuel_predictions.quantile(0.25):.2f} kg")
    report.append(f"  75th percentile: {fuel_predictions.quantile(0.75):.2f} kg")
    report.append("")
    
    # Quality checks
    report.append("QUALITY CHECKS:")
    negative_count = (fuel_predictions < 0).sum()
    zero_count = (fuel_predictions == 0).sum()
    extreme_count = (fuel_predictions > 50000).sum()
    
    report.append(f"  Negative predictions: {negative_count} ({negative_count/len(fuel_predictions)*100:.2f}%)")
    report.append(f"  Zero predictions: {zero_count} ({zero_count/len(fuel_predictions)*100:.2f}%)")
    report.append(f"  Extreme predictions (>50k kg): {extreme_count} ({extreme_count/len(fuel_predictions)*100:.2f}%)")
    report.append("")
    
    # Uncertainty analysis (if available)
    if 'uncertainty' in predictions_df.columns:
        uncertainties = predictions_df['uncertainty']
        report.append("UNCERTAINTY ANALYSIS:")
        report.append(f"  Mean uncertainty: {uncertainties.mean():.2f} kg")
        report.append(f"  Median uncertainty: {uncertainties.median():.2f} kg")
        report.append(f"  Max uncertainty: {uncertainties.max():.2f} kg")
        
        high_uncertainty_threshold = uncertainties.quantile(0.95)
        high_uncertainty_count = (uncertainties > high_uncertainty_threshold).sum()
        report.append(f"  High uncertainty predictions (>95th percentile): {high_uncertainty_count}")
        report.append("")
    
    # Flight-level analysis
    flight_stats = predictions_df.groupby('flight_id')['fuel_kg'].agg(['count', 'sum', 'mean']).reset_index()
    report.append("FLIGHT-LEVEL ANALYSIS:")
    report.append(f"  Average intervals per flight: {flight_stats['count'].mean():.1f}")
    report.append(f"  Average total fuel per flight: {flight_stats['sum'].mean():.2f} kg")
    report.append(f"  Average fuel per interval: {flight_stats['mean'].mean():.2f} kg")
    report.append("")
    
    report.append("=" * 80)
    report.append("Prediction report generated successfully!")
    report.append("=" * 80)
    
    # Save report
    report_text = "\n".join(report)
    report_file = output_dir / "prediction_report.txt"
    with open(report_file, 'w') as f:
        f.write(report_text)
    
    # Save detailed statistics as CSV
    stats_file = output_dir / "prediction_statistics.csv"
    stats_df = pd.DataFrame({
        'metric': ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max'],
        'value': [
            len(fuel_predictions),
            fuel_predictions.mean(),
            fuel_predictions.std(),
            fuel_predictions.min(),
            fuel_predictions.quantile(0.25),
            fuel_predictions.quantile(0.50),
            fuel_predictions.quantile(0.75),
            fuel_predictions.max()
        ]
    })
    stats_df.to_csv(stats_file, index=False)
    
    logger.info(f"Prediction report saved to: {output_dir}")
    
    return report_text

def main():
    """Main prediction function"""
    parser = argparse.ArgumentParser(description='Generate Ultimate Fuel Predictions')
    
    # Required arguments
    parser.add_argument('--fuel_template', required=True,
                       help='Path to fuel template file (fuel_rank_submission.parquet)')
    parser.add_argument('--flightlist_rank', required=True,
                       help='Path to ranking flight list (flight_list_rank.parquet)')
    parser.add_argument('--flights_dir', required=True,
                       help='Path to directory containing ranking flight trajectories')
    parser.add_argument('--apt', required=True,
                       help='Path to airport data (apt.parquet)')
    parser.add_argument('--model_path', required=True,
                       help='Path to trained model file')
    
    # Optional arguments
    parser.add_argument('--submission_output', default='ultimate_submission.parquet',
                       help='Output path for submission file')
    parser.add_argument('--team_name', default='UltimateAI',
                       help='Team name for submission filename')
    parser.add_argument('--version', type=int, default=1,
                       help='Version number for submission')
    parser.add_argument('--generate_report', action='store_true',
                       help='Generate detailed prediction report')
    
    args = parser.parse_args()
    
    # Start prediction process
    logger.info("Starting Ultimate Fuel Prediction Pipeline")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    try:
        # Phase 1: Validate data
        validate_prediction_data(args)
        
        # Phase 2: Load data
        fuel_template_df, flightlist_df, apt_df = load_prediction_data(args)
        
        # Phase 3: Load trained model
        predictor = load_trained_model(args.model_path)
        
        # Phase 4: Generate predictions
        predictions_df = generate_predictions(
            predictor, fuel_template_df, flightlist_df, args.flights_dir, apt_df
        )
        
        # Phase 5: Create submission file
        submission_path = create_submission_file(
            predictions_df, args.submission_output, args.team_name, args.version
        )
        
        # Phase 6: Generate report (optional)
        if args.generate_report:
            report = generate_prediction_report(predictions_df)
            print("\n" + report)
        
        total_time = time.time() - start_time
        
        logger.info("=" * 60)
        logger.info("PREDICTION PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("=" * 60)
        logger.info(f"Total time: {total_time:.2f} seconds")
        logger.info(f"Predictions: {len(predictions_df):,}")
        logger.info(f"Submission file: {submission_path}")
        logger.info("Ready for competition submission!")
        
    except Exception as e:
        logger.error(f"Prediction pipeline failed: {e}")
        raise
        
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)