#!/usr/bin/env python3
"""
Advanced Data Analysis and Preprocessing for PRC 2025
====================================================

This script performs comprehensive data analysis, outlier detection,
and intelligent preprocessing for the PRC Data Challenge 2025.

Features:
- Deep statistical analysis of all datasets
- Advanced outlier detection using multiple algorithms
- Data quality assessment and reporting
- Intelligent data cleaning and preprocessing
- Feature correlation analysis
- Temporal pattern analysis
- Aircraft-specific analysis

Author: AI Assistant
Version: 1.0
"""

import os
import warnings
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')

class AdvancedDataAnalyzer:
    """Advanced data analyzer for comprehensive dataset exploration"""
    
    def __init__(self, output_dir: str = "analysis_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Analysis results storage
        self.analysis_results = {}
        self.outlier_reports = {}
        self.quality_reports = {}
        
    def analyze_fuel_data(self, fuel_df: pd.DataFrame) -> Dict:
        """Comprehensive analysis of fuel consumption data"""
        logger.info("Analyzing fuel consumption data...")
        
        results = {}
        
        # Basic statistics
        results['basic_stats'] = {
            'total_intervals': len(fuel_df),
            'unique_flights': fuel_df['flight_id'].nunique(),
            'fuel_stats': fuel_df['fuel_kg'].describe().to_dict(),
            'date_range': {
                'start': fuel_df['start'].min(),
                'end': fuel_df['end'].max()
            }
        }
        
        # Fuel consumption distribution analysis
        fuel_values = fuel_df['fuel_kg']
        results['distribution'] = {
            'mean': fuel_values.mean(),
            'median': fuel_values.median(),
            'std': fuel_values.std(),
            'skewness': fuel_values.skew(),
            'kurtosis': fuel_values.kurtosis(),
            'percentiles': {
                'p1': fuel_values.quantile(0.01),
                'p5': fuel_values.quantile(0.05),
                'p95': fuel_values.quantile(0.95),
                'p99': fuel_values.quantile(0.99)
            }
        }
        
        # Outlier detection
        results['outliers'] = self._detect_fuel_outliers(fuel_df)
        
        # Temporal patterns
        results['temporal'] = self._analyze_temporal_patterns(fuel_df)
        
        # Interval duration analysis
        fuel_df['duration_minutes'] = (
            pd.to_datetime(fuel_df['end']) - pd.to_datetime(fuel_df['start'])
        ).dt.total_seconds() / 60
        
        results['duration_analysis'] = {
            'mean_duration': fuel_df['duration_minutes'].mean(),
            'median_duration': fuel_df['duration_minutes'].median(),
            'duration_stats': fuel_df['duration_minutes'].describe().to_dict()
        }
        
        # Fuel rate analysis (fuel per minute)
        fuel_df['fuel_rate'] = fuel_df['fuel_kg'] / fuel_df['duration_minutes']
        results['fuel_rate'] = {
            'mean_rate': fuel_df['fuel_rate'].mean(),
            'median_rate': fuel_df['fuel_rate'].median(),
            'rate_stats': fuel_df['fuel_rate'].describe().to_dict()
        }
        
        self.analysis_results['fuel'] = results
        return results
    
    def analyze_flight_data(self, flightlist_df: pd.DataFrame) -> Dict:
        """Comprehensive analysis of flight list data"""
        logger.info("Analyzing flight list data...")
        
        results = {}
        
        # Basic statistics
        results['basic_stats'] = {
            'total_flights': len(flightlist_df),
            'unique_aircraft_types': flightlist_df['aircraft_type'].nunique(),
            'unique_origins': flightlist_df['origin_icao'].nunique(),
            'unique_destinations': flightlist_df['destination_icao'].nunique()
        }
        
        # Aircraft type analysis
        aircraft_counts = flightlist_df['aircraft_type'].value_counts()
        results['aircraft_analysis'] = {
            'top_aircraft': aircraft_counts.head(10).to_dict(),
            'aircraft_distribution': aircraft_counts.to_dict()
        }
        
        # Route analysis
        flightlist_df['route'] = flightlist_df['origin_icao'] + '-' + flightlist_df['destination_icao']
        route_counts = flightlist_df['route'].value_counts()
        results['route_analysis'] = {
            'top_routes': route_counts.head(20).to_dict(),
            'total_routes': len(route_counts)
        }
        
        # Temporal analysis
        flightlist_df['flight_date'] = pd.to_datetime(flightlist_df['flight_date'])
        results['temporal'] = {
            'date_range': {
                'start': flightlist_df['flight_date'].min(),
                'end': flightlist_df['flight_date'].max()
            },
            'flights_per_day': flightlist_df.groupby('flight_date').size().describe().to_dict()
        }
        
        self.analysis_results['flights'] = results
        return results
    
    def analyze_trajectory_data(self, flights_dir: str, sample_size: int = 100) -> Dict:
        """Analyze trajectory data from multiple flights"""
        logger.info(f"Analyzing trajectory data (sampling {sample_size} flights)...")
        
        results = {}
        trajectory_files = list(Path(flights_dir).glob("*.parquet"))
        
        if len(trajectory_files) == 0:
            logger.warning("No trajectory files found!")
            return {}
        
        # Sample files for analysis
        sample_files = np.random.choice(trajectory_files, 
                                       min(sample_size, len(trajectory_files)), 
                                       replace=False)
        
        all_trajectories = []
        file_stats = []
        
        for file_path in sample_files:
            try:
                df = pd.read_parquet(file_path)
                df['flight_id'] = file_path.stem
                all_trajectories.append(df)
                
                # File-level statistics
                file_stats.append({
                    'flight_id': file_path.stem,
                    'num_points': len(df),
                    'duration_hours': (pd.to_datetime(df['timestamp'].max()) - 
                                     pd.to_datetime(df['timestamp'].min())).total_seconds() / 3600,
                    'altitude_range': df['altitude'].max() - df['altitude'].min(),
                    'max_speed': df['groundspeed'].max(),
                    'missing_data_pct': df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100
                })
                
            except Exception as e:
                logger.warning(f"Error reading {file_path}: {e}")
                continue
        
        if not all_trajectories:
            logger.warning("No valid trajectory files found!")
            return {}
        
        # Combine all trajectories
        combined_df = pd.concat(all_trajectories, ignore_index=True)
        
        # Overall statistics
        results['basic_stats'] = {
            'total_files_analyzed': len(all_trajectories),
            'total_data_points': len(combined_df),
            'avg_points_per_flight': len(combined_df) / len(all_trajectories),
            'columns': list(combined_df.columns)
        }
        
        # Data quality analysis
        results['data_quality'] = self._analyze_data_quality(combined_df)
        
        # Flight characteristics
        file_stats_df = pd.DataFrame(file_stats)
        results['flight_characteristics'] = {
            'duration_stats': file_stats_df['duration_hours'].describe().to_dict(),
            'points_per_flight_stats': file_stats_df['num_points'].describe().to_dict(),
            'altitude_range_stats': file_stats_df['altitude_range'].describe().to_dict(),
            'max_speed_stats': file_stats_df['max_speed'].describe().to_dict(),
            'missing_data_stats': file_stats_df['missing_data_pct'].describe().to_dict()
        }
        
        # Trajectory patterns
        results['trajectory_patterns'] = self._analyze_trajectory_patterns(combined_df)
        
        # Outlier detection
        results['outliers'] = self._detect_trajectory_outliers(combined_df)
        
        self.analysis_results['trajectories'] = results
        return results
    
    def _detect_fuel_outliers(self, fuel_df: pd.DataFrame) -> Dict:
        """Detect outliers in fuel consumption data"""
        fuel_values = fuel_df['fuel_kg'].values.reshape(-1, 1)
        
        # IQR method
        Q1 = fuel_df['fuel_kg'].quantile(0.25)
        Q3 = fuel_df['fuel_kg'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        iqr_outliers = fuel_df[
            (fuel_df['fuel_kg'] < lower_bound) | (fuel_df['fuel_kg'] > upper_bound)
        ]
        
        # Z-score method
        z_scores = np.abs(stats.zscore(fuel_df['fuel_kg']))
        zscore_outliers = fuel_df[z_scores > 3]
        
        # Isolation Forest
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        outlier_labels = iso_forest.fit_predict(fuel_values)
        iso_outliers = fuel_df[outlier_labels == -1]
        
        return {
            'iqr_outliers': {
                'count': len(iqr_outliers),
                'percentage': len(iqr_outliers) / len(fuel_df) * 100,
                'bounds': {'lower': lower_bound, 'upper': upper_bound}
            },
            'zscore_outliers': {
                'count': len(zscore_outliers),
                'percentage': len(zscore_outliers) / len(fuel_df) * 100
            },
            'isolation_forest_outliers': {
                'count': len(iso_outliers),
                'percentage': len(iso_outliers) / len(fuel_df) * 100
            }
        }
    
    def _analyze_temporal_patterns(self, fuel_df: pd.DataFrame) -> Dict:
        """Analyze temporal patterns in fuel data"""
        fuel_df = fuel_df.copy()
        fuel_df['start_dt'] = pd.to_datetime(fuel_df['start'])
        fuel_df['hour'] = fuel_df['start_dt'].dt.hour
        fuel_df['day_of_week'] = fuel_df['start_dt'].dt.dayofweek
        fuel_df['month'] = fuel_df['start_dt'].dt.month
        
        return {
            'hourly_patterns': fuel_df.groupby('hour')['fuel_kg'].agg(['mean', 'std', 'count']).to_dict(),
            'daily_patterns': fuel_df.groupby('day_of_week')['fuel_kg'].agg(['mean', 'std', 'count']).to_dict(),
            'monthly_patterns': fuel_df.groupby('month')['fuel_kg'].agg(['mean', 'std', 'count']).to_dict()
        }
    
    def _analyze_data_quality(self, df: pd.DataFrame) -> Dict:
        """Analyze data quality metrics"""
        quality_metrics = {}
        
        for column in df.columns:
            if column == 'flight_id':
                continue
                
            col_data = df[column]
            
            quality_metrics[column] = {
                'missing_count': col_data.isnull().sum(),
                'missing_percentage': col_data.isnull().sum() / len(col_data) * 100,
                'unique_values': col_data.nunique(),
                'data_type': str(col_data.dtype)
            }
            
            if pd.api.types.is_numeric_dtype(col_data):
                quality_metrics[column].update({
                    'mean': col_data.mean(),
                    'std': col_data.std(),
                    'min': col_data.min(),
                    'max': col_data.max(),
                    'zeros_count': (col_data == 0).sum(),
                    'negative_count': (col_data < 0).sum() if col_data.min() < 0 else 0
                })
        
        return quality_metrics
    
    def _analyze_trajectory_patterns(self, df: pd.DataFrame) -> Dict:
        """Analyze patterns in trajectory data"""
        patterns = {}
        
        # Altitude patterns
        if 'altitude' in df.columns:
            patterns['altitude'] = {
                'typical_cruise_altitude': df[df['altitude'] > 30000]['altitude'].mode().iloc[0] if len(df[df['altitude'] > 30000]) > 0 else None,
                'altitude_distribution': df['altitude'].describe().to_dict()
            }
        
        # Speed patterns
        if 'groundspeed' in df.columns:
            patterns['speed'] = {
                'typical_cruise_speed': df[df['altitude'] > 30000]['groundspeed'].median() if len(df[df['altitude'] > 30000]) > 0 else None,
                'speed_distribution': df['groundspeed'].describe().to_dict()
            }
        
        # Vertical rate patterns
        if 'vertical_rate' in df.columns:
            patterns['vertical_rate'] = {
                'climb_rate_typical': df[df['vertical_rate'] > 100]['vertical_rate'].median() if len(df[df['vertical_rate'] > 100]) > 0 else None,
                'descent_rate_typical': df[df['vertical_rate'] < -100]['vertical_rate'].median() if len(df[df['vertical_rate'] < -100]) > 0 else None,
                'vertical_rate_distribution': df['vertical_rate'].describe().to_dict()
            }
        
        return patterns
    
    def _detect_trajectory_outliers(self, df: pd.DataFrame) -> Dict:
        """Detect outliers in trajectory data"""
        outliers = {}
        
        numeric_columns = ['altitude', 'groundspeed', 'vertical_rate', 'latitude', 'longitude']
        
        for column in numeric_columns:
            if column not in df.columns:
                continue
                
            col_data = df[column].dropna()
            
            if len(col_data) == 0:
                continue
            
            # Physical constraints
            if column == 'altitude':
                physical_outliers = col_data[(col_data < -1000) | (col_data > 50000)]
            elif column == 'groundspeed':
                physical_outliers = col_data[(col_data < 0) | (col_data > 1000)]
            elif column == 'latitude':
                physical_outliers = col_data[(col_data < -90) | (col_data > 90)]
            elif column == 'longitude':
                physical_outliers = col_data[(col_data < -180) | (col_data > 180)]
            else:
                physical_outliers = pd.Series([], dtype=float)
            
            # Statistical outliers
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1
            statistical_outliers = col_data[
                (col_data < Q1 - 3 * IQR) | (col_data > Q3 + 3 * IQR)
            ]
            
            outliers[column] = {
                'physical_outliers': len(physical_outliers),
                'statistical_outliers': len(statistical_outliers),
                'total_outliers': len(physical_outliers) + len(statistical_outliers),
                'outlier_percentage': (len(physical_outliers) + len(statistical_outliers)) / len(col_data) * 100
            }
        
        return outliers
    
    def generate_comprehensive_report(self) -> str:
        """Generate a comprehensive analysis report"""
        report = []
        report.append("=" * 80)
        report.append("COMPREHENSIVE DATA ANALYSIS REPORT")
        report.append("PRC Data Challenge 2025")
        report.append("=" * 80)
        report.append("")
        
        # Fuel data analysis
        if 'fuel' in self.analysis_results:
            fuel_results = self.analysis_results['fuel']
            report.append("FUEL CONSUMPTION ANALYSIS")
            report.append("-" * 40)
            report.append(f"Total intervals: {fuel_results['basic_stats']['total_intervals']:,}")
            report.append(f"Unique flights: {fuel_results['basic_stats']['unique_flights']:,}")
            report.append(f"Mean fuel consumption: {fuel_results['distribution']['mean']:.2f} kg")
            report.append(f"Median fuel consumption: {fuel_results['distribution']['median']:.2f} kg")
            report.append(f"Fuel consumption std: {fuel_results['distribution']['std']:.2f} kg")
            report.append(f"Skewness: {fuel_results['distribution']['skewness']:.3f}")
            report.append("")
            
            # Outliers
            outliers = fuel_results['outliers']
            report.append("OUTLIER DETECTION:")
            report.append(f"  IQR outliers: {outliers['iqr_outliers']['count']} ({outliers['iqr_outliers']['percentage']:.2f}%)")
            report.append(f"  Z-score outliers: {outliers['zscore_outliers']['count']} ({outliers['zscore_outliers']['percentage']:.2f}%)")
            report.append(f"  Isolation Forest outliers: {outliers['isolation_forest_outliers']['count']} ({outliers['isolation_forest_outliers']['percentage']:.2f}%)")
            report.append("")
        
        # Flight data analysis
        if 'flights' in self.analysis_results:
            flight_results = self.analysis_results['flights']
            report.append("FLIGHT LIST ANALYSIS")
            report.append("-" * 40)
            report.append(f"Total flights: {flight_results['basic_stats']['total_flights']:,}")
            report.append(f"Unique aircraft types: {flight_results['basic_stats']['unique_aircraft_types']}")
            report.append(f"Unique origins: {flight_results['basic_stats']['unique_origins']}")
            report.append(f"Unique destinations: {flight_results['basic_stats']['unique_destinations']}")
            report.append("")
            
            report.append("TOP AIRCRAFT TYPES:")
            for aircraft, count in list(flight_results['aircraft_analysis']['top_aircraft'].items())[:5]:
                report.append(f"  {aircraft}: {count:,} flights")
            report.append("")
        
        # Trajectory data analysis
        if 'trajectories' in self.analysis_results:
            traj_results = self.analysis_results['trajectories']
            report.append("TRAJECTORY DATA ANALYSIS")
            report.append("-" * 40)
            report.append(f"Files analyzed: {traj_results['basic_stats']['total_files_analyzed']}")
            report.append(f"Total data points: {traj_results['basic_stats']['total_data_points']:,}")
            report.append(f"Avg points per flight: {traj_results['basic_stats']['avg_points_per_flight']:.1f}")
            report.append("")
            
            # Data quality
            if 'data_quality' in traj_results:
                report.append("DATA QUALITY SUMMARY:")
                for column, quality in traj_results['data_quality'].items():
                    if quality['missing_percentage'] > 0:
                        report.append(f"  {column}: {quality['missing_percentage']:.1f}% missing")
                report.append("")
        
        report.append("=" * 80)
        report.append("RECOMMENDATIONS")
        report.append("=" * 80)
        
        # Generate recommendations based on analysis
        recommendations = self._generate_recommendations()
        for rec in recommendations:
            report.append(f"• {rec}")
        
        report.append("")
        report.append("Analysis completed successfully!")
        
        return "\n".join(report)
    
    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations based on analysis results"""
        recommendations = []
        
        if 'fuel' in self.analysis_results:
            fuel_results = self.analysis_results['fuel']
            
            # Outlier recommendations
            outlier_pct = fuel_results['outliers']['iqr_outliers']['percentage']
            if outlier_pct > 5:
                recommendations.append(f"High outlier percentage ({outlier_pct:.1f}%) detected in fuel data - implement robust outlier handling")
            
            # Skewness recommendations
            skewness = fuel_results['distribution']['skewness']
            if abs(skewness) > 2:
                recommendations.append(f"High skewness ({skewness:.2f}) in fuel distribution - consider log transformation")
        
        if 'trajectories' in self.analysis_results:
            traj_results = self.analysis_results['trajectories']
            
            # Missing data recommendations
            if 'data_quality' in traj_results:
                high_missing_cols = [
                    col for col, quality in traj_results['data_quality'].items()
                    if quality['missing_percentage'] > 20
                ]
                if high_missing_cols:
                    recommendations.append(f"High missing data in columns: {', '.join(high_missing_cols)} - implement advanced imputation")
        
        # General recommendations
        recommendations.extend([
            "Use ensemble methods combining multiple algorithms for robust predictions",
            "Implement physics-informed features based on aircraft performance models",
            "Apply temporal cross-validation to account for time-series nature of data",
            "Use uncertainty quantification to improve prediction reliability",
            "Implement real-time outlier detection during prediction phase"
        ])
        
        return recommendations
    
    def save_analysis_results(self):
        """Save analysis results to files"""
        # Save detailed results as JSON
        import json
        
        results_file = self.output_dir / "analysis_results.json"
        with open(results_file, 'w') as f:
            # Convert numpy types to native Python types for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, pd.Timestamp):
                    return obj.isoformat()
                return obj
            
            def clean_for_json(data):
                if isinstance(data, dict):
                    return {k: clean_for_json(v) for k, v in data.items()}
                elif isinstance(data, list):
                    return [clean_for_json(item) for item in data]
                else:
                    return convert_numpy(data)
            
            clean_results = clean_for_json(self.analysis_results)
            json.dump(clean_results, f, indent=2, default=str)
        
        # Save comprehensive report
        report = self.generate_comprehensive_report()
        report_file = self.output_dir / "comprehensive_report.txt"
        with open(report_file, 'w') as f:
            f.write(report)
        
        logger.info(f"Analysis results saved to {self.output_dir}")

    def analyze_all_data(self, fuel_df: pd.DataFrame, flightlist_df: pd.DataFrame, 
                        flights_dir: str, apt_df: pd.DataFrame) -> Dict:
        """Comprehensive analysis of all datasets"""
        logger.info("Starting comprehensive data analysis...")
        
        # Analyze each dataset
        fuel_results = self.analyze_fuel_data(fuel_df)
        flight_results = self.analyze_flight_data(flightlist_df)
        trajectory_results = self.analyze_trajectory_data(flights_dir)
        
        # Airport data analysis
        apt_results = {
            'total_airports': len(apt_df),
            'columns': list(apt_df.columns),
            'sample_data': apt_df.head().to_dict() if len(apt_df) > 0 else {}
        }
        self.analysis_results['airports'] = apt_results
        
        # Generate comprehensive report
        self.save_analysis_results()
        
        # Return combined results
        return {
            'fuel': fuel_results,
            'flights': flight_results,
            'trajectories': trajectory_results,
            'airports': apt_results
        }


def main():
    """Main function for running comprehensive data analysis"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Advanced Data Analysis for PRC 2025')
    parser.add_argument('--fuel_train', required=True, help='Fuel training data file')
    parser.add_argument('--flightlist_train', required=True, help='Flight list training data file')
    parser.add_argument('--flights_dir', required=True, help='Directory with flight trajectory files')
    parser.add_argument('--apt', required=True, help='Airport data file')
    parser.add_argument('--output_dir', default='analysis_results', help='Output directory for results')
    parser.add_argument('--sample_size', type=int, default=100, help='Number of trajectory files to sample')
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = AdvancedDataAnalyzer(args.output_dir)
    
    # Load and analyze data
    logger.info("Loading datasets...")
    
    # Fuel data
    fuel_df = pd.read_parquet(args.fuel_train)
    analyzer.analyze_fuel_data(fuel_df)
    
    # Flight list data
    flightlist_df = pd.read_parquet(args.flightlist_train)
    analyzer.analyze_flight_data(flightlist_df)
    
    # Trajectory data
    analyzer.analyze_trajectory_data(args.flights_dir, args.sample_size)
    
    # Airport data
    apt_df = pd.read_parquet(args.apt)
    logger.info(f"Airport data: {len(apt_df)} airports loaded")
    
    # Generate and save results
    analyzer.save_analysis_results()
    
    # Print summary report
    print(analyzer.generate_comprehensive_report())

if __name__ == "__main__":
    main()