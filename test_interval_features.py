#!/usr/bin/env python3
"""
Test script to isolate the boolean logic error in interval_features function
"""

import sys
import traceback
import pandas as pd
import numpy as np
from datetime import datetime, timezone

# Import the fixed pipeline
try:
    from prc_fuel_pipeline_fixed import interval_features, Context
    print("✅ Successfully imported interval_features from fixed pipeline")
except ImportError as e:
    print(f"❌ Failed to import: {e}")
    sys.exit(1)

def test_interval_features():
    """Test the interval_features function with minimal data"""
    print("Testing interval_features function...")
    
    try:
        # Create minimal test data
        start_time = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        end_time = datetime(2024, 1, 1, 12, 5, 0, tzinfo=timezone.utc)
        
        # Create test dataframe with minimal required columns
        test_data = pd.DataFrame({
            'time': pd.date_range(start_time, end_time, periods=10),
            'lat': np.linspace(40.0, 41.0, 10),
            'lon': np.linspace(-74.0, -73.0, 10),
            'alt_m': np.linspace(1000, 5000, 10),
            'alt_ft': np.linspace(3280, 16400, 10),
            'vv_mps': np.array([2.0, -2.0, 0.5, -0.5, 1.5, -1.5, 0.8, -0.8, 1.2, -1.2]),
            'tas_smooth': np.full(10, 150.0),
            'v_ground_mps': np.full(10, 140.0),
            'gs_kt': np.full(10, 280.0),
            'vr_fpm': np.array([400, -400, 100, -100, 300, -300, 160, -160, 240, -240]),
            'heading': np.linspace(0, 360, 10),
            'turn_rate_rps': np.full(10, 0.1),
            'q_dyn': np.full(10, 5000.0),
            'drag_power': np.full(10, 50000.0),
            'dt_s': np.full(10, 30.0)
        })
        
        # Create minimal context
        class MockContext:
            def __init__(self):
                self.apt = pd.DataFrame()
                self.flightlist = pd.DataFrame()
        
        ctx = MockContext()
        
        print("Calling interval_features...")
        # Create a row that mimics the fuel data structure
        test_row = pd.Series({
            'flight_id': 'test_flight',
            'start': start_time,
            'end': end_time,
            'idx': 0
        })
        
        # Mock the telemetry cache to return our test data
        ctx.tel_cache = type('MockTelCache', (), {
            'get': lambda self, fid: test_data if fid == 'test_flight' else None
        })()
        
        result = interval_features(ctx, test_row)
        
        if result:
            print(f"✅ interval_features completed successfully!")
            print(f"   Returned {len(result)} features")
            # Print a few key features
            for key in ['seg_dist_m', 'pct_climb', 'pct_descent', 'pct_cruise']:
                if key in result:
                    print(f"   {key}: {result[key]}")
        else:
            print("❌ interval_features returned None")
            
    except Exception as e:
        print(f"❌ Error in interval_features: {e}")
        print("Full traceback:")
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    try:
        success = test_interval_features()
        if success:
            print("\n🎉 Test completed successfully!")
        else:
            print("\n❌ Test failed!")
            sys.exit(1)
    except Exception as e:
        print(f"\n❌ Test script failed: {e}")
        traceback.print_exc()
        sys.exit(1)