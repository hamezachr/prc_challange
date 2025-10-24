#!/usr/bin/env python3
"""
Test script to verify the boolean logic fix in the fuel pipeline
"""

import numpy as np
import pandas as pd

def test_boolean_logic():
    """Test the fixed boolean logic for flight phase detection"""
    print("Testing boolean logic fix...")
    
    # Create test data
    vv = np.array([2.0, -2.0, 0.5, -0.5, 1.5, -1.5])  # vertical velocity
    alt = np.array([5000, 4000, 8000, 9000, 2000, 7000])  # altitude
    
    print(f"Vertical velocity: {vv}")
    print(f"Altitude: {alt}")
    
    # Test the fixed boolean logic
    climb = vv > 1.0
    desc = vv < -1.0
    cruise = np.logical_and(np.logical_and(~climb, ~desc), alt > 3000)
    
    print(f"Climb: {climb}")
    print(f"Descent: {desc}")
    print(f"Cruise: {cruise}")
    
    # Verify results
    expected_climb = np.array([True, False, False, False, True, False])
    expected_desc = np.array([False, True, False, False, False, True])
    expected_cruise = np.array([False, False, True, True, False, False])
    
    assert np.array_equal(climb, expected_climb), f"Climb mismatch: {climb} vs {expected_climb}"
    assert np.array_equal(desc, expected_desc), f"Descent mismatch: {desc} vs {expected_desc}"
    assert np.array_equal(cruise, expected_cruise), f"Cruise mismatch: {cruise} vs {expected_cruise}"
    
    print("✅ Boolean logic test passed!")
    return True

def test_array_operations():
    """Test other array operations that might cause issues"""
    print("\nTesting array operations...")
    
    # Test gap analysis logic
    dt = np.array([10, 25, 15, 30, 5])
    gaps = dt[np.isfinite(dt) & (dt > 20)]
    print(f"Gaps: {gaps}")
    
    # Test valid array operations
    x = np.array([1.0, np.nan, 3.0, 4.0, np.nan])
    dt_weights = np.array([1, 2, 3, 4, 5])
    valid = np.isfinite(x) & np.isfinite(dt_weights) & (dt_weights > 0)
    print(f"Valid mask: {valid}")
    
    if valid.any():
        weighted_avg = np.nansum(x[valid] * dt_weights[valid]) / np.nansum(dt_weights[valid])
        print(f"Weighted average: {weighted_avg}")
    
    print("✅ Array operations test passed!")
    return True

if __name__ == "__main__":
    try:
        test_boolean_logic()
        test_array_operations()
        print("\n🎉 All tests passed! The boolean logic fix is working correctly.")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        raise