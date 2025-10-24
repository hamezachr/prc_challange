#!/usr/bin/env python3
"""
Debug script to reproduce the boolean logic error
"""

import numpy as np
import pandas as pd
import sys
import traceback

def test_problematic_operations():
    """Test operations that might cause the boolean ambiguity error"""
    print("Testing problematic boolean operations...")
    
    # Test 1: Array comparisons in if statements
    try:
        arr = np.array([1, 2, 3, 4, 5])
        # This should cause the error
        if arr > 2:  # This is problematic!
            print("This should not print")
    except ValueError as e:
        print(f"✅ Caught expected error in Test 1: {e}")
    
    # Test 2: Boolean array operations
    try:
        vv = np.array([2.0, -2.0, 0.5, -0.5, 1.5, -1.5])
        alt = np.array([5000, 4000, 8000, 9000, 2000, 7000])
        
        climb = vv > 1.0
        desc = vv < -1.0
        
        # This might be problematic if used in if statement
        cruise_bad = (~climb & ~desc & (alt > 3000))  # Using & instead of np.logical_and
        
        # Test if this causes issues
        if cruise_bad:  # This should cause the error!
            print("This should not print")
            
    except ValueError as e:
        print(f"✅ Caught expected error in Test 2: {e}")
    
    # Test 3: Correct way
    try:
        vv = np.array([2.0, -2.0, 0.5, -0.5, 1.5, -1.5])
        alt = np.array([5000, 4000, 8000, 9000, 2000, 7000])
        
        climb = vv > 1.0
        desc = vv < -1.0
        cruise_good = np.logical_and(np.logical_and(~climb, ~desc), alt > 3000)
        
        # This should work
        if cruise_good.any():
            print("✅ Test 3 passed: Correct boolean logic works")
        
    except Exception as e:
        print(f"❌ Unexpected error in Test 3: {e}")

if __name__ == "__main__":
    try:
        test_problematic_operations()
        print("\n🎉 Debug test completed!")
    except Exception as e:
        print(f"\n❌ Debug test failed: {e}")
        traceback.print_exc()