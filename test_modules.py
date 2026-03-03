#!/usr/bin/env python3
"""
Test script to verify all modules are working correctly
"""

import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test all required imports"""
    try:
        print("Testing imports...")
        
        # Core libraries
        import pandas as pd
        import numpy as np
        import plotly.express as px
        import plotly.graph_objects as go
        import matplotlib.pyplot as plt
        import seaborn as sns
        import streamlit as st
        import sklearn
        
        print("✅ Core libraries imported successfully")
        
        # Project modules
        from data_processor import DataProcessor
        from eda_visualizer import EDAVisualizer
        from model_trainer import ModelTrainer
        
        print("✅ Project modules imported successfully")
        
        # Test basic functionality
        dp = DataProcessor()
        viz = EDAVisualizer()
        mt = ModelTrainer()
        
        print("✅ Module instantiation successful")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_data_loading():
    """Test data loading functionality"""
    try:
        print("\nTesting data loading...")
        dp = DataProcessor()
        df = dp.load_data()
        print(f"✅ Data loaded successfully: {df.shape}")
        return True
    except Exception as e:
        print(f"❌ Data loading error: {e}")
        return False

if __name__ == "__main__":
    print("🔧 Customer Value Level Classifier - Module Test")
    print("=" * 50)
    
    imports_ok = test_imports()
    
    if imports_ok:
        data_ok = test_data_loading()
        
        if data_ok:
            print("\n🎉 All tests passed! Application should work correctly.")
        else:
            print("\n⚠️ Data loading failed. Check dataset path.")
    else:
        print("\n❌ Import tests failed. Check package installation.")
    
    print("=" * 50)
