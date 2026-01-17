#!/usr/bin/env python3
"""
Quick Start Script - Run Complete Pipeline
Executes all notebooks in sequence to generate complete analysis
"""

import subprocess
import os
import sys
from datetime import datetime

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60 + "\n")

def run_notebook(notebook_path):
    """Execute a Jupyter notebook"""
    print(f"Running: {notebook_path}")
    
    try:
        cmd = f"jupyter nbconvert --to notebook --execute {notebook_path} --inplace"
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"✅ Completed: {notebook_path}\n")
            return True
        else:
            print(f"❌ Failed: {notebook_path}")
            print(f"Error: {result.stderr}\n")
            return False
    except Exception as e:
        print(f"❌ Error running {notebook_path}: {str(e)}\n")
        return False

def main():
    """Main execution function"""
    print_header("QUANTITATIVE TRADING SYSTEM - QUICK START")
    
    start_time = datetime.now()
    
    # Check if running from correct directory
    if not os.path.exists('notebooks'):
        print("❌ Error: Please run this script from the project root directory")
        sys.exit(1)
    
    # Check if Jupyter is installed
    try:
        subprocess.run("jupyter --version", shell=True, capture_output=True, check=True)
    except:
        print("❌ Error: Jupyter is not installed or not in PATH")
        print("Install with: pip install jupyter")
        sys.exit(1)
    
    # List of notebooks in order
    notebooks = [
        "notebooks/01_data_acquisition.ipynb",
        "notebooks/02_data_cleaning.ipynb",
        "notebooks/03_feature_engineering.ipynb",
        "notebooks/04_regime_detection.ipynb",
        "notebooks/05_baseline_strategy.ipynb",
        "notebooks/06_ml_models.ipynb",
        "notebooks/07_outlier_analysis.ipynb"
    ]
    
    results = {}
    
    for notebook in notebooks:
        if os.path.exists(notebook):
            print_header(f"STEP {notebooks.index(notebook) + 1}/{len(notebooks)}")
            success = run_notebook(notebook)
            results[notebook] = success
            
            if not success:
                print(f"\n⚠️  Stopping execution due to failure in {notebook}")
                break
        else:
            print(f"⚠️  Notebook not found: {notebook}")
            print(f"   Create it first using the notebook generator\n")
            results[notebook] = False
    
    # Print summary
    print_header("EXECUTION SUMMARY")
    
    for notebook, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{status}: {notebook}")
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print(f"\nTotal execution time: {duration:.2f} seconds")
    
    # Check overall success
    if all(results.values()):
        print("\n🎉 All notebooks executed successfully!")
        print("\nNext steps:")
        print("1. Check results/ folder for output files")
        print("2. Check plots/ folder for visualizations")
        print("3. Review models/ folder for trained models")
        print("4. Open notebooks in Jupyter to see detailed analysis")
    else:
        print("\n⚠️  Some notebooks failed. Please check the errors above.")
        print("You may need to:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Create missing notebooks")
        print("3. Check data availability")

if __name__ == "__main__":
    main()
