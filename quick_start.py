#!/usr/bin/env python3
"""Quick start script for the Visual Recommendation System."""

import sys
from pathlib import Path
import subprocess
import logging

def main():
    """Quick start demonstration."""
    print("=" * 60)
    print("🖼️  Visual Recommendation System - Quick Start")
    print("=" * 60)
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        # Step 1: Generate sample data
        print("\n📊 Step 1: Generating sample data...")
        subprocess.run([
            sys.executable, "scripts/generate_data.py",
            "--data_dir", "data",
            "--num_images", "20",
            "--num_users", "50",
            "--num_items", "20",
            "--num_interactions", "500"
        ], check=True)
        print("✅ Sample data generated successfully!")
        
        # Step 2: Train and evaluate models
        print("\n🤖 Step 2: Training and evaluating models...")
        subprocess.run([
            sys.executable, "scripts/train_evaluate.py",
            "--config", "configs/default.yaml",
            "--data_dir", "data",
            "--output_dir", "outputs"
        ], check=True)
        print("✅ Model training and evaluation completed!")
        
        # Step 3: Show results
        print("\n📈 Step 3: Model Results")
        print("-" * 40)
        
        # Read and display results
        results_path = Path("outputs/leaderboard.csv")
        if results_path.exists():
            import pandas as pd
            results = pd.read_csv(results_path)
            print(results.to_string(index=False))
        else:
            print("Results file not found. Check outputs directory.")
        
        print("\n🎉 Quick start completed successfully!")
        print("\nNext steps:")
        print("1. Launch the interactive demo: streamlit run scripts/demo.py")
        print("2. Explore the analysis notebook: jupyter notebook notebooks/visual_recommendation_analysis.ipynb")
        print("3. Run tests: pytest tests/ -v")
        print("4. Check outputs/ directory for detailed results")
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Error running command: {e}")
        print("\n❌ Quick start failed. Please check the error messages above.")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        print(f"\n❌ Unexpected error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
