"""Main training and evaluation script for visual recommendation system."""

import argparse
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
import yaml

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.config import Config, ModelConfig, DataConfig, EvaluationConfig
from src.data import DataProcessor, VisualDataset, create_data_loaders
from src.models import VisualFeatureExtractor, VisualSimilarityModel, HybridVisualModel
from src.evaluation import RecommendationMetrics, ModelEvaluator
from src.utils import set_seed, setup_logging, get_device


def create_baseline_models(image_paths: Dict[str, str]) -> Dict[str, Any]:
    """Create baseline models for comparison.
    
    Args:
        image_paths: Dictionary mapping item names to image paths.
        
    Returns:
        Dictionary of baseline models.
    """
    models = {}
    
    # Random baseline
    class RandomBaseline:
        def __init__(self, items):
            self.items = list(items.keys())
        
        def recommend(self, query_item: str, top_k: int = 10):
            np.random.seed(hash(query_item) % 2**32)
            candidates = [item for item in self.items if item != query_item]
            selected = np.random.choice(candidates, size=min(top_k, len(candidates)), replace=False)
            return [{'item': item, 'score': np.random.random(), 'rank': i+1} 
                   for i, item in enumerate(selected)]
    
    models['random'] = RandomBaseline(image_paths)
    
    # Popularity baseline
    class PopularityBaseline:
        def __init__(self, items):
            self.items = list(items.keys())
            # Simulate popularity based on item names
            self.popularity = {item: np.random.random() for item in self.items}
        
        def recommend(self, query_item: str, top_k: int = 10):
            candidates = [(item, score) for item, score in self.popularity.items() 
                         if item != query_item]
            candidates.sort(key=lambda x: x[1], reverse=True)
            selected = candidates[:top_k]
            return [{'item': item, 'score': score, 'rank': i+1} 
                   for i, (item, score) in enumerate(selected)]
    
    models['popularity'] = PopularityBaseline(image_paths)
    
    return models


def main():
    """Main training and evaluation function."""
    parser = argparse.ArgumentParser(description='Visual Recommendation System')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Path to data directory')
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Path to output directory')
    parser.add_argument('--log_level', type=str, default='INFO',
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    logger.info("Starting Visual Recommendation System")
    
    # Load configuration
    config_path = Path(args.config)
    if config_path.exists():
        config = Config.from_yaml(str(config_path))
    else:
        logger.warning(f"Config file not found: {config_path}. Using default config.")
        config = Config(
            model=ModelConfig(name="visual_similarity"),
            data=DataConfig(data_dir=args.data_dir),
            evaluation=EvaluationConfig()
        )
    
    # Set random seed
    set_seed(config.random_seed)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize data processor
    data_processor = DataProcessor(config.data.data_dir, config.random_seed)
    
    # Load data
    logger.info("Loading data...")
    interactions = data_processor.load_interactions()
    items = data_processor.load_items()
    image_paths = data_processor.load_image_paths()
    
    # Create train/val/test splits
    train_data, val_data, test_data = data_processor.create_train_val_test_split(
        interactions, val_ratio=0.1, test_ratio=0.1
    )
    
    # Save splits
    train_data.to_csv(output_dir / 'train_data.csv', index=False)
    val_data.to_csv(output_dir / 'val_data.csv', index=False)
    test_data.to_csv(output_dir / 'test_data.csv', index=False)
    
    logger.info(f"Data splits: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")
    
    # Create models
    logger.info("Creating models...")
    
    # Visual similarity model
    device = get_device(config.device)
    feature_extractor = VisualFeatureExtractor(
        model_name=config.model.visual_model,
        embedding_dim=config.model.embedding_dim
    ).to(device)
    
    visual_model = VisualSimilarityModel(feature_extractor)
    
    # Baseline models
    baseline_models = create_baseline_models(image_paths)
    
    # Combine all models
    all_models = {
        'visual_similarity': visual_model,
        **baseline_models
    }
    
    # Train models
    logger.info("Training models...")
    for model_name, model in all_models.items():
        logger.info(f"Training {model_name}...")
        try:
            if hasattr(model, 'fit'):
                if model_name == 'visual_similarity':
                    model.fit(image_paths)
                else:
                    # Baseline models don't need training
                    pass
            logger.info(f"Training completed for {model_name}")
        except Exception as e:
            logger.error(f"Error training {model_name}: {e}")
            continue
    
    # Evaluate models
    logger.info("Evaluating models...")
    
    metrics = RecommendationMetrics(k_values=config.evaluation.k_values)
    evaluator = ModelEvaluator(metrics)
    
    # Evaluate on test data
    results = evaluator.compare_models(all_models, test_data)
    
    # Create leaderboard
    leaderboard = evaluator.create_leaderboard(results, primary_metric="ndcg@10")
    
    # Save results
    results.to_csv(output_dir / 'model_results.csv', index=False)
    leaderboard.to_csv(output_dir / 'leaderboard.csv', index=False)
    
    # Print results
    logger.info("Model Evaluation Results:")
    print("\n" + "="*80)
    print("MODEL LEADERBOARD")
    print("="*80)
    print(leaderboard.to_string(index=False))
    print("="*80)
    
    # Save model artifacts
    logger.info("Saving model artifacts...")
    models_dir = output_dir / 'models'
    models_dir.mkdir(exist_ok=True)
    
    # Save visual model
    torch.save(feature_extractor.state_dict(), models_dir / 'visual_feature_extractor.pth')
    
    # Save configuration
    config.to_yaml(output_dir / 'config.yaml')
    
    logger.info("Training and evaluation completed successfully!")
    logger.info(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
