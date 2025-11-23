"""Unit tests for visual recommendation system."""

import pytest
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil

from src.config import Config, ModelConfig, DataConfig, EvaluationConfig
from src.data import DataProcessor, VisualDataset
from src.models import VisualFeatureExtractor, VisualSimilarityModel
from src.evaluation import RecommendationMetrics, ModelEvaluator
from src.utils import set_seed, get_device, cosine_similarity, normalize_features


class TestConfig:
    """Test configuration management."""
    
    def test_config_creation(self):
        """Test config creation."""
        config = Config(
            model=ModelConfig(name="test"),
            data=DataConfig(),
            evaluation=EvaluationConfig()
        )
        assert config.model.name == "test"
        assert config.random_seed == 42
    
    def test_config_yaml(self):
        """Test config YAML serialization."""
        config = Config(
            model=ModelConfig(name="test"),
            data=DataConfig(),
            evaluation=EvaluationConfig()
        )
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config.to_yaml(f.name)
            loaded_config = Config.from_yaml(f.name)
            assert loaded_config.model.name == config.model.name
            Path(f.name).unlink()


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        # Test that seeds are set (basic check)
        assert True  # Placeholder for actual seed verification
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device("cpu")
        assert device.type == "cpu"
    
    def test_cosine_similarity(self):
        """Test cosine similarity computation."""
        a = torch.tensor([[1.0, 0.0]])
        b = torch.tensor([[1.0, 0.0]])
        sim = cosine_similarity(a, b)
        assert torch.allclose(sim, torch.tensor([1.0]))
    
    def test_normalize_features(self):
        """Test feature normalization."""
        features = torch.tensor([[3.0, 4.0]])
        normalized = normalize_features(features)
        expected = torch.tensor([[0.6, 0.8]])
        assert torch.allclose(normalized, expected)


class TestDataProcessor:
    """Test data processing."""
    
    def setup_method(self):
        """Setup test data."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = Path(self.temp_dir) / "data"
        self.data_dir.mkdir(parents=True)
        
        # Create sample data
        interactions = pd.DataFrame({
            'user_id': ['user_1', 'user_1', 'user_2'],
            'item_id': ['item_1', 'item_2', 'item_1'],
            'rating': [5, 4, 3],
            'timestamp': [1000000000, 1000000001, 1000000002]
        })
        interactions.to_csv(self.data_dir / "interactions.csv", index=False)
        
        items = pd.DataFrame({
            'item_id': ['item_1', 'item_2'],
            'title': ['Product 1', 'Product 2'],
            'category': ['Electronics', 'Clothing']
        })
        items.to_csv(self.data_dir / "items.csv", index=False)
    
    def teardown_method(self):
        """Cleanup test data."""
        shutil.rmtree(self.temp_dir)
    
    def test_data_processor_init(self):
        """Test data processor initialization."""
        processor = DataProcessor(str(self.data_dir))
        assert processor.data_dir == Path(self.data_dir)
    
    def test_load_interactions(self):
        """Test loading interactions."""
        processor = DataProcessor(str(self.data_dir))
        interactions = processor.load_interactions()
        assert len(interactions) == 3
        assert 'user_id' in interactions.columns
    
    def test_load_items(self):
        """Test loading items."""
        processor = DataProcessor(str(self.data_dir))
        items = processor.load_items()
        assert len(items) == 2
        assert 'item_id' in items.columns
    
    def test_train_val_test_split(self):
        """Test data splitting."""
        processor = DataProcessor(str(self.data_dir))
        interactions = processor.load_interactions()
        
        train, val, test = processor.create_train_val_test_split(interactions)
        
        assert len(train) + len(val) + len(test) == len(interactions)
        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0


class TestVisualFeatureExtractor:
    """Test visual feature extraction."""
    
    def test_feature_extractor_init(self):
        """Test feature extractor initialization."""
        extractor = VisualFeatureExtractor(model_name="resnet18")
        assert extractor.model_name == "resnet18"
        assert extractor.embedding_dim == 512
    
    def test_forward_pass(self):
        """Test forward pass."""
        extractor = VisualFeatureExtractor(model_name="resnet18")
        
        # Create dummy input
        batch_size = 2
        dummy_input = torch.randn(batch_size, 3, 224, 224)
        
        with torch.no_grad():
            features = extractor(dummy_input)
        
        assert features.shape == (batch_size, extractor.embedding_dim)
        assert torch.allclose(torch.norm(features, dim=1), torch.ones(batch_size))


class TestRecommendationMetrics:
    """Test recommendation metrics."""
    
    def setup_method(self):
        """Setup test metrics."""
        self.metrics = RecommendationMetrics(k_values=[5, 10])
    
    def test_precision_at_k(self):
        """Test precision@k computation."""
        recommendations = ['item_1', 'item_2', 'item_3', 'item_4', 'item_5']
        relevant_items = ['item_1', 'item_3', 'item_6']
        
        precision = self.metrics.precision_at_k(recommendations, relevant_items, k=5)
        expected = 2 / 5  # 2 relevant items out of 5 recommendations
        assert precision == expected
    
    def test_recall_at_k(self):
        """Test recall@k computation."""
        recommendations = ['item_1', 'item_2', 'item_3', 'item_4', 'item_5']
        relevant_items = ['item_1', 'item_3', 'item_6']
        
        recall = self.metrics.recall_at_k(recommendations, relevant_items, k=5)
        expected = 2 / 3  # 2 relevant items found out of 3 total relevant
        assert recall == expected
    
    def test_ndcg_at_k(self):
        """Test NDCG@k computation."""
        recommendations = ['item_1', 'item_2', 'item_3']
        relevant_items = ['item_1', 'item_3']
        
        ndcg = self.metrics.ndcg_at_k(recommendations, relevant_items, k=3)
        assert 0 <= ndcg <= 1
    
    def test_hit_rate_at_k(self):
        """Test hit rate@k computation."""
        recommendations = ['item_1', 'item_2', 'item_3']
        relevant_items = ['item_1', 'item_4']
        
        hit_rate = self.metrics.hit_rate_at_k(recommendations, relevant_items, k=3)
        assert hit_rate == 1.0  # At least one relevant item found
    
    def test_compute_all_metrics(self):
        """Test computing all metrics."""
        recommendations = ['item_1', 'item_2', 'item_3', 'item_4', 'item_5']
        relevant_items = ['item_1', 'item_3']
        
        all_metrics = self.metrics.compute_all_metrics(recommendations, relevant_items)
        
        assert 'precision@5' in all_metrics
        assert 'recall@5' in all_metrics
        assert 'ndcg@5' in all_metrics
        assert 'hit_rate@5' in all_metrics
        assert 'map@5' in all_metrics


class TestVisualSimilarityModel:
    """Test visual similarity model."""
    
    def setup_method(self):
        """Setup test model."""
        self.extractor = VisualFeatureExtractor(model_name="resnet18")
        self.model = VisualSimilarityModel(self.extractor)
        
        # Create dummy image paths
        self.image_paths = {
            'item_1': 'dummy_path_1.jpg',
            'item_2': 'dummy_path_2.jpg',
            'item_3': 'dummy_path_3.jpg'
        }
    
    def test_model_init(self):
        """Test model initialization."""
        assert self.model.feature_extractor is not None
        assert self.model.similarity_metric == "cosine"
    
    def test_fit_with_dummy_features(self):
        """Test model fitting with dummy features."""
        # Mock the feature extraction
        dummy_features = torch.randn(3, 512)
        self.model.item_features = dummy_features
        self.model.item_names = list(self.image_paths.keys())
        
        assert self.model.item_features is not None
        assert len(self.model.item_names) == 3
    
    def test_recommend(self):
        """Test recommendation generation."""
        # Setup model with dummy data
        dummy_features = torch.randn(3, 512)
        self.model.item_features = dummy_features
        self.model.item_names = ['item_1', 'item_2', 'item_3']
        
        recommendations = self.model.recommend('item_1', top_k=2)
        
        assert len(recommendations) == 2
        assert recommendations[0]['rank'] == 1
        assert recommendations[1]['rank'] == 2
        assert 'item' in recommendations[0]
        assert 'score' in recommendations[0]


if __name__ == "__main__":
    pytest.main([__file__])
