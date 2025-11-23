"""Configuration management for the visual recommendation system."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import yaml
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for recommendation models."""
    name: str
    visual_model: str = "resnet18"
    embedding_dim: int = 512
    similarity_threshold: float = 0.5
    top_k: int = 10


@dataclass
class DataConfig:
    """Configuration for data processing."""
    data_dir: str = "data"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    image_size: tuple = (224, 224)
    batch_size: int = 32
    num_workers: int = 4


@dataclass
class EvaluationConfig:
    """Configuration for evaluation metrics."""
    metrics: List[str] = None
    k_values: List[int] = None
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["precision", "recall", "ndcg", "hit_rate"]
        if self.k_values is None:
            self.k_values = [5, 10, 20]


@dataclass
class Config:
    """Main configuration class."""
    model: ModelConfig
    data: DataConfig
    evaluation: EvaluationConfig
    random_seed: int = 42
    device: str = "auto"
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            model=ModelConfig(**config_dict.get("model", {})),
            data=DataConfig(**config_dict.get("data", {})),
            evaluation=EvaluationConfig(**config_dict.get("evaluation", {})),
            random_seed=config_dict.get("random_seed", 42),
            device=config_dict.get("device", "auto")
        )
    
    def to_yaml(self, config_path: str) -> None:
        """Save configuration to YAML file."""
        config_dict = {
            "model": {
                "name": self.model.name,
                "visual_model": self.model.visual_model,
                "embedding_dim": self.model.embedding_dim,
                "similarity_threshold": self.model.similarity_threshold,
                "top_k": self.model.top_k
            },
            "data": {
                "data_dir": self.data.data_dir,
                "raw_dir": self.data.raw_dir,
                "processed_dir": self.data.processed_dir,
                "image_size": self.data.image_size,
                "batch_size": self.data.batch_size,
                "num_workers": self.data.num_workers
            },
            "evaluation": {
                "metrics": self.evaluation.metrics,
                "k_values": self.evaluation.k_values
            },
            "random_seed": self.random_seed,
            "device": self.device
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
