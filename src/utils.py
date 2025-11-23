"""Utility functions for the visual recommendation system."""

import random
import numpy as np
import torch
from typing import Any, Dict, List, Optional, Tuple, Union
import logging
from pathlib import Path


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: str = "auto") -> torch.device:
    """Get the appropriate device for computation.
    
    Args:
        device: Device specification ("auto", "cpu", "cuda").
        
    Returns:
        PyTorch device object.
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    else:
        return torch.device(device)


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Set up logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR).
        
    Returns:
        Configured logger.
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('visual_recommender.log')
        ]
    )
    return logging.getLogger(__name__)


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute cosine similarity between two tensors.
    
    Args:
        a: First tensor.
        b: Second tensor.
        
    Returns:
        Cosine similarity tensor.
    """
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def euclidean_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute Euclidean distance between two tensors.
    
    Args:
        a: First tensor.
        b: Second tensor.
        
    Returns:
        Euclidean distance tensor.
    """
    return torch.norm(a - b, dim=-1)


def normalize_features(features: torch.Tensor) -> torch.Tensor:
    """Normalize features to unit length.
    
    Args:
        features: Input feature tensor.
        
    Returns:
        Normalized feature tensor.
    """
    return torch.nn.functional.normalize(features, p=2, dim=-1)


def create_directory(path: Union[str, Path]) -> Path:
    """Create directory if it doesn't exist.
    
    Args:
        path: Directory path.
        
    Returns:
        Path object.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_image_paths(data_dir: str, extensions: List[str] = None) -> Dict[str, str]:
    """Load image paths from directory.
    
    Args:
        data_dir: Directory containing images.
        extensions: Allowed image extensions.
        
    Returns:
        Dictionary mapping item names to image paths.
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    data_path = Path(data_dir)
    image_paths = {}
    
    for img_file in data_path.glob('*'):
        if img_file.suffix.lower() in extensions:
            item_name = img_file.stem
            image_paths[item_name] = str(img_file)
    
    return image_paths


def compute_similarity_matrix(features: torch.Tensor, 
                            metric: str = "cosine") -> torch.Tensor:
    """Compute pairwise similarity matrix.
    
    Args:
        features: Feature tensor of shape (n_items, feature_dim).
        metric: Similarity metric ("cosine" or "euclidean").
        
    Returns:
        Similarity matrix of shape (n_items, n_items).
    """
    if metric == "cosine":
        # Normalize features for cosine similarity
        features_norm = normalize_features(features)
        similarity_matrix = torch.mm(features_norm, features_norm.t())
    elif metric == "euclidean":
        # Convert to distance matrix, then similarity
        n_items = features.shape[0]
        similarity_matrix = torch.zeros(n_items, n_items)
        for i in range(n_items):
            for j in range(n_items):
                similarity_matrix[i, j] = -euclidean_distance(
                    features[i:i+1], features[j:j+1]
                ).item()
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    return similarity_matrix


def get_top_k_indices(similarities: torch.Tensor, 
                     k: int, 
                     exclude_self: bool = True) -> torch.Tensor:
    """Get top-k most similar indices.
    
    Args:
        similarities: Similarity scores.
        k: Number of top items to return.
        exclude_self: Whether to exclude the item itself.
        
    Returns:
        Tensor of top-k indices.
    """
    if exclude_self:
        # Set diagonal to very low value to exclude self
        similarities = similarities.clone()
        similarities.fill_diagonal_(-float('inf'))
    
    _, indices = torch.topk(similarities, k, dim=-1)
    return indices


def format_recommendations(item_names: List[str], 
                          scores: List[float], 
                          top_k: int = 10) -> List[Dict[str, Any]]:
    """Format recommendations for display.
    
    Args:
        item_names: List of item names.
        scores: List of similarity scores.
        top_k: Number of recommendations to return.
        
    Returns:
        List of recommendation dictionaries.
    """
    recommendations = []
    for i, (name, score) in enumerate(zip(item_names, scores)):
        if i >= top_k:
            break
        recommendations.append({
            "item": name,
            "score": float(score),
            "rank": i + 1
        })
    
    return recommendations
