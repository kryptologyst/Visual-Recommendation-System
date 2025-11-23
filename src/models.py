"""Visual feature extraction models for recommendation system."""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from typing import Dict, List, Optional, Tuple, Any
import logging
from PIL import Image
import numpy as np

from .utils import get_device, normalize_features


class VisualFeatureExtractor(nn.Module):
    """Base class for visual feature extraction."""
    
    def __init__(self, 
                 model_name: str = "resnet18",
                 pretrained: bool = True,
                 embedding_dim: int = 512,
                 freeze_backbone: bool = False):
        """Initialize visual feature extractor.
        
        Args:
            model_name: Name of the backbone model.
            pretrained: Whether to use pretrained weights.
            embedding_dim: Dimension of output embeddings.
            freeze_backbone: Whether to freeze backbone parameters.
        """
        super().__init__()
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.device = get_device()
        
        # Load backbone model
        self.backbone = self._load_backbone(model_name, pretrained)
        
        # Get feature dimension from backbone
        backbone_dim = self._get_backbone_dim()
        
        # Add projection layer if needed
        if backbone_dim != embedding_dim:
            self.projection = nn.Linear(backbone_dim, embedding_dim)
        else:
            self.projection = nn.Identity()
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        self.logger = logging.getLogger(__name__)
    
    def _load_backbone(self, model_name: str, pretrained: bool) -> nn.Module:
        """Load backbone model."""
        if model_name == "resnet18":
            model = models.resnet18(pretrained=pretrained)
            # Remove final classification layer
            model = nn.Sequential(*list(model.children())[:-1])
        elif model_name == "resnet50":
            model = models.resnet50(pretrained=pretrained)
            model = nn.Sequential(*list(model.children())[:-1])
        elif model_name == "efficientnet_b0":
            model = models.efficientnet_b0(pretrained=pretrained)
            model = nn.Sequential(*list(model.children())[:-1])
        elif model_name == "vit_b_16":
            model = models.vit_b_16(pretrained=pretrained)
            model = nn.Sequential(*list(model.children())[:-1])
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        return model
    
    def _get_backbone_dim(self) -> int:
        """Get feature dimension from backbone."""
        if self.model_name in ["resnet18", "resnet50"]:
            return 512 if self.model_name == "resnet18" else 2048
        elif self.model_name == "efficientnet_b0":
            return 1280
        elif self.model_name == "vit_b_16":
            return 768
        else:
            raise ValueError(f"Unknown backbone dimension for {self.model_name}")
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract visual features from images.
        
        Args:
            images: Input images tensor of shape (batch_size, 3, H, W).
            
        Returns:
            Visual features tensor of shape (batch_size, embedding_dim).
        """
        # Extract features using backbone
        features = self.backbone(images)
        features = features.view(features.size(0), -1)  # Flatten
        
        # Project to desired dimension
        features = self.projection(features)
        
        # Normalize features
        features = normalize_features(features)
        
        return features
    
    def extract_features_batch(self, 
                              image_paths: List[str],
                              batch_size: int = 32) -> torch.Tensor:
        """Extract features for a batch of images.
        
        Args:
            image_paths: List of image file paths.
            batch_size: Batch size for processing.
            
        Returns:
            Features tensor of shape (len(image_paths), embedding_dim).
        """
        self.eval()
        
        # Define transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        all_features = []
        
        with torch.no_grad():
            for i in range(0, len(image_paths), batch_size):
                batch_paths = image_paths[i:i + batch_size]
                batch_images = []
                
                for path in batch_paths:
                    try:
                        image = Image.open(path).convert('RGB')
                        image = transform(image)
                        batch_images.append(image)
                    except Exception as e:
                        self.logger.warning(f"Error loading image {path}: {e}")
                        # Use zero tensor as fallback
                        batch_images.append(torch.zeros(3, 224, 224))
                
                batch_tensor = torch.stack(batch_images).to(self.device)
                batch_features = self.forward(batch_tensor)
                all_features.append(batch_features.cpu())
        
        return torch.cat(all_features, dim=0)


class VisualSimilarityModel:
    """Model for visual similarity-based recommendations."""
    
    def __init__(self, 
                 feature_extractor: VisualFeatureExtractor,
                 similarity_metric: str = "cosine"):
        """Initialize visual similarity model.
        
        Args:
            feature_extractor: Visual feature extractor.
            similarity_metric: Similarity metric to use.
        """
        self.feature_extractor = feature_extractor
        self.similarity_metric = similarity_metric
        self.device = get_device()
        
        # Store item features and names
        self.item_features = None
        self.item_names = None
        
        self.logger = logging.getLogger(__name__)
    
    def fit(self, 
            image_paths: Dict[str, str],
            batch_size: int = 32) -> None:
        """Fit the model by extracting features for all items.
        
        Args:
            image_paths: Dictionary mapping item names to image paths.
            batch_size: Batch size for feature extraction.
        """
        self.logger.info(f"Extracting features for {len(image_paths)} items")
        
        item_names = list(image_paths.keys())
        image_path_list = [image_paths[name] for name in item_names]
        
        # Extract features
        features = self.feature_extractor.extract_features_batch(
            image_path_list, batch_size
        )
        
        self.item_features = features
        self.item_names = item_names
        
        self.logger.info(f"Feature extraction completed. Shape: {features.shape}")
    
    def recommend(self, 
                  query_item: str,
                  top_k: int = 10,
                  exclude_self: bool = True) -> List[Dict[str, Any]]:
        """Get recommendations for a query item.
        
        Args:
            query_item: Name of the query item.
            top_k: Number of recommendations to return.
            exclude_self: Whether to exclude the query item itself.
            
        Returns:
            List of recommendation dictionaries.
        """
        if self.item_features is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if query_item not in self.item_names:
            raise ValueError(f"Query item '{query_item}' not found in items.")
        
        # Get query item index and features
        query_idx = self.item_names.index(query_item)
        query_features = self.item_features[query_idx:query_idx+1]
        
        # Compute similarities
        if self.similarity_metric == "cosine":
            similarities = torch.mm(query_features, self.item_features.t()).squeeze()
        elif self.similarity_metric == "euclidean":
            distances = torch.norm(self.item_features - query_features, dim=1)
            similarities = -distances  # Convert distance to similarity
        else:
            raise ValueError(f"Unknown similarity metric: {self.similarity_metric}")
        
        # Get top-k indices
        if exclude_self:
            similarities[query_idx] = -float('inf')
        
        _, top_indices = torch.topk(similarities, top_k)
        
        # Format recommendations
        recommendations = []
        for i, idx in enumerate(top_indices):
            recommendations.append({
                'item': self.item_names[idx],
                'score': float(similarities[idx]),
                'rank': i + 1
            })
        
        return recommendations
    
    def get_similar_items(self, 
                         item: str,
                         top_k: int = 10) -> List[str]:
        """Get similar items for a given item.
        
        Args:
            item: Item name.
            top_k: Number of similar items to return.
            
        Returns:
            List of similar item names.
        """
        recommendations = self.recommend(item, top_k)
        return [rec['item'] for rec in recommendations]
    
    def compute_similarity_matrix(self) -> torch.Tensor:
        """Compute pairwise similarity matrix.
        
        Returns:
            Similarity matrix of shape (n_items, n_items).
        """
        if self.item_features is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if self.similarity_metric == "cosine":
            return torch.mm(self.item_features, self.item_features.t())
        elif self.similarity_metric == "euclidean":
            n_items = self.item_features.shape[0]
            similarity_matrix = torch.zeros(n_items, n_items)
            for i in range(n_items):
                for j in range(n_items):
                    similarity_matrix[i, j] = -torch.norm(
                        self.item_features[i] - self.item_features[j]
                    ).item()
            return similarity_matrix
        else:
            raise ValueError(f"Unknown similarity metric: {self.similarity_metric}")


class HybridVisualModel:
    """Hybrid model combining visual and collaborative filtering."""
    
    def __init__(self, 
                 visual_model: VisualSimilarityModel,
                 cf_model: Optional[Any] = None):
        """Initialize hybrid model.
        
        Args:
            visual_model: Visual similarity model.
            cf_model: Collaborative filtering model (optional).
        """
        self.visual_model = visual_model
        self.cf_model = cf_model
        self.alpha = 0.7  # Weight for visual similarity
        
        self.logger = logging.getLogger(__name__)
    
    def fit(self, 
            image_paths: Dict[str, str],
            interactions: Optional[pd.DataFrame] = None) -> None:
        """Fit the hybrid model.
        
        Args:
            image_paths: Dictionary mapping item names to image paths.
            interactions: User-item interactions for CF model.
        """
        # Fit visual model
        self.visual_model.fit(image_paths)
        
        # Fit CF model if provided
        if self.cf_model is not None and interactions is not None:
            self.logger.info("Fitting collaborative filtering model")
            # This would be implemented based on the specific CF model
            pass
    
    def recommend(self, 
                  query_item: str,
                  user_id: Optional[str] = None,
                  top_k: int = 10) -> List[Dict[str, Any]]:
        """Get hybrid recommendations.
        
        Args:
            query_item: Name of the query item.
            user_id: User ID for CF recommendations (optional).
            top_k: Number of recommendations to return.
            
        Returns:
            List of recommendation dictionaries.
        """
        # Get visual recommendations
        visual_recs = self.visual_model.recommend(query_item, top_k)
        
        # If no CF model or user_id, return visual recommendations
        if self.cf_model is None or user_id is None:
            return visual_recs
        
        # Get CF recommendations (placeholder implementation)
        cf_recs = []  # This would be implemented based on the CF model
        
        # Combine recommendations (placeholder)
        # In practice, this would involve sophisticated fusion strategies
        return visual_recs
