"""Data loading and preprocessing for visual recommendation system."""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
import random

from .utils import set_seed


class VisualDataset(Dataset):
    """Dataset class for visual recommendation data."""
    
    def __init__(self, 
                 image_paths: Dict[str, str],
                 interactions: Optional[pd.DataFrame] = None,
                 transform: Optional[transforms.Compose] = None,
                 mode: str = "inference"):
        """Initialize the dataset.
        
        Args:
            image_paths: Dictionary mapping item names to image paths.
            interactions: DataFrame with user-item interactions.
            transform: Image transformations.
            mode: Dataset mode ("train", "val", "test", "inference").
        """
        self.image_paths = image_paths
        self.interactions = interactions
        self.mode = mode
        
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform
        
        self.item_names = list(image_paths.keys())
        self.item_to_idx = {name: idx for idx, name in enumerate(self.item_names)}
        
        if interactions is not None:
            self.user_names = sorted(interactions['user_id'].unique())
            self.user_to_idx = {name: idx for idx, name in enumerate(self.user_names)}
    
    def __len__(self) -> int:
        """Return dataset length."""
        if self.mode == "inference":
            return len(self.item_names)
        else:
            return len(self.interactions)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get dataset item."""
        if self.mode == "inference":
            item_name = self.item_names[idx]
            image_path = self.image_paths[item_name]
            
            try:
                image = Image.open(image_path).convert('RGB')
                image = self.transform(image)
            except Exception as e:
                logging.warning(f"Error loading image {image_path}: {e}")
                # Return a black image if loading fails
                image = torch.zeros(3, 224, 224)
            
            return {
                'item_name': item_name,
                'item_idx': idx,
                'image': image
            }
        else:
            # Training mode with interactions
            interaction = self.interactions.iloc[idx]
            user_idx = self.user_to_idx[interaction['user_id']]
            item_idx = self.item_to_idx[interaction['item_id']]
            
            item_name = self.item_names[item_idx]
            image_path = self.image_paths[item_name]
            
            try:
                image = Image.open(image_path).convert('RGB')
                image = self.transform(image)
            except Exception as e:
                logging.warning(f"Error loading image {image_path}: {e}")
                image = torch.zeros(3, 224, 224)
            
            return {
                'user_idx': user_idx,
                'item_idx': item_idx,
                'item_name': item_name,
                'image': image,
                'rating': interaction.get('rating', 1.0)
            }


class DataProcessor:
    """Data processor for visual recommendation system."""
    
    def __init__(self, 
                 data_dir: str = "data",
                 random_seed: int = 42):
        """Initialize data processor.
        
        Args:
            data_dir: Directory containing data files.
            random_seed: Random seed for reproducibility.
        """
        self.data_dir = Path(data_dir)
        self.random_seed = random_seed
        set_seed(random_seed)
        
        self.logger = logging.getLogger(__name__)
    
    def load_interactions(self, 
                         file_path: str = "interactions.csv") -> pd.DataFrame:
        """Load user-item interactions.
        
        Args:
            file_path: Path to interactions file.
            
        Returns:
            DataFrame with interactions.
        """
        interactions_path = self.data_dir / file_path
        
        if not interactions_path.exists():
            self.logger.warning(f"Interactions file not found: {interactions_path}")
            return self._generate_synthetic_interactions()
        
        interactions = pd.read_csv(interactions_path)
        self.logger.info(f"Loaded {len(interactions)} interactions")
        
        return interactions
    
    def load_items(self, file_path: str = "items.csv") -> pd.DataFrame:
        """Load item metadata.
        
        Args:
            file_path: Path to items file.
            
        Returns:
            DataFrame with item metadata.
        """
        items_path = self.data_dir / file_path
        
        if not items_path.exists():
            self.logger.warning(f"Items file not found: {items_path}")
            return self._generate_synthetic_items()
        
        items = pd.read_csv(items_path)
        self.logger.info(f"Loaded {len(items)} items")
        
        return items
    
    def load_image_paths(self, 
                        image_dir: str = "raw/images",
                        extensions: List[str] = None) -> Dict[str, str]:
        """Load image paths from directory.
        
        Args:
            image_dir: Directory containing images.
            extensions: Allowed image extensions.
            
        Returns:
            Dictionary mapping item names to image paths.
        """
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        image_dir_path = self.data_dir / image_dir
        image_paths = {}
        
        if not image_dir_path.exists():
            self.logger.warning(f"Image directory not found: {image_dir_path}")
            return self._generate_synthetic_image_paths()
        
        for img_file in image_dir_path.glob('*'):
            if img_file.suffix.lower() in extensions:
                item_name = img_file.stem
                image_paths[item_name] = str(img_file)
        
        self.logger.info(f"Loaded {len(image_paths)} image paths")
        return image_paths
    
    def create_train_val_test_split(self, 
                                   interactions: pd.DataFrame,
                                   val_ratio: float = 0.1,
                                   test_ratio: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create train/validation/test splits.
        
        Args:
            interactions: DataFrame with interactions.
            val_ratio: Validation set ratio.
            test_ratio: Test set ratio.
            
        Returns:
            Tuple of (train, val, test) DataFrames.
        """
        # Sort by timestamp if available
        if 'timestamp' in interactions.columns:
            interactions = interactions.sort_values('timestamp')
        
        # Create user-based splits (leave-last-k per user)
        train_interactions = []
        val_interactions = []
        test_interactions = []
        
        for user_id in interactions['user_id'].unique():
            user_interactions = interactions[interactions['user_id'] == user_id]
            n_interactions = len(user_interactions)
            
            if n_interactions < 3:
                # If user has too few interactions, put all in train
                train_interactions.append(user_interactions)
            else:
                # Split chronologically
                n_test = max(1, int(n_interactions * test_ratio))
                n_val = max(1, int(n_interactions * val_ratio))
                
                test_interactions.append(user_interactions.tail(n_test))
                val_interactions.append(user_interactions.tail(n_test + n_val).head(n_val))
                train_interactions.append(user_interactions.head(n_interactions - n_test - n_val))
        
        train_df = pd.concat(train_interactions, ignore_index=True)
        val_df = pd.concat(val_interactions, ignore_index=True)
        test_df = pd.concat(test_interactions, ignore_index=True)
        
        self.logger.info(f"Split: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test")
        
        return train_df, val_df, test_df
    
    def _generate_synthetic_interactions(self) -> pd.DataFrame:
        """Generate synthetic interaction data."""
        self.logger.info("Generating synthetic interactions")
        
        # Generate synthetic data
        n_users = 100
        n_items = 50
        n_interactions = 1000
        
        interactions = []
        for _ in range(n_interactions):
            user_id = f"user_{random.randint(1, n_users)}"
            item_id = f"item_{random.randint(1, n_items)}"
            rating = random.choice([1, 2, 3, 4, 5])
            timestamp = random.randint(1000000000, 2000000000)
            
            interactions.append({
                'user_id': user_id,
                'item_id': item_id,
                'rating': rating,
                'timestamp': timestamp
            })
        
        return pd.DataFrame(interactions)
    
    def _generate_synthetic_items(self) -> pd.DataFrame:
        """Generate synthetic item metadata."""
        self.logger.info("Generating synthetic items")
        
        categories = ['Electronics', 'Clothing', 'Books', 'Home', 'Sports']
        items = []
        
        for i in range(1, 51):
            items.append({
                'item_id': f'item_{i}',
                'title': f'Product {i}',
                'category': random.choice(categories),
                'price': round(random.uniform(10, 500), 2),
                'description': f'Description for product {i}'
            })
        
        return pd.DataFrame(items)
    
    def _generate_synthetic_image_paths(self) -> Dict[str, str]:
        """Generate synthetic image paths."""
        self.logger.info("Generating synthetic image paths")
        
        # Create placeholder image paths
        image_paths = {}
        for i in range(1, 51):
            item_name = f'item_{i}'
            image_paths[item_name] = f'data/raw/images/{item_name}.jpg'
        
        return image_paths


def create_data_loaders(dataset: VisualDataset,
                       batch_size: int = 32,
                       num_workers: int = 4,
                       shuffle: bool = True) -> DataLoader:
    """Create data loader for dataset.
    
    Args:
        dataset: Visual dataset.
        batch_size: Batch size.
        num_workers: Number of worker processes.
        shuffle: Whether to shuffle data.
        
    Returns:
        DataLoader instance.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
