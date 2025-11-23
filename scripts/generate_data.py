"""Script to generate synthetic data for visual recommendation system."""

import pandas as pd
import numpy as np
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import logging
from typing import List, Dict
import argparse


def create_synthetic_images(output_dir: str, num_images: int = 50):
    """Create synthetic product images for testing.
    
    Args:
        output_dir: Directory to save images.
        num_images: Number of images to create.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Product categories and colors
    categories = {
        'Electronics': ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'],
        'Clothing': ['#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9'],
        'Books': ['#F8C471', '#82E0AA', '#F1948A', '#85C1E9', '#D7BDE2'],
        'Home': ['#F9E79F', '#AED6F1', '#A9DFBF', '#F5B7B1', '#D5DBDB'],
        'Sports': ['#FADBD8', '#D5F4E6', '#FCF3CF', '#D6EAF8', '#FAD7A0']
    }
    
    logger = logging.getLogger(__name__)
    logger.info(f"Creating {num_images} synthetic images...")
    
    for i in range(1, num_images + 1):
        # Select random category and color
        category = random.choice(list(categories.keys()))
        color = random.choice(categories[category])
        
        # Create image
        img = Image.new('RGB', (224, 224), color)
        draw = ImageDraw.Draw(img)
        
        # Add text
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 24)
        except:
            font = ImageFont.load_default()
        
        text = f"Product {i}\n{category}"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        x = (224 - text_width) // 2
        y = (224 - text_height) // 2
        
        draw.text((x, y), text, fill='white', font=font)
        
        # Save image
        img_path = output_path / f"item_{i}.jpg"
        img.save(img_path)
    
    logger.info(f"Synthetic images saved to {output_path}")


def create_synthetic_interactions(num_users: int = 100, 
                                num_items: int = 50,
                                num_interactions: int = 1000) -> pd.DataFrame:
    """Create synthetic user-item interactions.
    
    Args:
        num_users: Number of users.
        num_items: Number of items.
        num_interactions: Number of interactions.
        
    Returns:
        DataFrame with interactions.
    """
    interactions = []
    
    # Create interactions with some patterns
    for _ in range(num_interactions):
        user_id = f"user_{random.randint(1, num_users)}"
        item_id = f"item_{random.randint(1, num_items)}"
        
        # Add some popularity bias
        item_num = int(item_id.split('_')[1])
        if item_num <= 10:  # First 10 items are more popular
            rating = random.choices([3, 4, 5], weights=[1, 2, 3])[0]
        else:
            rating = random.choices([1, 2, 3, 4, 5], weights=[2, 2, 2, 1, 1])[0]
        
        timestamp = random.randint(1000000000, 2000000000)
        
        interactions.append({
            'user_id': user_id,
            'item_id': item_id,
            'rating': rating,
            'timestamp': timestamp
        })
    
    return pd.DataFrame(interactions)


def create_synthetic_items(num_items: int = 50) -> pd.DataFrame:
    """Create synthetic item metadata.
    
    Args:
        num_items: Number of items.
        
    Returns:
        DataFrame with item metadata.
    """
    categories = ['Electronics', 'Clothing', 'Books', 'Home', 'Sports']
    brands = ['BrandA', 'BrandB', 'BrandC', 'BrandD', 'BrandE']
    
    items = []
    for i in range(1, num_items + 1):
        items.append({
            'item_id': f'item_{i}',
            'title': f'Product {i}',
            'category': random.choice(categories),
            'brand': random.choice(brands),
            'price': round(random.uniform(10, 500), 2),
            'description': f'High-quality product {i} with excellent features',
            'tags': f'tag_{i%10}, category_{i%5}, brand_{i%3}'
        })
    
    return pd.DataFrame(items)


def main():
    """Main function to generate synthetic data."""
    parser = argparse.ArgumentParser(description='Generate synthetic data')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Data directory')
    parser.add_argument('--num_images', type=int, default=50,
                       help='Number of images to generate')
    parser.add_argument('--num_users', type=int, default=100,
                       help='Number of users')
    parser.add_argument('--num_items', type=int, default=50,
                       help='Number of items')
    parser.add_argument('--num_interactions', type=int, default=1000,
                       help='Number of interactions')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Generating synthetic data...")
    
    # Create images
    create_synthetic_images(
        str(data_dir / "raw/images"),
        args.num_images
    )
    
    # Create interactions
    interactions = create_synthetic_interactions(
        args.num_users,
        args.num_items,
        args.num_interactions
    )
    interactions.to_csv(data_dir / "interactions.csv", index=False)
    
    # Create items
    items = create_synthetic_items(args.num_items)
    items.to_csv(data_dir / "items.csv", index=False)
    
    logger.info("Synthetic data generation completed!")
    logger.info(f"Created:")
    logger.info(f"- {args.num_images} images in {data_dir}/raw/images/")
    logger.info(f"- {len(interactions)} interactions in {data_dir}/interactions.csv")
    logger.info(f"- {len(items)} items in {data_dir}/items.csv")


if __name__ == "__main__":
    main()
