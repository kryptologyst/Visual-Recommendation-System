# Visual Recommendation System

A production-ready visual recommendation system that uses deep learning to extract visual features from product images and recommend similar items based on visual similarity.

## Overview

This project implements a comprehensive visual recommendation system that leverages pre-trained convolutional neural networks to extract visual features from product images and provide recommendations based on visual similarity. The system is designed for e-commerce platforms, content discovery, and visual content recommendation scenarios.

## Features

- **Visual Feature Extraction**: Uses pre-trained CNN models (ResNet, EfficientNet, Vision Transformer)
- **Multiple Similarity Metrics**: Cosine similarity, Euclidean distance
- **Comprehensive Evaluation**: Precision@K, Recall@K, NDCG@K, Hit Rate@K, MAP@K
- **Baseline Comparisons**: Random, Popularity-based baselines
- **Interactive Demo**: Streamlit-based web interface
- **Production Ready**: Clean code, type hints, comprehensive testing
- **Configurable**: YAML-based configuration management

## Project Structure

```
visual_recommendation_system/
├── src/                    # Source code modules
│   ├── config.py          # Configuration management
│   ├── data.py            # Data loading and preprocessing
│   ├── models.py          # Visual feature extraction and similarity models
│   ├── evaluation.py      # Evaluation metrics and model comparison
│   └── utils.py           # Utility functions
├── scripts/               # Executable scripts
│   ├── train_evaluate.py  # Main training and evaluation script
│   ├── demo.py           # Streamlit demo application
│   └── generate_data.py   # Synthetic data generation
├── configs/               # Configuration files
│   └── default.yaml       # Default configuration
├── data/                  # Data directory
│   ├── raw/              # Raw data files
│   └── processed/         # Processed data files
├── tests/                 # Unit tests
├── notebooks/             # Jupyter notebooks (optional)
├── assets/                # Static assets
├── requirements.txt       # Python dependencies
├── pyproject.toml         # Project configuration
└── README.md             # This file
```

## Installation

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (optional, for faster training)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Visual-Recommendation-System.git
cd Visual-Recommendation-System
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Generate synthetic data (optional):
```bash
python scripts/generate_data.py --num_images 50 --num_interactions 1000
```

## Quick Start

### 1. Generate Sample Data

```bash
python scripts/generate_data.py --data_dir data --num_images 50 --num_users 100 --num_items 50 --num_interactions 1000
```

### 2. Train and Evaluate Models

```bash
python scripts/train_evaluate.py --config configs/default.yaml --data_dir data --output_dir outputs
```

### 3. Launch Interactive Demo

```bash
streamlit run scripts/demo.py
```

## Usage

### Configuration

The system uses YAML configuration files. Key configuration options:

```yaml
model:
  name: "visual_similarity"
  visual_model: "resnet18"        # resnet18, resnet50, efficientnet_b0, vit_b_16
  embedding_dim: 512
  similarity_threshold: 0.5
  top_k: 10

data:
  data_dir: "data"
  image_size: [224, 224]
  batch_size: 32

evaluation:
  metrics: ["precision", "recall", "ndcg", "hit_rate", "map"]
  k_values: [5, 10, 20]
```

### Data Format

#### Interactions CSV (`data/interactions.csv`)
```csv
user_id,item_id,rating,timestamp
user_1,item_1,5,1000000000
user_1,item_2,4,1000000001
user_2,item_1,3,1000000002
```

#### Items CSV (`data/items.csv`)
```csv
item_id,title,category,price,description
item_1,Product 1,Electronics,99.99,High-quality product
item_2,Product 2,Clothing,49.99,Fashionable item
```

#### Images Directory (`data/raw/images/`)
- Place product images in this directory
- Supported formats: JPG, JPEG, PNG, BMP, TIFF
- Images will be automatically resized to 224x224

### API Usage

```python
from src.models import VisualFeatureExtractor, VisualSimilarityModel
from src.data import DataProcessor

# Load data
processor = DataProcessor("data")
image_paths = processor.load_image_paths()

# Create model
extractor = VisualFeatureExtractor(model_name="resnet18")
model = VisualSimilarityModel(extractor)

# Train model
model.fit(image_paths)

# Get recommendations
recommendations = model.recommend("item_1", top_k=10)
for rec in recommendations:
    print(f"{rec['rank']}. {rec['item']} (Score: {rec['score']:.3f})")
```

## Models

### Visual Similarity Model

The core model uses pre-trained CNNs to extract visual features and computes similarity using cosine similarity:

- **Feature Extraction**: ResNet18/50, EfficientNet-B0, Vision Transformer
- **Similarity Metric**: Cosine similarity between normalized embeddings
- **Recommendation**: Top-K items ranked by similarity score

### Baseline Models

- **Random Baseline**: Random item selection
- **Popularity Baseline**: Items ranked by popularity

### Hybrid Model (Future Enhancement)

Combines visual similarity with collaborative filtering for improved recommendations.

## Evaluation Metrics

The system supports comprehensive evaluation metrics:

- **Precision@K**: Fraction of recommended items that are relevant
- **Recall@K**: Fraction of relevant items that are recommended
- **NDCG@K**: Normalized Discounted Cumulative Gain
- **Hit Rate@K**: Fraction of queries with at least one relevant recommendation
- **MAP@K**: Mean Average Precision

### Model Comparison

The system automatically compares multiple models and generates a leaderboard:

```bash
python scripts/train_evaluate.py
```

Results are saved to `outputs/leaderboard.csv` and `outputs/model_results.csv`.

## Interactive Demo

The Streamlit demo provides an interactive interface for:

- **Item Recommendations**: Select an item to get visual similarity recommendations
- **Item Search**: Search for items and explore similar products
- **Model Analysis**: View similarity matrices and model performance
- **Real-time Visualization**: Interactive plots and metrics

Launch the demo:
```bash
streamlit run scripts/demo.py
```

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

The test suite covers:
- Configuration management
- Data processing
- Model functionality
- Evaluation metrics
- Utility functions

## Development

### Code Quality

The project uses modern Python development practices:

- **Type Hints**: Full type annotation coverage
- **Documentation**: Google-style docstrings
- **Code Formatting**: Black + Ruff
- **Testing**: Comprehensive unit tests with pytest

### Pre-commit Hooks

Install pre-commit hooks:
```bash
pip install pre-commit
pre-commit install
```

### Adding New Models

To add a new visual model:

1. Extend `VisualFeatureExtractor` in `src/models.py`
2. Add model configuration in `src/config.py`
3. Update tests in `tests/test_visual_recommender.py`

### Adding New Metrics

To add evaluation metrics:

1. Extend `RecommendationMetrics` in `src/evaluation.py`
2. Add metric configuration in `src/config.py`
3. Update tests

## Performance

### Optimization Tips

- **GPU Acceleration**: Use CUDA for faster feature extraction
- **Batch Processing**: Increase batch size for better GPU utilization
- **Model Selection**: ResNet18 for speed, ResNet50/EfficientNet for accuracy
- **Caching**: Feature embeddings are cached for faster inference

### Benchmarking

Typical performance on a modern GPU:
- **ResNet18**: ~100 images/second
- **ResNet50**: ~50 images/second
- **EfficientNet-B0**: ~80 images/second

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size in configuration
2. **Image Loading Errors**: Check image file formats and paths
3. **Import Errors**: Ensure all dependencies are installed
4. **Slow Performance**: Use GPU acceleration or reduce image resolution

### Debug Mode

Enable debug logging:
```bash
python scripts/train_evaluate.py --log_level DEBUG
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{visual_recommendation_system,
  title={Visual Recommendation System},
  author={Kryptologyst},
  year={2025},
  url={https://github.com/kryptologyst/Visual-Recommendation-System}
}
```

## Acknowledgments

- PyTorch team for the deep learning framework
- Torchvision team for pre-trained models
- Streamlit team for the web interface framework
- The open-source community for various libraries and tools
# Visual-Recommendation-System
