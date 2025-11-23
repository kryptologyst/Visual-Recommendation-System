"""Streamlit demo application for visual recommendation system."""

import streamlit as st
import pandas as pd
import numpy as np
import torch
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import logging
from typing import Dict, List, Any
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.config import Config, ModelConfig, DataConfig, EvaluationConfig
from src.models import VisualFeatureExtractor, VisualSimilarityModel
from src.evaluation import RecommendationMetrics
from src.utils import set_seed, get_device


# Page configuration
st.set_page_config(
    page_title="Visual Recommendation System",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .recommendation-item {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_data():
    """Load the trained model and data."""
    try:
        # Load configuration
        config_path = Path("configs/default.yaml")
        if config_path.exists():
            config = Config.from_yaml(str(config_path))
        else:
            # Use default config
            config = Config(
                model=ModelConfig(name="visual_similarity"),
                data=DataConfig(),
                evaluation=EvaluationConfig()
            )
        
        # Load feature extractor
        device = get_device(config.device)
        feature_extractor = VisualFeatureExtractor(
            model_name=config.model.visual_model,
            embedding_dim=config.model.embedding_dim
        ).to(device)
        
        # Load trained weights if available
        model_path = Path("outputs/models/visual_feature_extractor.pth")
        if model_path.exists():
            feature_extractor.load_state_dict(torch.load(model_path, map_location=device))
        
        # Create visual model
        visual_model = VisualSimilarityModel(feature_extractor)
        
        # Load image paths (use synthetic if not available)
        image_paths = load_image_paths()
        
        # Fit the model
        visual_model.fit(image_paths)
        
        return visual_model, image_paths, config
        
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, {}, None


def load_image_paths() -> Dict[str, str]:
    """Load image paths from data directory."""
    data_dir = Path("data/raw/images")
    image_paths = {}
    
    if data_dir.exists():
        for img_file in data_dir.glob("*"):
            if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                image_paths[img_file.stem] = str(img_file)
    
    # If no images found, create synthetic paths
    if not image_paths:
        st.warning("No images found in data directory. Using synthetic data.")
        for i in range(1, 21):
            image_paths[f"item_{i}"] = f"data/raw/images/item_{i}.jpg"
    
    return image_paths


def display_recommendations(recommendations: List[Dict[str, Any]], 
                          image_paths: Dict[str, str]):
    """Display recommendations with images and scores."""
    for i, rec in enumerate(recommendations):
        with st.container():
            col1, col2, col3 = st.columns([1, 3, 1])
            
            with col1:
                st.write(f"**Rank {rec['rank']}**")
            
            with col2:
                st.write(f"**{rec['item']}**")
                st.write(f"Similarity Score: {rec['score']:.3f}")
                
                # Try to display image if available
                if rec['item'] in image_paths:
                    try:
                        image_path = image_paths[rec['item']]
                        if Path(image_path).exists():
                            image = Image.open(image_path)
                            st.image(image, width=200)
                        else:
                            st.write("📷 Image not found")
                    except Exception as e:
                        st.write("📷 Image loading error")
                else:
                    st.write("📷 No image available")
            
            with col3:
                # Similarity score bar
                score = rec['score']
                st.progress(score)
                st.write(f"{score:.1%}")
            
            st.divider()


def create_similarity_heatmap(model: VisualSimilarityModel, 
                            items: List[str]):
    """Create similarity heatmap visualization."""
    try:
        # Get similarity matrix
        similarity_matrix = model.compute_similarity_matrix()
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=similarity_matrix.numpy(),
            x=items,
            y=items,
            colorscale='Blues',
            hoverongaps=False
        ))
        
        fig.update_layout(
            title="Item Similarity Matrix",
            xaxis_title="Items",
            yaxis_title="Items",
            width=800,
            height=600
        )
        
        return fig
    except Exception as e:
        st.error(f"Error creating heatmap: {e}")
        return None


def main():
    """Main Streamlit application."""
    # Header
    st.markdown('<h1 class="main-header">🖼️ Visual Recommendation System</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    This demo showcases a visual recommendation system that uses deep learning to extract 
    visual features from product images and recommend similar items based on visual similarity.
    """)
    
    # Load model and data
    with st.spinner("Loading model and data..."):
        model, image_paths, config = load_model_and_data()
    
    if model is None:
        st.error("Failed to load model. Please check the configuration and data.")
        return
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # Model selection
    model_type = st.sidebar.selectbox(
        "Model Type",
        ["Visual Similarity", "Random Baseline", "Popularity Baseline"]
    )
    
    # Recommendation parameters
    top_k = st.sidebar.slider("Number of Recommendations", 1, 20, 10)
    similarity_threshold = st.sidebar.slider("Similarity Threshold", 0.0, 1.0, 0.5)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["Recommendations", "Item Search", "Model Analysis", "About"])
    
    with tab1:
        st.header("Get Recommendations")
        
        # Query item selection
        available_items = list(image_paths.keys())
        query_item = st.selectbox(
            "Select an item to get recommendations for:",
            available_items
        )
        
        if st.button("Get Recommendations"):
            with st.spinner("Computing recommendations..."):
                try:
                    recommendations = model.recommend(query_item, top_k=top_k)
                    
                    # Filter by similarity threshold
                    filtered_recs = [rec for rec in recommendations 
                                  if rec['score'] >= similarity_threshold]
                    
                    if filtered_recs:
                        st.success(f"Found {len(filtered_recs)} recommendations for '{query_item}'")
                        display_recommendations(filtered_recs, image_paths)
                    else:
                        st.warning(f"No recommendations found above threshold {similarity_threshold}")
                        
                except Exception as e:
                    st.error(f"Error getting recommendations: {e}")
    
    with tab2:
        st.header("Item Search and Similarity")
        
        # Item search
        search_term = st.text_input("Search for items:", placeholder="Enter item name...")
        
        if search_term:
            matching_items = [item for item in available_items 
                           if search_term.lower() in item.lower()]
            
            if matching_items:
                st.write(f"Found {len(matching_items)} matching items:")
                for item in matching_items[:10]:  # Show first 10
                    if st.button(f"Get similar to: {item}", key=f"search_{item}"):
                        with st.spinner("Finding similar items..."):
                            try:
                                recommendations = model.recommend(item, top_k=top_k)
                                st.write(f"**Items similar to '{item}':**")
                                display_recommendations(recommendations, image_paths)
                            except Exception as e:
                                st.error(f"Error: {e}")
            else:
                st.write("No matching items found.")
    
    with tab3:
        st.header("Model Analysis")
        
        # Model metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Items", len(image_paths))
        
        with col2:
            st.metric("Model Type", config.model.visual_model)
        
        with col3:
            st.metric("Embedding Dim", config.model.embedding_dim)
        
        with col4:
            st.metric("Device", str(get_device(config.device)))
        
        # Similarity heatmap
        st.subheader("Item Similarity Matrix")
        if st.button("Generate Similarity Heatmap"):
            with st.spinner("Computing similarity matrix..."):
                try:
                    # Use subset of items for visualization
                    subset_items = available_items[:10]  # Limit for performance
                    fig = create_similarity_heatmap(model, subset_items)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Error creating heatmap: {e}")
        
        # Model performance (placeholder)
        st.subheader("Model Performance")
        st.info("Performance metrics would be displayed here after model evaluation.")
        
        # Sample recommendations
        st.subheader("Sample Recommendations")
        sample_item = st.selectbox("Select item for sample:", available_items[:5])
        
        if st.button("Show Sample"):
            try:
                recommendations = model.recommend(sample_item, top_k=5)
                st.write(f"**Top 5 recommendations for '{sample_item}':**")
                
                for rec in recommendations:
                    st.write(f"{rec['rank']}. {rec['item']} (Score: {rec['score']:.3f})")
                    
            except Exception as e:
                st.error(f"Error: {e}")
    
    with tab4:
        st.header("About This System")
        
        st.markdown("""
        ## Visual Recommendation System
        
        This system uses deep learning to extract visual features from product images 
        and recommend similar items based on visual similarity.
        
        ### Features:
        - **Visual Feature Extraction**: Uses pre-trained CNN models (ResNet, EfficientNet, ViT)
        - **Similarity Computation**: Cosine similarity between visual embeddings
        - **Real-time Recommendations**: Fast inference for interactive demos
        - **Multiple Models**: Support for various backbone architectures
        
        ### How it Works:
        1. **Feature Extraction**: Images are processed through a pre-trained CNN
        2. **Embedding Generation**: Visual features are extracted and normalized
        3. **Similarity Computation**: Cosine similarity between item embeddings
        4. **Recommendation Ranking**: Items are ranked by similarity scores
        
        ### Use Cases:
        - E-commerce product recommendations
        - Visual content discovery
        - Style-based recommendations
        - Cross-domain visual similarity
        
        ### Technical Details:
        - **Framework**: PyTorch
        - **Models**: ResNet18/50, EfficientNet, Vision Transformer
        - **Similarity**: Cosine similarity
        - **Evaluation**: Precision@K, Recall@K, NDCG@K, Hit Rate@K
        """)
        
        # System information
        st.subheader("System Information")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Configuration:**")
            st.write(f"- Model: {config.model.visual_model}")
            st.write(f"- Embedding Dim: {config.model.embedding_dim}")
            st.write(f"- Device: {get_device(config.device)}")
        
        with col2:
            st.write("**Data:**")
            st.write(f"- Total Items: {len(image_paths)}")
            st.write(f"- Image Format: RGB")
            st.write(f"- Input Size: 224x224")


if __name__ == "__main__":
    main()
