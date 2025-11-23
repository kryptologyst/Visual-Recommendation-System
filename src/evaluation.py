"""Evaluation metrics and model comparison for visual recommendation system."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging
from collections import defaultdict
import torch


class RecommendationMetrics:
    """Class for computing recommendation metrics."""
    
    def __init__(self, k_values: List[int] = None):
        """Initialize metrics calculator.
        
        Args:
            k_values: List of k values for top-k metrics.
        """
        if k_values is None:
            k_values = [5, 10, 20]
        self.k_values = k_values
        
        self.logger = logging.getLogger(__name__)
    
    def precision_at_k(self, 
                      recommendations: List[str], 
                      relevant_items: List[str], 
                      k: int) -> float:
        """Compute Precision@K.
        
        Args:
            recommendations: List of recommended items.
            relevant_items: List of relevant items.
            k: Number of top recommendations to consider.
            
        Returns:
            Precision@K score.
        """
        if k == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        relevant_set = set(relevant_items)
        
        if len(top_k_recs) == 0:
            return 0.0
        
        precision = sum(1 for item in top_k_recs if item in relevant_set) / len(top_k_recs)
        return precision
    
    def recall_at_k(self, 
                    recommendations: List[str], 
                    relevant_items: List[str], 
                    k: int) -> float:
        """Compute Recall@K.
        
        Args:
            recommendations: List of recommended items.
            relevant_items: List of relevant items.
            k: Number of top recommendations to consider.
            
        Returns:
            Recall@K score.
        """
        if len(relevant_items) == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        relevant_set = set(relevant_items)
        
        recall = sum(1 for item in top_k_recs if item in relevant_set) / len(relevant_items)
        return recall
    
    def ndcg_at_k(self, 
                  recommendations: List[str], 
                  relevant_items: List[str], 
                  k: int) -> float:
        """Compute NDCG@K.
        
        Args:
            recommendations: List of recommended items.
            relevant_items: List of relevant items.
            k: Number of top recommendations to consider.
            
        Returns:
            NDCG@K score.
        """
        if len(relevant_items) == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        relevant_set = set(relevant_items)
        
        # Compute DCG
        dcg = 0.0
        for i, item in enumerate(top_k_recs):
            if item in relevant_set:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1) = 0
        
        # Compute IDCG (ideal DCG)
        idcg = 0.0
        for i in range(min(k, len(relevant_items))):
            idcg += 1.0 / np.log2(i + 2)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def hit_rate_at_k(self, 
                      recommendations: List[str], 
                      relevant_items: List[str], 
                      k: int) -> float:
        """Compute Hit Rate@K.
        
        Args:
            recommendations: List of recommended items.
            relevant_items: List of relevant items.
            k: Number of top recommendations to consider.
            
        Returns:
            Hit Rate@K score (0 or 1).
        """
        top_k_recs = recommendations[:k]
        relevant_set = set(relevant_items)
        
        return 1.0 if any(item in relevant_set for item in top_k_recs) else 0.0
    
    def map_at_k(self, 
                 recommendations: List[str], 
                 relevant_items: List[str], 
                 k: int) -> float:
        """Compute MAP@K.
        
        Args:
            recommendations: List of recommended items.
            relevant_items: List of relevant items.
            k: Number of top recommendations to consider.
            
        Returns:
            MAP@K score.
        """
        if len(relevant_items) == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        relevant_set = set(relevant_items)
        
        precision_sum = 0.0
        relevant_count = 0
        
        for i, item in enumerate(top_k_recs):
            if item in relevant_set:
                relevant_count += 1
                precision_sum += relevant_count / (i + 1)
        
        if relevant_count == 0:
            return 0.0
        
        return precision_sum / len(relevant_items)
    
    def compute_all_metrics(self, 
                           recommendations: List[str], 
                           relevant_items: List[str]) -> Dict[str, float]:
        """Compute all metrics for given recommendations.
        
        Args:
            recommendations: List of recommended items.
            relevant_items: List of relevant items.
            
        Returns:
            Dictionary of metric scores.
        """
        metrics = {}
        
        for k in self.k_values:
            metrics[f'precision@{k}'] = self.precision_at_k(recommendations, relevant_items, k)
            metrics[f'recall@{k}'] = self.recall_at_k(recommendations, relevant_items, k)
            metrics[f'ndcg@{k}'] = self.ndcg_at_k(recommendations, relevant_items, k)
            metrics[f'hit_rate@{k}'] = self.hit_rate_at_k(recommendations, relevant_items, k)
            metrics[f'map@{k}'] = self.map_at_k(recommendations, relevant_items, k)
        
        return metrics


class DiversityMetrics:
    """Class for computing diversity and novelty metrics."""
    
    def __init__(self):
        """Initialize diversity metrics calculator."""
        self.logger = logging.getLogger(__name__)
    
    def intra_list_diversity(self, 
                           recommendations: List[str],
                           similarity_matrix: Optional[np.ndarray] = None) -> float:
        """Compute intra-list diversity.
        
        Args:
            recommendations: List of recommended items.
            similarity_matrix: Item similarity matrix (optional).
            
        Returns:
            Intra-list diversity score.
        """
        if len(recommendations) < 2:
            return 0.0
        
        if similarity_matrix is None:
            # Use simple category-based diversity if no similarity matrix
            return 0.5  # Placeholder
        
        # Compute average pairwise dissimilarity
        total_dissimilarity = 0.0
        count = 0
        
        for i in range(len(recommendations)):
            for j in range(i + 1, len(recommendations)):
                # Assuming recommendations are indices in similarity matrix
                similarity = similarity_matrix[i, j]
                dissimilarity = 1.0 - similarity
                total_dissimilarity += dissimilarity
                count += 1
        
        return total_dissimilarity / count if count > 0 else 0.0
    
    def coverage(self, 
                all_recommendations: List[List[str]], 
                total_items: int) -> float:
        """Compute catalog coverage.
        
        Args:
            all_recommendations: List of recommendation lists for all users.
            total_items: Total number of items in catalog.
            
        Returns:
            Coverage score.
        """
        recommended_items = set()
        for recs in all_recommendations:
            recommended_items.update(recs)
        
        return len(recommended_items) / total_items
    
    def novelty(self, 
               recommendations: List[str],
               item_popularity: Dict[str, float]) -> float:
        """Compute novelty score.
        
        Args:
            recommendations: List of recommended items.
            item_popularity: Dictionary mapping items to popularity scores.
            
        Returns:
            Average novelty score.
        """
        if len(recommendations) == 0:
            return 0.0
        
        novelty_scores = []
        for item in recommendations:
            popularity = item_popularity.get(item, 0.0)
            novelty = 1.0 - popularity  # Higher novelty for less popular items
            novelty_scores.append(novelty)
        
        return np.mean(novelty_scores)


class ModelEvaluator:
    """Main evaluator class for comparing models."""
    
    def __init__(self, 
                 metrics: RecommendationMetrics,
                 diversity_metrics: Optional[DiversityMetrics] = None):
        """Initialize model evaluator.
        
        Args:
            metrics: Recommendation metrics calculator.
            diversity_metrics: Diversity metrics calculator (optional).
        """
        self.metrics = metrics
        self.diversity_metrics = diversity_metrics or DiversityMetrics()
        
        self.logger = logging.getLogger(__name__)
    
    def evaluate_model(self, 
                      model: Any,
                      test_data: pd.DataFrame,
                      item_features: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
        """Evaluate a single model.
        
        Args:
            model: Recommendation model to evaluate.
            test_data: Test dataset with user-item interactions.
            item_features: Additional item features (optional).
            
        Returns:
            Dictionary of evaluation metrics.
        """
        all_metrics = defaultdict(list)
        
        # Group test data by user
        user_groups = test_data.groupby('user_id')
        
        for user_id, user_data in user_groups:
            # Get user's relevant items
            relevant_items = user_data['item_id'].tolist()
            
            # Get recommendations for each relevant item
            for item_id in relevant_items:
                try:
                    recommendations = model.recommend(item_id, top_k=max(self.metrics.k_values))
                    rec_items = [rec['item'] for rec in recommendations]
                    
                    # Compute metrics
                    user_metrics = self.metrics.compute_all_metrics(rec_items, relevant_items)
                    
                    for metric_name, score in user_metrics.items():
                        all_metrics[metric_name].append(score)
                        
                except Exception as e:
                    self.logger.warning(f"Error evaluating for user {user_id}, item {item_id}: {e}")
                    continue
        
        # Average metrics across all evaluations
        avg_metrics = {}
        for metric_name, scores in all_metrics.items():
            avg_metrics[metric_name] = np.mean(scores) if scores else 0.0
        
        return avg_metrics
    
    def compare_models(self, 
                      models: Dict[str, Any],
                      test_data: pd.DataFrame,
                      item_features: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """Compare multiple models.
        
        Args:
            models: Dictionary mapping model names to model instances.
            test_data: Test dataset.
            item_features: Additional item features (optional).
            
        Returns:
            DataFrame with model comparison results.
        """
        results = []
        
        for model_name, model in models.items():
            self.logger.info(f"Evaluating model: {model_name}")
            
            try:
                metrics = self.evaluate_model(model, test_data, item_features)
                metrics['model'] = model_name
                results.append(metrics)
            except Exception as e:
                self.logger.error(f"Error evaluating model {model_name}: {e}")
                continue
        
        return pd.DataFrame(results)
    
    def create_leaderboard(self, 
                          results_df: pd.DataFrame,
                          primary_metric: str = "ndcg@10") -> pd.DataFrame:
        """Create model leaderboard.
        
        Args:
            results_df: Results DataFrame from compare_models.
            primary_metric: Primary metric for ranking.
            
        Returns:
            Sorted leaderboard DataFrame.
        """
        if primary_metric not in results_df.columns:
            self.logger.warning(f"Primary metric {primary_metric} not found. Using first available metric.")
            primary_metric = results_df.columns[1]  # Skip 'model' column
        
        leaderboard = results_df.sort_values(primary_metric, ascending=False)
        leaderboard['rank'] = range(1, len(leaderboard) + 1)
        
        return leaderboard
