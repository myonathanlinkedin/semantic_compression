#!/usr/bin/env python3
"""
Compression Metrics Calculation.
Measures compression ratios and quality metrics.
"""

import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import mean_squared_error, cosine_similarity


def calculate_compression_ratio(original_size: int, compressed_size: int) -> float:
    """
    Calculate compression ratio (higher = more compression).
    """
    if compressed_size == 0:
        return float('inf')
    return original_size / compressed_size


def calculate_size_reduction_percentage(original_size: int, compressed_size: int) -> float:
    """
    Calculate percentage reduction in size.
    """
    if original_size == 0:
        return 0.0
    return ((original_size - compressed_size) / original_size) * 100


def calculate_bits_per_dimension(embeddings: np.ndarray, 
                                compressed_embeddings: np.ndarray) -> float:
    """
    Calculate effective bits per dimension after compression.
    """
    original_bits = embeddings.nbytes * 8 / (embeddings.shape[0] * embeddings.shape[1])
    compressed_bits = compressed_embeddings.nbytes * 8 / (compressed_embeddings.shape[0] * compressed_embeddings.shape[1])
    
    return compressed_bits


def calculate_reconstruction_quality(original: np.ndarray, 
                                   reconstructed: np.ndarray) -> Dict[str, float]:
    """
    Calculate various quality metrics for reconstructed embeddings.
    """
    # Mean Squared Error
    mse = mean_squared_error(original, reconstructed)
    
    # Root Mean Squared Error
    rmse = np.sqrt(mse)
    
    # Mean Absolute Error
    mae = np.mean(np.abs(original - reconstructed))
    
    # Cosine Similarity (preserve direction)
    cosine_sims = []
    for i in range(original.shape[0]):
        sim = cosine_similarity(
            original[i:i+1], reconstructed[i:i+1]
        )[0, 0]
        cosine_sims.append(sim)
    
    avg_cosine_sim = np.mean(cosine_sims)
    
    # Peak Signal-to-Noise Ratio (PSNR)
    max_val = np.max(original)
    if mse > 0:
        psnr = 20 * np.log10(max_val / np.sqrt(mse))
    else:
        psnr = float('inf')
    
    # Structural Similarity Index (SSIM) approximation
    # Using correlation coefficient as approximation
    correlation = np.corrcoef(original.flatten(), reconstructed.flatten())[0, 1]
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'cosine_similarity': avg_cosine_sim,
        'psnr': psnr,
        'correlation': correlation
    }


def calculate_semantic_preservation(original_embeddings: np.ndarray,
                                  compressed_embeddings: np.ndarray,
                                  query_embeddings: np.ndarray = None) -> Dict[str, float]:
    """
    Calculate semantic preservation metrics.
    """
    # If no query embeddings provided, use original as queries
    if query_embeddings is None:
        query_embeddings = original_embeddings[:100]  # Use first 100 as queries
    
    # Calculate nearest neighbors for original embeddings
    from sklearn.neighbors import NearestNeighbors
    
    # Original embeddings
    nn_original = NearestNeighbors(n_neighbors=10, metric='cosine')
    nn_original.fit(original_embeddings)
    
    # Compressed embeddings
    nn_compressed = NearestNeighbors(n_neighbors=10, metric='cosine')
    nn_compressed.fit(compressed_embeddings)
    
    # Find neighbors for queries
    original_distances, original_indices = nn_original.kneighbors(query_embeddings)
    compressed_distances, compressed_indices = nn_compressed.kneighbors(query_embeddings)
    
    # Calculate recall@k for different k values
    recall_at_k = {}
    for k in [1, 5, 10]:
        recall_scores = []
        for i in range(len(query_embeddings)):
            original_top_k = set(original_indices[i][:k])
            compressed_top_k = set(compressed_indices[i][:k])
            
            if len(original_top_k) > 0:
                recall = len(original_top_k.intersection(compressed_top_k)) / len(original_top_k)
                recall_scores.append(recall)
        
        recall_at_k[f'recall_at_{k}'] = np.mean(recall_scores)
    
    # Calculate rank correlation
    rank_correlations = []
    for i in range(len(query_embeddings)):
        original_ranks = {idx: rank for rank, idx in enumerate(original_indices[i])}
        compressed_ranks = {idx: rank for rank, idx in enumerate(compressed_indices[i])}
        
        # Find common items
        common_items = set(original_ranks.keys()) & set(compressed_ranks.keys())
        if len(common_items) > 1:
            original_rank_list = [original_ranks[item] for item in common_items]
            compressed_rank_list = [compressed_ranks[item] for item in common_items]
            
            correlation = np.corrcoef(original_rank_list, compressed_rank_list)[0, 1]
            if not np.isnan(correlation):
                rank_correlations.append(correlation)
    
    avg_rank_correlation = np.mean(rank_correlations) if rank_correlations else 0.0
    
    return {
        **recall_at_k,
        'rank_correlation': avg_rank_correlation,
        'n_queries': len(query_embeddings)
    }


def calculate_memory_efficiency(original_embeddings: np.ndarray,
                              compressed_embeddings: np.ndarray) -> Dict[str, float]:
    """
    Calculate memory efficiency metrics.
    """
    original_size = original_embeddings.nbytes
    compressed_size = compressed_embeddings.nbytes
    
    # Basic compression metrics
    compression_ratio = calculate_compression_ratio(original_size, compressed_size)
    size_reduction = calculate_size_reduction_percentage(original_size, compressed_size)
    
    # Memory per vector
    memory_per_vector_original = original_size / original_embeddings.shape[0]
    memory_per_vector_compressed = compressed_size / compressed_embeddings.shape[0]
    
    # Memory per dimension
    memory_per_dim_original = original_size / (original_embeddings.shape[0] * original_embeddings.shape[1])
    memory_per_dim_compressed = compressed_size / (compressed_embeddings.shape[0] * compressed_embeddings.shape[1])
    
    # Effective bits per dimension
    bits_per_dim_original = memory_per_dim_original * 8
    bits_per_dim_compressed = memory_per_dim_compressed * 8
    
    return {
        'compression_ratio': compression_ratio,
        'size_reduction_percent': size_reduction,
        'original_size_bytes': original_size,
        'compressed_size_bytes': compressed_size,
        'memory_per_vector_original': memory_per_vector_original,
        'memory_per_vector_compressed': memory_per_vector_compressed,
        'memory_per_dim_original': memory_per_dim_original,
        'memory_per_dim_compressed': memory_per_dim_compressed,
        'bits_per_dim_original': bits_per_dim_original,
        'bits_per_dim_compressed': bits_per_dim_compressed
    }


def calculate_overall_compression_score(compression_metrics: Dict,
                                      quality_metrics: Dict,
                                      semantic_metrics: Dict,
                                      weights: Dict[str, float] = None) -> float:
    """
    Calculate overall compression score balancing size reduction and quality.
    """
    if weights is None:
        weights = {
            'compression_ratio': 0.4,
            'quality': 0.3,
            'semantic': 0.3
        }
    
    # Normalize compression ratio (log scale for large ratios)
    compression_score = np.log10(compression_metrics['compression_ratio']) / 3.0  # Normalize to 0-1
    
    # Quality score (inverse of MSE, normalized)
    quality_score = 1.0 / (1.0 + quality_metrics['mse'])
    
    # Semantic score (average of recall metrics)
    semantic_score = np.mean([
        semantic_metrics.get('recall_at_1', 0.0),
        semantic_metrics.get('recall_at_5', 0.0),
        semantic_metrics.get('recall_at_10', 0.0)
    ])
    
    # Calculate weighted score
    overall_score = (
        weights['compression_ratio'] * compression_score +
        weights['quality'] * quality_score +
        weights['semantic'] * semantic_score
    )
    
    return overall_score


def generate_compression_report(original_embeddings: np.ndarray,
                              compressed_embeddings: np.ndarray,
                              method_name: str,
                              query_embeddings: np.ndarray = None) -> Dict[str, any]:
    """
    Generate comprehensive compression report.
    """
    print(f"📊 Generating compression report for {method_name}...")
    
    # Calculate all metrics
    memory_metrics = calculate_memory_efficiency(original_embeddings, compressed_embeddings)
    quality_metrics = calculate_reconstruction_quality(original_embeddings, compressed_embeddings)
    semantic_metrics = calculate_semantic_preservation(original_embeddings, compressed_embeddings, query_embeddings)
    
    # Calculate overall score
    overall_score = calculate_overall_compression_score(memory_metrics, quality_metrics, semantic_metrics)
    
    # Compile report
    report = {
        'method_name': method_name,
        'original_shape': original_embeddings.shape,
        'compressed_shape': compressed_embeddings.shape,
        'memory_metrics': memory_metrics,
        'quality_metrics': quality_metrics,
        'semantic_metrics': semantic_metrics,
        'overall_score': overall_score,
        'timestamp': np.datetime64('now')
    }
    
    # Print summary
    print(f"✅ {method_name} Report:")
    print(f"   Compression: {memory_metrics['compression_ratio']:.2f}x")
    print(f"   Size reduction: {memory_metrics['size_reduction_percent']:.1f}%")
    print(f"   Quality (MSE): {quality_metrics['mse']:.6f}")
    print(f"   Semantic (Recall@10): {semantic_metrics['recall_at_10']:.3f}")
    print(f"   Overall score: {overall_score:.3f}")
    
    return report


if __name__ == "__main__":
    print("🧪 Testing Compression Metrics...")
    
    # Generate test data
    n_embeddings = 1000
    embedding_dim = 1536
    
    print(f"Generating {n_embeddings:,} test embeddings...")
    original = np.random.randn(n_embeddings, embedding_dim).astype('float32')
    original = original / np.linalg.norm(original, axis=1, keepdims=True)
    
    # Simulate compressed embeddings (add noise)
    compressed = original + np.random.randn(*original.shape) * 0.1
    compressed = compressed / np.linalg.norm(compressed, axis=1, keepdims=True)
    
    print(f"✅ Generated test data: {original.shape}")
    
    # Test metrics
    print("\n📊 Testing compression metrics...")
    
    memory_metrics = calculate_memory_efficiency(original, compressed)
    quality_metrics = calculate_reconstruction_quality(original, compressed)
    semantic_metrics = calculate_semantic_preservation(original, compressed)
    
    print(f"   Compression ratio: {memory_metrics['compression_ratio']:.2f}x")
    print(f"   Quality MSE: {quality_metrics['mse']:.6f}")
    print(f"   Semantic Recall@10: {semantic_metrics['recall_at_10']:.3f}")
    
    # Generate report
    report = generate_compression_report(original, compressed, "Test_Compression")
    
    print("\n✅ Compression metrics test completed!")
