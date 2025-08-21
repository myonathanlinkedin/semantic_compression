#!/usr/bin/env python3
"""
Embedding Compression Algorithms.
Implements actual compression techniques for embeddings.
"""

import numpy as np
import faiss
from typing import Dict, Tuple, List
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def pca_compression(embeddings: np.ndarray, 
                   target_dim: int = 128) -> Tuple[np.ndarray, Dict]:
    """
    Compress embeddings using PCA dimensionality reduction.
    """
    print(f"🔧 Compressing embeddings from {embeddings.shape[1]}D to {target_dim}D using PCA...")
    
    # Standardize embeddings
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)
    
    # Apply PCA
    pca = PCA(n_components=target_dim, random_state=42)
    compressed_embeddings = pca.fit_transform(embeddings_scaled)
    
    # Calculate compression metrics
    original_size = embeddings.nbytes
    compressed_size = compressed_embeddings.nbytes
    compression_ratio = original_size / compressed_size
    
    # Calculate information preservation
    explained_variance_ratio = np.sum(pca.explained_variance_ratio_)
    
    metrics = {
        'compression_ratio': compression_ratio,
        'original_size_bytes': original_size,
        'compressed_size_bytes': compressed_size,
        'original_dim': embeddings.shape[1],
        'compressed_dim': target_dim,
        'explained_variance_ratio': explained_variance_ratio,
        'compression_method': 'PCA'
    }
    
    print(f"✅ PCA compression: {compression_ratio:.2f}x size reduction")
    print(f"   Explained variance: {explained_variance_ratio:.3f}")
    
    return compressed_embeddings, metrics


def pq_compression(embeddings: np.ndarray, 
                  m: int = 64, bits: int = 8) -> Tuple[np.ndarray, Dict]:
    """
    Compress embeddings using Product Quantization.
    """
    print(f"🔧 Compressing embeddings using PQ (m={m}, bits={bits})...")
    
    # Create PQ index
    index = faiss.IndexPQ(embeddings.shape[1], m, bits)
    
    # Train on embeddings
    index.train(embeddings.astype('float32'))
    
    # Add vectors
    index.add(embeddings.astype('float32'))
    
    # Get compressed representation
    compressed_embeddings = index.reconstruct_n(0, embeddings.shape[0])
    
    # Calculate compression metrics
    original_size = embeddings.nbytes
    compressed_size = compressed_embeddings.nbytes
    compression_ratio = original_size / compressed_size
    
    # Calculate reconstruction error
    mse = np.mean((embeddings - compressed_embeddings) ** 2)
    
    metrics = {
        'compression_ratio': compression_ratio,
        'original_size_bytes': original_size,
        'compressed_size_bytes': compressed_size,
        'm': m,
        'bits': bits,
        'mse': mse,
        'compression_method': 'PQ'
    }
    
    print(f"✅ PQ compression: {compression_ratio:.2f}x size reduction")
    print(f"   Reconstruction MSE: {mse:.6f}")
    
    return compressed_embeddings, metrics


def opq_compression(embeddings: np.ndarray, 
                   m: int = 64, bits: int = 8) -> Tuple[np.ndarray, Dict]:
    """
    Compress embeddings using Optimized Product Quantization.
    """
    print(f"🔧 Compressing embeddings using OPQ (m={m}, bits={bits})...")
    
    # Create OPQ transformation
    opq_matrix = faiss.OPQMatrix(embeddings.shape[1], m)
    opq_matrix.train(embeddings.astype('float32'))
    
    # Apply transformation
    transformed_embeddings = opq_matrix.apply_py(embeddings.astype('float32'))
    
    # Create PQ index on transformed data
    index = faiss.IndexPQ(embeddings.shape[1], m, bits)
    index.train(transformed_embeddings)
    index.add(transformed_embeddings)
    
    # Get compressed representation
    compressed_embeddings = index.reconstruct_n(0, transformed_embeddings.shape[0])
    
    # Inverse transform
    compressed_embeddings = opq_matrix.apply_py(compressed_embeddings, inverse=True)
    
    # Calculate compression metrics
    original_size = embeddings.nbytes
    compressed_size = compressed_embeddings.nbytes
    compression_ratio = original_size / compressed_size
    
    # Calculate reconstruction error
    mse = np.mean((embeddings - compressed_embeddings) ** 2)
    
    metrics = {
        'compression_ratio': compression_ratio,
        'original_size_bytes': original_size,
        'compressed_size_bytes': compressed_size,
        'm': m,
        'bits': bits,
        'mse': mse,
        'compression_method': 'OPQ'
    }
    
    print(f"✅ OPQ compression: {compression_ratio:.2f}x size reduction")
    print(f"   Reconstruction MSE: {mse:.6f}")
    
    return compressed_embeddings, metrics


def scalar_quantization(embeddings: np.ndarray, 
                       bits: int = 8) -> Tuple[np.ndarray, Dict]:
    """
    Compress embeddings using scalar quantization.
    """
    print(f"🔧 Compressing embeddings using {bits}-bit scalar quantization...")
    
    # Find min/max for each dimension
    min_vals = np.min(embeddings, axis=0)
    max_vals = np.max(embeddings, axis=0)
    
    # Quantize to specified bits
    scale = (2 ** bits - 1) / (max_vals - min_vals)
    quantized = np.round((embeddings - min_vals) * scale)
    
    # Dequantize
    compressed_embeddings = quantized / scale + min_vals
    
    # Calculate compression metrics
    original_size = embeddings.nbytes
    compressed_size = compressed_embeddings.nbytes
    compression_ratio = original_size / compressed_size
    
    # Calculate reconstruction error
    mse = np.mean((embeddings - compressed_embeddings) ** 2)
    
    metrics = {
        'compression_ratio': compression_ratio,
        'original_size_bytes': original_size,
        'compressed_size_bytes': compressed_size,
        'bits': bits,
        'mse': mse,
        'compression_method': 'ScalarQuantization'
    }
    
    print(f"✅ Scalar quantization: {compression_ratio:.2f}x size reduction")
    print(f"   Reconstruction MSE: {mse:.6f}")
    
    return compressed_embeddings, metrics


def hybrid_compression(embeddings: np.ndarray, 
                      pca_dim: int = 256, 
                      pq_m: int = 32, 
                      pq_bits: int = 8) -> Tuple[np.ndarray, Dict]:
    """
    Hybrid compression: PCA + PQ for optimal compression.
    """
    print(f"🔧 Applying hybrid compression: PCA({pca_dim}D) + PQ(m={pq_m}, bits={pq_bits})...")
    
    # Step 1: PCA compression
    pca_compressed, pca_metrics = pca_compression(embeddings, pca_dim)
    
    # Step 2: PQ compression on PCA result
    pq_compressed, pq_metrics = pq_compression(pca_compressed, pq_m, pq_bits)
    
    # Calculate overall metrics
    original_size = embeddings.nbytes
    final_size = pq_compressed.nbytes
    total_compression_ratio = original_size / final_size
    
    # Calculate cumulative reconstruction error
    pca_mse = pca_metrics.get('mse', 0)
    pq_mse = pq_metrics.get('mse', 0)
    total_mse = pca_mse + pq_mse
    
    metrics = {
        'compression_ratio': total_compression_ratio,
        'original_size_bytes': original_size,
        'final_size_bytes': final_size,
        'pca_compression': pca_metrics['compression_ratio'],
        'pq_compression': pq_metrics['compression_ratio'],
        'pca_dim': pca_dim,
        'pq_m': pq_m,
        'pq_bits': pq_bits,
        'total_mse': total_mse,
        'compression_method': 'Hybrid_PCA_PQ'
    }
    
    print(f"✅ Hybrid compression: {total_compression_ratio:.2f}x total size reduction")
    print(f"   PCA: {pca_metrics['compression_ratio']:.2f}x, PQ: {pq_metrics['compression_ratio']:.2f}x")
    
    return pq_compressed, metrics


def compare_compression_methods(embeddings: np.ndarray) -> Dict[str, Dict]:
    """
    Compare all compression methods on the same embeddings.
    """
    print("🔍 Comparing compression methods...")
    
    results = {}
    
    # Test different methods
    methods = [
        ('PCA_128', lambda: pca_compression(embeddings, 128)),
        ('PCA_256', lambda: pca_compression(embeddings, 256)),
        ('PQ_64_8', lambda: pq_compression(embeddings, 64, 8)),
        ('PQ_32_8', lambda: pq_compression(embeddings, 32, 8)),
        ('OPQ_64_8', lambda: opq_compression(embeddings, 64, 8)),
        ('Scalar_8bit', lambda: scalar_quantization(embeddings, 8)),
        ('Hybrid', lambda: hybrid_compression(embeddings, 256, 32, 8))
    ]
    
    for method_name, method_func in methods:
        try:
            print(f"\n📊 Testing {method_name}...")
            compressed, metrics = method_func()
            results[method_name] = metrics
            results[method_name]['compressed_embeddings'] = compressed
            
        except Exception as e:
            print(f"❌ {method_name} failed: {e}")
            results[method_name] = {'error': str(e)}
    
    return results


if __name__ == "__main__":
    print("🧪 Testing Embedding Compression...")
    
    # Generate test embeddings
    n_embeddings = 1000
    embedding_dim = 1536
    
    print(f"Generating {n_embeddings:,} test embeddings of dimension {embedding_dim}...")
    embeddings = np.random.randn(n_embeddings, embedding_dim).astype('float32')
    
    # Normalize embeddings
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    print(f"✅ Generated embeddings: {embeddings.shape}")
    print(f"   Memory usage: {embeddings.nbytes / (1024**2):.2f}MB")
    
    # Compare compression methods
    results = compare_compression_methods(embeddings)
    
    print("\n📊 Compression Results Summary:")
    print("=" * 60)
    
    for method, metrics in results.items():
        if 'error' not in metrics:
            print(f"{method:15s}: {metrics['compression_ratio']:6.2f}x reduction, "
                  f"MSE: {metrics.get('mse', 0):.6f}")
        else:
            print(f"{method:15s}: FAILED - {metrics['error']}")
    
    print("\n✅ Embedding compression test completed!")
