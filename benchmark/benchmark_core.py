#!/usr/bin/env python3
"""
Core benchmark functions for Flat, IVF, and PQ indices.
"""

import time
import psutil
import numpy as np
import faiss
from typing import Dict, Tuple


def build_flat_index(embeddings: np.ndarray, embedding_dim: int, n_queries: int, k: int) -> Tuple[faiss.Index, Dict]:
    """Build and test Flat Index."""
    print("📊 Testing Flat Index...")
    start_time = time.time()
    
    flat_index = faiss.IndexFlatIP(embedding_dim)
    
    # Add vectors in batches
    batch_size = 100000
    n_batches = (embeddings.shape[0] + batch_size - 1) // batch_size
    
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, embeddings.shape[0])
        batch = embeddings[start_idx:end_idx].astype('float32')
        flat_index.add(batch)
        
        progress = (i + 1) / n_batches * 100
        print(f"   📊 Flat Index Progress: {progress:5.1f}% | Batch {i+1:2d}/{n_batches}")
    
    build_time = time.time() - start_time
    memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
    
    return flat_index, {
        'build_time': build_time,
        'memory_mb': memory_mb,
        'index_type': 'flat',
        'vectors': embeddings.shape[0],
        'dimension': embedding_dim
    }


def build_ivf_index(embeddings: np.ndarray, embedding_dim: int, n_queries: int, k: int) -> Tuple[faiss.Index, Dict]:
    """Build and test IVF Index."""
    print("📊 Testing IVF Index...")
    start_time = time.time()
    
    quantizer = faiss.IndexFlatIP(embedding_dim)
    nlist = min(10000, embeddings.shape[0] // 100)
    ivf_index = faiss.IndexIVFFlat(quantizer, embedding_dim, nlist, faiss.METRIC_INNER_PRODUCT)
    
    # Train with subset
    train_size = min(embeddings.shape[0], 1000000)
    train_vectors = embeddings[:train_size].astype('float32')
    print(f"   🎯 Training on {train_size:,} vectors...")
    ivf_index.train(train_vectors)
    
    # Add vectors in batches
    batch_size = 100000
    n_batches = (embeddings.shape[0] + batch_size - 1) // batch_size
    
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, embeddings.shape[0])
        batch = embeddings[start_idx:end_idx].astype('float32')
        ivf_index.add(batch)
        
        progress = (i + 1) / n_batches * 100
        print(f"   📊 IVF Index Progress: {progress:5.1f}% | Batch {i+1:2d}/{n_batches}")
    
    build_time = time.time() - start_time
    memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
    
    return ivf_index, {
        'build_time': build_time,
        'memory_mb': memory_mb,
        'index_type': 'ivf',
        'vectors': embeddings.shape[0],
        'dimension': embedding_dim,
        'nlist': nlist
    }


def build_pq_index(embeddings: np.ndarray, embedding_dim: int, n_queries: int, k: int) -> Tuple[faiss.Index, Dict]:
    """Build and test PQ Index."""
    print("📊 Testing PQ Index...")
    start_time = time.time()
    
    m = min(64, embedding_dim // 8)
    bits = 8
    pq_index = faiss.IndexPQ(embedding_dim, m, bits)
    
    # Train with subset
    train_size = min(embeddings.shape[0], 1000000)
    train_vectors = embeddings[:train_size].astype('float32')
    print(f"   🎯 Training on {train_size:,} vectors...")
    pq_index.train(train_vectors)
    
    # Add vectors in batches
    batch_size = 100000
    n_batches = (embeddings.shape[0] + batch_size - 1) // batch_size
    
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, embeddings.shape[0])
        batch = embeddings[start_idx:end_idx].astype('float32')
        pq_index.add(batch)
        
        progress = (i + 1) / n_batches * 100
        print(f"   📊 PQ Index Progress: {progress:5.1f}% | Batch {i+1:2d}/{n_batches}")
    
    build_time = time.time() - start_time
    memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
    
    return pq_index, {
        'build_time': build_time,
        'memory_mb': memory_mb,
        'index_type': 'pq',
        'vectors': embeddings.shape[0],
        'dimension': embedding_dim,
        'm': m,
        'bits': bits
    }


def test_search_performance(index: faiss.Index, queries: np.ndarray, k: int, n_queries: int) -> Dict:
    """Test search performance of an index."""
    print("   🔍 Testing search...")
    search_start = time.time()
    distances, indices = index.search(queries.astype('float32'), k)
    search_time = time.time() - search_start
    
    return {
        'search_time': search_time,
        'avg_search_time': search_time / n_queries,
        'distances': distances,
        'indices': indices
    }


def calculate_recall(ground_truth_indices: np.ndarray, predicted_indices: np.ndarray) -> float:
    """Calculate recall between ground truth and predicted indices."""
    total_recall = 0
    n_queries = len(ground_truth_indices)
    
    for i in range(n_queries):
        gt_set = set(ground_truth_indices[i])
        pred_set = set(predicted_indices[i])
        
        if len(gt_set) > 0:
            recall = len(gt_set.intersection(pred_set)) / len(gt_set)
            total_recall += recall
    
    return total_recall / n_queries
