#!/usr/bin/env python3
"""
High-performance CPU-optimized FAISS index builder for large-scale datasets.
Designed to challenge high-end hardware (64GB RAM) with realistic workloads.
"""

import time
import psutil
import numpy as np
import faiss
from typing import Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp


def get_system_info():
    """Get system information for monitoring."""
    cpu_count = mp.cpu_count()
    memory_gb = psutil.virtual_memory().total / (1024**3)
    
    return {
        'cpu_count': cpu_count,
        'memory_gb': memory_gb,
        'memory_available_gb': psutil.virtual_memory().available / (1024**3)
    }


def build_high_performance_flat_index(embeddings: np.ndarray) -> Tuple[faiss.Index, Dict]:
    """
    Build high-performance flat index optimized for large datasets.
    """
    print("🚀 Building High-Performance Flat Index...")
    start_time = time.time()
    
    # System info
    sys_info = get_system_info()
    print(f"💻 System: {sys_info['cpu_count']} CPUs, {sys_info['memory_gb']:.1f}GB RAM")
    
    # Create flat index with optimal settings
    index = faiss.IndexFlatIP(embeddings.shape[1])
    
    # Use batch processing for large datasets
    batch_size = 100000
    n_batches = (embeddings.shape[0] + batch_size - 1) // batch_size
    
    print(f"📦 Processing {embeddings.shape[0]:,} vectors in {n_batches} batches...")
    
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, embeddings.shape[0])
        
        batch = embeddings[start_idx:end_idx].astype('float32')
        index.add(batch)
        
        if (i + 1) % 10 == 0:
            memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
            print(f"   Batch {i+1}/{n_batches}: {memory_mb:.1f}MB RAM used")
    
    build_time = time.time() - start_time
    
    # Memory usage
    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    
    return index, {
        'build_time': build_time,
        'memory_mb': memory_mb,
        'index_type': 'flat',
        'vectors': embeddings.shape[0],
        'dimension': embeddings.shape[1]
    }


def build_high_performance_ivf_index(embeddings: np.ndarray, nlist: int = 10000) -> Tuple[faiss.Index, Dict]:
    """
    Build high-performance IVF index for large-scale approximate search.
    """
    print(f"🚀 Building High-Performance IVF Index (nlist={nlist:,})...")
    start_time = time.time()
    
    sys_info = get_system_info()
    print(f"💻 System: {sys_info['cpu_count']} CPUs, {sys_info['memory_gb']:.1f}GB RAM")
    
    # Create quantizer
    quantizer = faiss.IndexFlatIP(embeddings.shape[1])
    
    # Create IVF index with optimal settings
    index = faiss.IndexIVFFlat(quantizer, embeddings.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)
    
    # Train with subset for large datasets
    train_size = min(embeddings.shape[0], 1000000)  # Max 1M for training
    train_vectors = embeddings[:train_size].astype('float32')
    
    print(f"🎯 Training on {train_size:,} vectors...")
    index.train(train_vectors)
    
    # Add vectors in batches
    batch_size = 100000
    n_batches = (embeddings.shape[0] + batch_size - 1) // batch_size
    
    print(f"📦 Adding {embeddings.shape[0]:,} vectors in {n_batches} batches...")
    
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, embeddings.shape[0])
        
        batch = embeddings[start_idx:end_idx].astype('float32')
        index.add(batch)
        
        if (i + 1) % 10 == 0:
            memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
            print(f"   Batch {i+1}/{n_batches}: {memory_mb:.1f}MB RAM used")
    
    build_time = time.time() - start_time
    
    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    
    return index, {
        'build_time': build_time,
        'memory_mb': memory_mb,
        'index_type': 'ivf',
        'vectors': embeddings.shape[0],
        'dimension': embeddings.shape[1],
        'nlist': nlist
    }


def build_high_performance_pq_index(embeddings: np.ndarray, m: int = 64, bits: int = 8) -> Tuple[faiss.Index, Dict]:
    """
    Build high-performance Product Quantization index for memory-efficient search.
    """
    print(f"🚀 Building High-Performance PQ Index (m={m}, bits={bits})...")
    start_time = time.time()
    
    sys_info = get_system_info()
    print(f"💻 System: {sys_info['cpu_count']} CPUs, {sys_info['memory_gb']:.1f}GB RAM")
    
    # Create PQ index
    index = faiss.IndexPQ(embeddings.shape[1], m, bits)
    
    # Train with subset
    train_size = min(embeddings.shape[0], 1000000)
    train_vectors = embeddings[:train_size].astype('float32')
    
    print(f"🎯 Training on {train_size:,} vectors...")
    index.train(train_vectors)
    
    # Add vectors in batches
    batch_size = 100000
    n_batches = (embeddings.shape[0] + batch_size - 1) // batch_size
    
    print(f"📦 Adding {embeddings.shape[0]:,} vectors in {n_batches} batches...")
    
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, embeddings.shape[0])
        
        batch = embeddings[start_idx:end_idx].astype('float32')
        index.add(batch)
        
        if (i + 1) % 10 == 0:
            memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
            print(f"   Batch {i+1}/{n_batches}: {memory_mb:.1f}MB RAM used")
    
    build_time = time.time() - start_time
    
    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    
    return index, {
        'build_time': build_time,
        'memory_mb': memory_mb,
        'index_type': 'pq',
        'vectors': embeddings.shape[0],
        'dimension': embeddings.shape[1],
        'm': m,
        'bits': bits
    }


def search_high_performance_index(index: faiss.Index, queries: np.ndarray, k: int = 100) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Search high-performance index with optimized settings.
    """
    start_time = time.time()
    
    # Use batch processing for large query sets
    if queries.shape[0] > 1000:
        batch_size = 1000
        all_distances = []
        all_indices = []
        
        for i in range(0, queries.shape[0], batch_size):
            batch_queries = queries[i:i+batch_size].astype('float32')
            distances, indices = index.search(batch_queries, k)
            all_distances.append(distances)
            all_indices.append(indices)
        
        distances = np.vstack(all_distances)
        indices = np.vstack(all_indices)
    else:
        distances, indices = index.search(queries.astype('float32'), k)
    
    search_time = time.time() - start_time
    
    return distances, indices, search_time


if __name__ == "__main__":
    # Test high-performance index building
    print("🧪 Testing High-Performance Index Building...")
    
    # Generate large test data
    n_embeddings = 500000  # 500K embeddings
    embedding_dim = 1536
    
    print(f"Generating {n_embeddings:,} embeddings of dimension {embedding_dim}...")
    print("This will use approximately 3-4GB of RAM...")
    
    # Generate data in chunks to avoid memory issues
    chunk_size = 100000
    embeddings_list = []
    
    for i in range(0, n_embeddings, chunk_size):
        chunk_n = min(chunk_size, n_embeddings - i)
        chunk = np.random.randn(chunk_n, embedding_dim).astype('float32')
        chunk = chunk / np.linalg.norm(chunk, axis=1, keepdims=True)
        embeddings_list.append(chunk)
        
        if (i + chunk_size) % 200000 == 0:
            print(f"   Generated {i + chunk_size:,} embeddings...")
    
    embeddings = np.vstack(embeddings_list)
    print(f"✅ Generated {embeddings.shape[0]:,} embeddings successfully!")
    
    # Test high-performance flat index
    try:
        index, stats = build_high_performance_flat_index(embeddings)
        print(f"✅ High-Performance Flat Index built successfully!")
        print(f"   Build time: {stats['build_time']:.2f}s")
        print(f"   Memory: {stats['memory_mb']:.1f}MB")
        print(f"   Vectors: {stats['vectors']:,}")
        
        # Test search
        queries = np.random.randn(100, embedding_dim).astype('float32')
        queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        
        distances, indices, search_time = search_high_performance_index(index, queries, k=100)
        print(f"   Search time: {search_time:.4f}s")
        print(f"   Query throughput: {100/search_time:.0f} queries/second")
        
    except Exception as e:
        print(f"❌ High-performance index failed: {e}")
        import traceback
        traceback.print_exc()
