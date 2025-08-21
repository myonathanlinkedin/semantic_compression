#!/usr/bin/env python3
"""
GPU-accelerated FAISS index builder for high-end hardware (RTX4090).
Handles large-scale datasets with GPU acceleration.
"""

import time
import psutil
import numpy as np
import faiss
from typing import Dict, Tuple, Optional


def get_gpu_info():
    """Get GPU information for monitoring."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_info = []
            for i in range(gpu_count):
                props = torch.cuda.get_device_properties(i)
                gpu_info.append({
                    'id': i,
                    'name': props.name,
                    'memory_total': props.total_memory / 1024**3,  # GB
                    'memory_free': torch.cuda.get_device_properties(i).total_memory / 1024**3
                })
            return gpu_info
        else:
            return []
    except ImportError:
        return []


def build_gpu_flat_index(embeddings: np.ndarray) -> Tuple[faiss.Index, Dict]:
    """
    Build GPU-accelerated flat index for exact search.
    """
    print("🚀 Building GPU Flat Index...")
    start_time = time.time()
    
    # Get GPU info
    gpu_info = get_gpu_info()
    if not gpu_info:
        print("⚠️  No GPU detected, falling back to CPU")
        return build_cpu_flat_index(embeddings)
    
    print(f"🎮 Using GPU: {gpu_info[0]['name']}")
    
    # Create GPU resource
    res = faiss.StandardGpuResources()
    
    # Create flat index
    index = faiss.IndexFlatIP(embeddings.shape[1])
    
    # Move to GPU
    gpu_index = faiss.index_cpu_to_gpu(res, 0, index)
    
    # Add vectors
    gpu_index.add(embeddings.astype('float32'))
    
    # Move back to CPU for compatibility
    cpu_index = faiss.index_gpu_to_cpu(gpu_index)
    
    build_time = time.time() - start_time
    
    # Memory usage
    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    
    return cpu_index, {
        'build_time': build_time,
        'memory_mb': memory_mb,
        'gpu_used': True,
        'gpu_name': gpu_info[0]['name']
    }


def build_cpu_flat_index(embeddings: np.ndarray) -> Tuple[faiss.Index, Dict]:
    """Fallback to CPU flat index."""
    print("💻 Building CPU Flat Index...")
    start_time = time.time()
    
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype('float32'))
    
    build_time = time.time() - start_time
    
    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    
    return index, {
        'build_time': build_time,
        'memory_mb': memory_mb,
        'gpu_used': False,
        'gpu_name': 'CPU'
    }


def build_gpu_ivf_index(embeddings: np.ndarray, nlist: int = 1000) -> Tuple[faiss.Index, Dict]:
    """
    Build GPU-accelerated IVF index for approximate search.
    """
    print(f"🚀 Building GPU IVF Index (nlist={nlist})...")
    start_time = time.time()
    
    gpu_info = get_gpu_info()
    if not gpu_info:
        print("⚠️  No GPU detected, falling back to CPU")
        return build_cpu_ivf_index(embeddings, nlist)
    
    print(f"🎮 Using GPU: {gpu_info[0]['name']}")
    
    # Create quantizer
    quantizer = faiss.IndexFlatIP(embeddings.shape[1])
    
    # Create IVF index
    index = faiss.IndexIVFFlat(quantizer, embeddings.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)
    
    # GPU acceleration
    res = faiss.StandardGpuResources()
    gpu_index = faiss.index_cpu_to_gpu(res, 0, index)
    
    # Train on GPU
    gpu_index.train(embeddings.astype('float32'))
    
    # Add vectors on GPU
    gpu_index.add(embeddings.astype('float32'))
    
    # Move back to CPU
    cpu_index = faiss.index_gpu_to_cpu(gpu_index)
    
    build_time = time.time() - start_time
    
    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    
    return cpu_index, {
        'build_time': build_time,
        'memory_mb': memory_mb,
        'gpu_used': True,
        'gpu_name': gpu_info[0]['name']
    }


def build_cpu_ivf_index(embeddings: np.ndarray, nlist: int = 1000) -> Tuple[faiss.Index, Dict]:
    """Fallback to CPU IVF index."""
    print(f"💻 Building CPU IVF Index (nlist={nlist})...")
    start_time = time.time()
    
    quantizer = faiss.IndexFlatIP(embeddings.shape[1])
    index = faiss.IndexIVFFlat(quantizer, embeddings.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)
    
    index.train(embeddings.astype('float32'))
    index.add(embeddings.astype('float32'))
    
    build_time = time.time() - start_time
    
    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    
    return index, {
        'build_time': build_time,
        'memory_mb': memory_mb,
        'gpu_used': False,
        'gpu_name': 'CPU'
    }


def search_gpu_index(index: faiss.Index, queries: np.ndarray, k: int = 100) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Search GPU-accelerated index.
    """
    gpu_info = get_gpu_info()
    if not gpu_info:
        return search_cpu_index(index, queries, k)
    
    # Move to GPU for search
    res = faiss.StandardGpuResources()
    gpu_index = faiss.index_cpu_to_gpu(res, 0, index)
    
    start_time = time.time()
    distances, indices = gpu_index.search(queries.astype('float32'), k)
    search_time = time.time() - start_time
    
    return distances, indices, search_time


def search_cpu_index(index: faiss.Index, queries: np.ndarray, k: int = 100) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fallback to CPU search."""
    start_time = time.time()
    distances, indices = index.search(queries.astype('float32'), k)
    search_time = time.time() - start_time
    
    return distances, indices, search_time


if __name__ == "__main__":
    # Test GPU index building
    print("🧪 Testing GPU Index Building...")
    
    # Generate test data
    n_embeddings = 100000
    embedding_dim = 1536
    
    print(f"Generating {n_embeddings:,} embeddings of dimension {embedding_dim}...")
    embeddings = np.random.randn(n_embeddings, embedding_dim).astype('float32')
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    # Test GPU flat index
    try:
        index, stats = build_gpu_flat_index(embeddings)
        print(f"✅ GPU Flat Index built successfully!")
        print(f"   Build time: {stats['build_time']:.4f}s")
        print(f"   Memory: {stats['memory_mb']:.2f}MB")
        print(f"   GPU: {stats['gpu_name']}")
        
        # Test search
        queries = np.random.randn(10, embedding_dim).astype('float32')
        queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        
        distances, indices, search_time = search_gpu_index(index, queries, k=10)
        print(f"   Search time: {search_time:.6f}s")
        
    except Exception as e:
        print(f"❌ GPU index failed: {e}")
        print("Falling back to CPU...")
        
        index, stats = build_cpu_flat_index(embeddings)
        print(f"✅ CPU Flat Index built successfully!")
        print(f"   Build time: {stats['build_time']:.4f}s")
        print(f"   Memory: {stats['memory_mb']:.2f}MB")
