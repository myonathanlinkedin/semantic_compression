import faiss
import numpy as np
import time
import psutil
import os


def build_baseline_index(embeddings, index_type="flat"):
    """
    Build a baseline FAISS index for comparison.
    
    Args:
        embeddings: numpy array of embeddings
        index_type: Type of index ("flat", "ivf", "hnsw")
    
    Returns:
        index: FAISS index
        build_time: Time taken to build index
        memory_usage: Memory usage in MB
    """
    d = embeddings.shape[1]  # Dimension
    
    if index_type == "flat":
        # Exact search index
        index = faiss.IndexFlatIP(d)  # Inner product for cosine similarity
    elif index_type == "ivf":
        # Inverted file index
        nlist = min(100, len(embeddings) // 30)  # Number of clusters
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
    elif index_type == "hnsw":
        # Hierarchical Navigable Small World
        index = faiss.IndexHNSWFlat(d, 32)  # 32 neighbors
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 100
    else:
        raise ValueError(f"Unknown index type: {index_type}")
    
    # Measure build time and memory
    start_time = time.time()
    index.add(embeddings)
    build_time = time.time() - start_time
    
    # Get memory usage
    process = psutil.Process(os.getpid())
    memory_usage = process.memory_info().rss / 1024 / 1024  # MB
    
    return index, build_time, memory_usage


def search_baseline_index(index, queries, k=10):
    """
    Search the baseline index.
    
    Args:
        index: FAISS index
        queries: Query embeddings
        k: Number of nearest neighbors to retrieve
    
    Returns:
        distances: Distances to nearest neighbors
        indices: Indices of nearest neighbors
        search_time: Time taken for search
    """
    start_time = time.time()
    distances, indices = index.search(queries, k)
    search_time = time.time() - start_time
    
    return distances, indices, search_time


if __name__ == "__main__":
    # Test the baseline index
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data.synthetic_embeddings import generate_synthetic_embeddings
    
    print("Testing baseline index...")
    embeddings = generate_synthetic_embeddings(1000, 128)
    queries = embeddings[:10]  # Use first 10 as queries
    
    index, build_time, memory = build_baseline_index(embeddings, "flat")
    print(f"Built flat index in {build_time:.4f}s, memory: {memory:.2f}MB")
    
    distances, indices, search_time = search_baseline_index(index, queries, 10)
    print(f"Search time: {search_time:.4f}s")
    print(f"Retrieved {len(indices)} results for {len(queries)} queries")
