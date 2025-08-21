import faiss
import numpy as np
import time
import psutil
import os


def build_pq_index(embeddings, m=8, bits=8):
    """
    Build a Product Quantization index for compressed search.
    
    Args:
        embeddings: numpy array of embeddings
        m: Number of subvectors
        bits: Bits per subvector (8 or 16)
    
    Returns:
        index: FAISS PQ index
        build_time: Time taken to build index
        memory_usage: Memory usage in MB
    """
    d = embeddings.shape[1]  # Dimension
    
    # Ensure dimension is divisible by m
    if d % m != 0:
        # Pad with zeros if needed
        pad_size = m - (d % m)
        embeddings_padded = np.pad(embeddings, ((0, 0), (0, pad_size)))
        d = embeddings_padded.shape[1]
    else:
        embeddings_padded = embeddings
    
    # Create PQ index
    index = faiss.IndexPQ(d, m, bits)
    
    # Measure build time and memory
    start_time = time.time()
    index.train(embeddings_padded)
    index.add(embeddings_padded)
    build_time = time.time() - start_time
    
    # Get memory usage
    process = psutil.Process(os.getpid())
    memory_usage = process.memory_info().rss / 1024 / 1024  # MB
    
    return index, build_time, memory_usage, embeddings_padded


def search_pq_index(index, queries, k=10):
    """
    Search the PQ index.
    
    Args:
        index: FAISS PQ index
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


def build_opq_index(embeddings, m=8, bits=8):
    """
    Build an Optimized Product Quantization index.
    
    Args:
        embeddings: numpy array of embeddings
        m: Number of subvectors
        bits: Bits per subvector
    
    Returns:
        index: FAISS OPQ index
        build_time: Time taken to build index
        memory_usage: Memory usage in MB
    """
    d = embeddings.shape[1]  # Dimension
    
    # Ensure dimension is divisible by m
    if d % m != 0:
        pad_size = m - (d % m)
        embeddings_padded = np.pad(embeddings, ((0, 0), (0, pad_size)))
        d = embeddings_padded.shape[1]
    else:
        embeddings_padded = embeddings
    
    # Create OPQ index
    index = faiss.IndexPQ(d, m, bits)
    
    # Apply OPQ transformation
    opq = faiss.OPQMatrix(d, m)
    opq.train(embeddings_padded)
    
    # Create transformed index
    index_opq = faiss.IndexPreTransform(opq, index)
    
    # Measure build time and memory
    start_time = time.time()
    index_opq.train(embeddings_padded)
    index_opq.add(embeddings_padded)
    build_time = time.time() - start_time
    
    # Get memory usage
    process = psutil.Process(os.getpid())
    memory_usage = process.memory_info().rss / 1024 / 1024  # MB
    
    return index_opq, build_time, memory_usage, embeddings_padded


if __name__ == "__main__":
    # Test the PQ index
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data.synthetic_embeddings import generate_synthetic_embeddings
    
    print("Testing PQ index...")
    embeddings = generate_synthetic_embeddings(1000, 128)
    queries = embeddings[:10]
    
    # Test regular PQ
    index, build_time, memory, _ = build_pq_index(embeddings, m=8, bits=8)
    print(f"Built PQ index in {build_time:.4f}s, memory: {memory:.2f}MB")
    
    distances, indices, search_time = search_pq_index(index, queries, 10)
    print(f"PQ search time: {search_time:.4f}s")
    
    # Test OPQ
    index_opq, build_time_opq, memory_opq, _ = build_opq_index(
        embeddings, m=8, bits=8)
    print(f"Built OPQ index in {build_time_opq:.4f}s, memory: {memory_opq:.2f}MB")
    
    distances_opq, indices_opq, search_time_opq = search_pq_index(
        index_opq, queries, 10)
    print(f"OPQ search time: {search_time_opq:.4f}s")
