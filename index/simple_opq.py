import time
import psutil
import numpy as np
import faiss

def build_simple_opq_index(embeddings, m=64, bits=8):
    """
    Simple OPQ implementation that actually works.
    """
    print("📊 Building Simple OPQ Index...")
    start_time = time.time()
    
    # Create OPQ transformation
    opq_matrix = faiss.OPQMatrix(embeddings.shape[1], m)
    
    # Train OPQ matrix
    print("   🎯 Training OPQ matrix...")
    opq_matrix.train(embeddings.astype('float32'))
    
    # Apply transformation to embeddings
    print("   🔄 Applying OPQ transformation...")
    transformed_embeddings = opq_matrix.apply_py(embeddings.astype('float32'))
    
    # Create PQ index on transformed data
    print("   🏗️ Building PQ index...")
    pq_index = faiss.IndexPQ(embeddings.shape[1], m, bits)
    pq_index.train(transformed_embeddings)
    pq_index.add(transformed_embeddings)
    
    build_time = time.time() - start_time
    memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
    
    return pq_index, opq_matrix, {
        'build_time': build_time,
        'memory_mb': memory_mb,
        'm': m,
        'bits': bits
    }

def search_opq_index(pq_index, opq_matrix, queries, k=100):
    """
    Search OPQ index correctly.
    """
    # Transform queries using OPQ matrix
    transformed_queries = opq_matrix.apply_py(queries.astype('float32'))
    
    # Search on transformed queries
    start_time = time.time()
    distances, indices = pq_index.search(transformed_queries, k)
    search_time = time.time() - start_time
    
    return distances, indices, search_time

if __name__ == "__main__":
    print("🧪 Testing Simple OPQ...")
    
    # Generate test data
    n_embeddings = 10000
    embedding_dim = 1536
    
    print(f"Generating {n_embeddings:,} test embeddings...")
    embeddings = np.random.randn(n_embeddings, embedding_dim).astype('float32')
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    # Build OPQ index
    pq_index, opq_matrix, stats = build_simple_opq_index(embeddings)
    
    print(f"✅ OPQ built in {stats['build_time']:.2f}s")
    print(f"   Memory: {stats['memory_mb']:.1f}MB")
    
    # Test search
    queries = np.random.randn(10, embedding_dim).astype('float32')
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    
    distances, indices, search_time = search_opq_index(pq_index, opq_matrix, queries, k=10)
    
    print(f"✅ Search completed in {search_time:.4f}s")
    print(f"   Results shape: {distances.shape}")
