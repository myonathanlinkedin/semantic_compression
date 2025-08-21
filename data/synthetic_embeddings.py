import numpy as np
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
import time


def generate_synthetic_embeddings(n_embeddings=1000000, embedding_dim=1536, seed=42):
    """
    Generate synthetic embeddings with progress tracking.
    """
    print(f"🚀 Generating {n_embeddings:,} embeddings of dimension {embedding_dim}...")
    print(f"💾 Estimated memory usage: {n_embeddings * embedding_dim * 4 / (1024**3):.1f}GB")
    
    # Set random seed
    np.random.seed(seed)
    
    # Generate embeddings in chunks to show progress
    chunk_size = 100000
    n_chunks = (n_embeddings + chunk_size - 1) // chunk_size
    embeddings_list = []
    
    start_time = time.time()
    
    for i in range(n_chunks):
        chunk_start = i * chunk_size
        chunk_end = min((i + 1) * chunk_size, n_embeddings)
        chunk_size_actual = chunk_end - chunk_start
        
        # Generate chunk
        chunk = np.random.randn(chunk_size_actual, embedding_dim).astype('float32')
        
        # Add some semantic structure by clustering
        n_clusters = max(1, chunk_size_actual // 100)  # Ensure at least 1 cluster
        cluster_centers = np.random.randn(n_clusters, embedding_dim)
        cluster_centers = normalize(cluster_centers, axis=1, norm='l2')
        
        # Assign vectors to clusters with some noise
        for j in range(chunk_size_actual):
            cluster_idx = j % n_clusters
            chunk[j] = cluster_centers[cluster_idx] + np.random.randn(embedding_dim) * 0.1
        
        # Normalize chunk
        chunk = normalize(chunk, axis=1, norm='l2')
        embeddings_list.append(chunk)
        
        # Progress tracking
        progress = (i + 1) / n_chunks * 100
        elapsed = time.time() - start_time
        eta = elapsed / (i + 1) * (n_chunks - i - 1) if i > 0 else 0
        
        print(f"📊 Progress: {progress:5.1f}% | Chunk {i+1:2d}/{n_chunks} | "
              f"Elapsed: {elapsed:5.1f}s | ETA: {eta:5.1f}s")
    
    # Combine all chunks
    print("🔗 Combining chunks...")
    embeddings = np.vstack(embeddings_list)
    
    total_time = time.time() - start_time
    print(f"✅ Generated {embeddings.shape[0]:,} embeddings in {total_time:.1f}s")
    print(f"   Final shape: {embeddings.shape}")
    print(f"   Memory usage: {embeddings.nbytes / (1024**3):.1f}GB")
    
    return embeddings


def generate_query_embeddings(n_queries=1000, embedding_dim=1536, seed=1000):
    """
    Generate query embeddings with progress tracking.
    """
    print(f"🔍 Generating {n_queries:,} query embeddings...")
    
    np.random.seed(seed)
    
    # Generate in chunks if large
    if n_queries > 10000:
        chunk_size = 10000
        n_chunks = (n_queries + chunk_size - 1) // chunk_size
        queries_list = []
        
        for i in range(n_chunks):
            chunk_start = i * chunk_size
            chunk_end = min((i + 1) * chunk_size, n_queries)
            chunk_size_actual = chunk_end - chunk_start
            
            chunk = np.random.randn(chunk_size_actual, embedding_dim).astype('float32')
            chunk = normalize(chunk, axis=1, norm='l2')
            queries_list.append(chunk)
            
            progress = (i + 1) / n_chunks * 100
            print(f"📊 Query Progress: {progress:5.1f}% | Chunk {i+1:2d}/{n_chunks}")
        
        queries = np.vstack(queries_list)
    else:
        queries = np.random.randn(n_queries, embedding_dim).astype('float32')
        queries = normalize(queries, axis=1, norm='l2')
    
    print(f"✅ Generated {queries.shape[0]:,} query embeddings")
    return queries


def create_semantic_chunks(embeddings, chunk_size=100):
    """
    Create semantic chunks from embeddings with progress tracking.
    """
    print(f"🧩 Creating semantic chunks (chunk_size={chunk_size})...")
    
    n_embeddings = embeddings.shape[0]
    n_chunks = (n_embeddings + chunk_size - 1) // chunk_size
    
    chunks = []
    for i in range(n_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, n_embeddings)
        
        chunk = embeddings[start_idx:end_idx]
        chunks.append(chunk)
        
        progress = (i + 1) / n_chunks * 100
        print(f"📊 Chunking Progress: {progress:5.1f}% | Chunk {i+1:2d}/{n_chunks}")
    
    print(f"✅ Created {len(chunks)} semantic chunks")
    return chunks


if __name__ == "__main__":
    # Test the functions
    print("🧪 Testing synthetic embeddings generation...")
    
    # Test with smaller size first
    test_embeddings = generate_synthetic_embeddings(100000, 1536)
    test_queries = generate_query_embeddings(100, 1536)
    
    print(f"✅ Test completed successfully!")
    print(f"   Embeddings: {test_embeddings.shape}")
    print(f"   Queries: {test_queries.shape}")
