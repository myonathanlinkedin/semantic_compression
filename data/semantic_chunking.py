#!/usr/bin/env python3
"""
Semantic Chunking Algorithms for Text Compression.
Implements various strategies to split text into semantic chunks.
"""

import re
import numpy as np
from typing import List, Dict, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity


def split_by_sentences(text: str, max_chunk_size: int = 1000) -> List[str]:
    """
    Split text into chunks by sentences with size limit.
    """
    # Split by sentence endings
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= max_chunk_size:
            current_chunk += sentence + ". "
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks


def split_by_paragraphs(text: str, max_chunk_size: int = 1000) -> List[str]:
    """
    Split text into chunks by paragraphs with size limit.
    """
    paragraphs = text.split('\n\n')
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    
    chunks = []
    current_chunk = ""
    
    for paragraph in paragraphs:
        if len(current_chunk) + len(paragraph) <= max_chunk_size:
            current_chunk += paragraph + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = paragraph + "\n\n"
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks


def semantic_clustering_chunks(texts: List[str], n_clusters: int = 5) -> List[List[str]]:
    """
    Group text chunks by semantic similarity using TF-IDF and clustering.
    """
    if len(texts) < n_clusters:
        return [texts]
    
    # Convert texts to TF-IDF vectors
    vectorizer = TfidfVectorizer(
        max_features=1000,
        stop_words='english',
        ngram_range=(1, 2)
    )
    
    tfidf_matrix = vectorizer.fit_transform(texts)
    
    # Cluster by semantic similarity
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(tfidf_matrix)
    
    # Group texts by cluster
    clusters = [[] for _ in range(n_clusters)]
    for i, label in enumerate(cluster_labels):
        clusters[label].append(texts[i])
    
    return clusters


def adaptive_chunking(text: str, target_chunk_size: int = 1000, 
                     overlap: int = 100) -> List[str]:
    """
    Adaptive chunking that preserves semantic boundaries.
    """
    # First split by sentences
    sentence_chunks = split_by_sentences(text, target_chunk_size)
    
    # If chunks are too small, try paragraph splitting
    if any(len(chunk) < target_chunk_size * 0.5 for chunk in sentence_chunks):
        paragraph_chunks = split_by_paragraphs(text, target_chunk_size)
        
        # Choose the method that gives more balanced chunks
        if len(paragraph_chunks) <= len(sentence_chunks):
            return paragraph_chunks
        else:
            return sentence_chunks
    
    return sentence_chunks


def calculate_chunk_metrics(chunks: List[str]) -> Dict:
    """
    Calculate compression and quality metrics for chunks.
    """
    if not chunks:
        return {}
    
    total_length = sum(len(chunk) for chunk in chunks)
    avg_chunk_length = total_length / len(chunks)
    
    # Calculate compression ratio (assuming original text is concatenated)
    original_size = total_length
    compressed_size = total_length  # For now, no actual compression
    
    # Calculate chunk size distribution
    chunk_lengths = [len(chunk) for chunk in chunks]
    size_variance = np.var(chunk_lengths)
    
    return {
        'n_chunks': len(chunks),
        'total_length': total_length,
        'avg_chunk_length': avg_chunk_length,
        'min_chunk_length': min(chunk_lengths),
        'max_chunk_length': max(chunk_lengths),
        'size_variance': size_variance,
        'compression_ratio': original_size / compressed_size if compressed_size > 0 else 1.0
    }


def semantic_similarity_between_chunks(chunks: List[str]) -> np.ndarray:
    """
    Calculate semantic similarity matrix between chunks.
    """
    if len(chunks) < 2:
        return np.array([[1.0]])
    
    # Convert to TF-IDF vectors
    vectorizer = TfidfVectorizer(
        max_features=500,
        stop_words='english',
        ngram_range=(1, 2)
    )
    
    tfidf_matrix = vectorizer.fit_transform(chunks)
    
    # Calculate cosine similarity
    similarity_matrix = cosine_similarity(tfidf_matrix)
    
    return similarity_matrix


def optimize_chunk_size(text: str, min_size: int = 500, 
                       max_size: int = 2000, step: int = 100) -> Tuple[int, Dict]:
    """
    Find optimal chunk size based on semantic coherence.
    """
    best_size = min_size
    best_score = 0
    
    for size in range(min_size, max_size + 1, step):
        chunks = adaptive_chunking(text, size)
        metrics = calculate_chunk_metrics(chunks)
        
        # Score based on chunk balance and number
        balance_score = 1.0 / (1.0 + metrics['size_variance'])
        chunk_score = 1.0 / (1.0 + abs(len(chunks) - 10))  # Prefer ~10 chunks
        
        total_score = balance_score * 0.6 + chunk_score * 0.4
        
        if total_score > best_score:
            best_score = total_score
            best_size = size
    
    # Get final chunks with best size
    final_chunks = adaptive_chunking(text, best_size)
    final_metrics = calculate_chunk_metrics(final_chunks)
    
    return best_size, final_metrics


if __name__ == "__main__":
    # Test semantic chunking
    print("🧪 Testing Semantic Chunking...")
    
    # Sample text
    sample_text = """
    Machine learning is a subset of artificial intelligence that focuses on algorithms 
    that can learn and make predictions from data. These algorithms build mathematical 
    models based on sample data, known as training data, to make predictions or decisions 
    without being explicitly programmed to perform the task.
    
    Deep learning is a subset of machine learning that uses neural networks with multiple 
    layers to model and understand complex patterns in data. It has been particularly 
    successful in areas like computer vision, natural language processing, and speech recognition.
    
    Natural language processing (NLP) is a branch of artificial intelligence that helps 
    computers understand, interpret, and manipulate human language. NLP combines computational 
    linguistics with statistical, machine learning, and deep learning models.
    
    Vector embeddings are numerical representations of text, images, or other data that 
    capture semantic meaning. They allow us to perform mathematical operations on concepts 
    and find similarities between different pieces of information.
    
    Semantic search is a search technique that understands the context of search queries 
    instead of relying on keyword matching. It uses natural language processing and machine 
    learning to understand the intent behind user queries.
    """
    
    print(f"Original text length: {len(sample_text)} characters")
    
    # Test different chunking methods
    print("\n📊 Testing different chunking methods:")
    
    # Method 1: Sentence-based
    sentence_chunks = split_by_sentences(sample_text, 200)
    print(f"   Sentence chunks: {len(sentence_chunks)} chunks")
    
    # Method 2: Paragraph-based
    paragraph_chunks = split_by_paragraphs(sample_text, 200)
    print(f"   Paragraph chunks: {len(paragraph_chunks)} chunks")
    
    # Method 3: Adaptive
    adaptive_chunks = adaptive_chunking(sample_text, 200)
    print(f"   Adaptive chunks: {len(adaptive_chunks)} chunks")
    
    # Method 4: Optimized
    optimal_size, optimal_metrics = optimize_chunk_size(sample_text)
    print(f"   Optimal chunk size: {optimal_size} characters")
    print(f"   Optimal metrics: {optimal_metrics}")
    
    # Test semantic similarity
    print("\n🔍 Testing semantic similarity between chunks:")
    similarity_matrix = semantic_similarity_between_chunks(adaptive_chunks)
    print(f"   Similarity matrix shape: {similarity_matrix.shape}")
    print(f"   Average similarity: {np.mean(similarity_matrix):.3f}")
    
    print("\n✅ Semantic chunking test completed!")
