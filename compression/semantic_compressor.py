#!/usr/bin/env python3
"""
Semantic Compression Algorithms for Text Chunks.
Implements actual text compression techniques, not just embedding compression.
"""

import re
import gzip
import zlib
import bz2
import lzma
import numpy as np
from typing import Dict, List, Tuple, Any
from collections import Counter
import hashlib


def calculate_text_entropy(text: str) -> float:
    """
    Calculate Shannon entropy of text (measure of information content).
    """
    if not text:
        return 0.0
    
    # Count character frequencies
    char_counts = Counter(text)
    text_length = len(text)
    
    # Calculate entropy
    entropy = 0.0
    for count in char_counts.values():
        probability = count / text_length
        if probability > 0:
            entropy -= probability * np.log2(probability)
    
    return entropy


def run_length_encoding(text: str) -> Tuple[str, Dict]:
    """
    Basic run-length encoding compression.
    """
    if not text:
        return "", {}
    
    compressed = ""
    count = 1
    current_char = text[0]
    
    for char in text[1:]:
        if char == current_char:
            count += 1
        else:
            if count > 1:
                compressed += str(count) + current_char
            else:
                compressed += current_char
            current_char = char
            count = 1
    
    # Handle last character
    if count > 1:
        compressed += str(count) + current_char
    else:
        compressed += current_char
    
    # Calculate metrics
    original_size = len(text.encode('utf-8'))
    compressed_size = len(compressed.encode('utf-8'))
    compression_ratio = original_size / compressed_size if compressed_size > 0 else 1.0
    
    metrics = {
        'compression_ratio': compression_ratio,
        'original_size_bytes': original_size,
        'compressed_size_bytes': compressed_size,
        'method': 'RunLengthEncoding'
    }
    
    return compressed, metrics


def dictionary_compression(text: str, min_pattern_length: int = 3) -> Tuple[str, Dict]:
    """
    Dictionary-based compression using repeated patterns.
    """
    if len(text) < min_pattern_length * 2:
        return text, {'compression_ratio': 1.0, 'method': 'Dictionary'}
    
    # Find repeated patterns
    patterns = {}
    for length in range(min_pattern_length, min(len(text) // 2, 20)):
        for i in range(len(text) - length + 1):
            pattern = text[i:i+length]
            if pattern in patterns:
                patterns[pattern] += 1
            else:
                patterns[pattern] = 1
    
    # Filter patterns that appear multiple times
    repeated_patterns = {k: v for k, v in patterns.items() if v > 1}
    
    if not repeated_patterns:
        return text, {'compression_ratio': 1.0, 'method': 'Dictionary'}
    
    # Sort by frequency and length
    sorted_patterns = sorted(
        repeated_patterns.items(), 
        key=lambda x: (x[1], len(x[0])), 
        reverse=True
    )
    
    # Create dictionary (limit to top patterns)
    dictionary = {}
    compressed = text
    
    for i, (pattern, freq) in enumerate(sorted_patterns[:10]):  # Top 10 patterns
        if len(pattern) * freq > len(pattern) + 2:  # Worth replacing
            placeholder = f"@{i}@"
            dictionary[placeholder] = pattern
            compressed = compressed.replace(pattern, placeholder)
    
    # Add dictionary to compressed text
    if dictionary:
        dict_str = "|".join([f"{k}:{v}" for k, v in dictionary.items()])
        compressed = f"#DICT#{dict_str}#END#{compressed}"
    
    # Calculate metrics
    original_size = len(text.encode('utf-8'))
    compressed_size = len(compressed.encode('utf-8'))
    compression_ratio = original_size / compressed_size if compressed_size > 0 else 1.0
    
    metrics = {
        'compression_ratio': compression_ratio,
        'original_size_bytes': original_size,
        'compressed_size_bytes': compressed_size,
        'n_patterns': len(dictionary),
        'method': 'Dictionary'
    }
    
    return compressed, metrics


def semantic_token_compression(text: str) -> Tuple[str, Dict]:
    """
    Compress text by replacing semantic tokens with shorter codes.
    """
    # Common word replacements
    common_words = {
        'the': 'T', 'and': '&', 'for': '4', 'to': '2', 'in': 'I',
        'is': '=', 'are': 'R', 'you': 'U', 'with': 'W', 'that': 'TH',
        'this': 'TS', 'have': 'H', 'from': 'FR', 'they': 'TY',
        'said': 'SD', 'each': 'EA', 'which': 'WH', 'she': 'SH',
        'do': 'D', 'how': 'HW', 'their': 'TR', 'if': 'IF',
        'will': 'WL', 'up': 'UP', 'other': 'OT', 'about': 'AB',
        'out': 'OT', 'many': 'MY', 'then': 'TN', 'them': 'TM'
    }
    
    compressed = text.lower()
    
    # Replace common words
    for word, code in common_words.items():
        # Use word boundaries to avoid partial replacements
        compressed = re.sub(r'\b' + word + r'\b', code, compressed)
    
    # Replace common patterns
    compressed = re.sub(r'\b(\w+)\s+\1\b', r'\1²', compressed)  # Repeated words
    compressed = re.sub(r'\b(\w+)\s+(\w+)\s+\1\s+\2\b', r'\1\2²', compressed)  # Repeated phrases
    
    # Calculate metrics
    original_size = len(text.encode('utf-8'))
    compressed_size = len(compressed.encode('utf-8'))
    compression_ratio = original_size / compressed_size if compressed_size > 0 else 1.0
    
    metrics = {
        'compression_ratio': compression_ratio,
        'original_size_bytes': original_size,
        'compressed_size_bytes': compressed_size,
        'n_replacements': len(common_words),
        'method': 'SemanticToken'
    }
    
    return compressed, metrics


def hybrid_text_compression(text: str) -> Tuple[str, Dict]:
    """
    Combine multiple compression techniques for optimal results.
    """
    print("🔧 Applying hybrid text compression...")
    
    # Step 1: Semantic token compression
    step1_compressed, step1_metrics = semantic_token_compression(text)
    
    # Step 2: Dictionary compression
    step2_compressed, step2_metrics = dictionary_compression(step1_compressed)
    
    # Step 3: Run-length encoding
    final_compressed, step3_metrics = run_length_encoding(step2_compressed)
    
    # Calculate overall metrics
    original_size = len(text.encode('utf-8'))
    final_size = len(final_compressed.encode('utf-8'))
    total_compression_ratio = original_size / final_size if final_size > 0 else 1.0
    
    # Calculate cumulative compression
    step1_ratio = step1_metrics['compression_ratio']
    step2_ratio = step2_metrics['compression_ratio']
    step3_ratio = step3_metrics['compression_ratio']
    
    metrics = {
        'compression_ratio': total_compression_ratio,
        'original_size_bytes': original_size,
        'final_size_bytes': final_size,
        'step1_ratio': step1_ratio,
        'step2_ratio': step2_ratio,
        'step3_ratio': step3_ratio,
        'method': 'Hybrid_Text'
    }
    
    print(f"✅ Hybrid compression: {total_compression_ratio:.2f}x total reduction")
    print(f"   Step 1 (Semantic): {step1_ratio:.2f}x")
    print(f"   Step 2 (Dictionary): {step2_ratio:.2f}x")
    print(f"   Step 3 (RLE): {step3_ratio:.2f}x")
    
    return final_compressed, metrics


def standard_compression_comparison(text: str) -> Dict[str, Dict]:
    """
    Compare standard compression algorithms.
    """
    print("🔍 Comparing standard compression algorithms...")
    
    results = {}
    
    # Test different methods
    methods = [
        ('Gzip', lambda: gzip.compress(text.encode('utf-8'))),
        ('Bzip2', lambda: bz2.compress(text.encode('utf-8'))),
        ('LZMA', lambda: lzma.compress(text.encode('utf-8'))),
        ('Zlib', lambda: zlib.compress(text.encode('utf-8')))
    ]
    
    original_size = len(text.encode('utf-8'))
    
    for method_name, method_func in methods:
        try:
            print(f"   Testing {method_name}...")
            compressed = method_func()
            
            compression_ratio = original_size / len(compressed) if compressed else 1.0
            
            results[method_name] = {
                'compression_ratio': compression_ratio,
                'original_size_bytes': original_size,
                'compressed_size_bytes': len(compressed),
                'method': method_name
            }
            
        except Exception as e:
            print(f"   ❌ {method_name} failed: {e}")
            results[method_name] = {'error': str(e)}
    
    return results


def calculate_compression_quality(original: str, compressed: str) -> Dict[str, float]:
    """
    Calculate quality metrics for text compression.
    """
    # Size metrics
    original_size = len(original.encode('utf-8'))
    compressed_size = len(compressed.encode('utf-8'))
    compression_ratio = original_size / compressed_size if compressed_size > 0 else 1.0
    
    # Entropy metrics
    original_entropy = calculate_text_entropy(original)
    compressed_entropy = calculate_text_entropy(compressed)
    
    # Information preservation
    entropy_ratio = compressed_entropy / original_entropy if original_entropy > 0 else 0.0
    
    # Character frequency preservation
    original_freq = Counter(original)
    compressed_freq = Counter(compressed)
    
    # Calculate frequency correlation
    all_chars = set(original_freq.keys()) | set(compressed_freq.keys())
    freq_correlation = 0.0
    
    if all_chars:
        correlations = []
        for char in all_chars:
            orig_count = original_freq.get(char, 0)
            comp_count = compressed_freq.get(char, 0)
            if orig_count > 0 and comp_count > 0:
                correlations.append(min(orig_count, comp_count) / max(orig_count, comp_count))
        
        freq_correlation = np.mean(correlations) if correlations else 0.0
    
    return {
        'compression_ratio': compression_ratio,
        'size_reduction_percent': ((original_size - compressed_size) / original_size) * 100,
        'entropy_preservation': entropy_ratio,
        'frequency_correlation': freq_correlation,
        'original_entropy': original_entropy,
        'compressed_entropy': compressed_entropy
    }


if __name__ == "__main__":
    print("🧪 Testing Semantic Text Compression...")
    
    # Sample text for testing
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
    """
    
    print(f"Original text length: {len(sample_text)} characters")
    print(f"Original entropy: {calculate_text_entropy(sample_text):.3f}")
    
    # Test different compression methods
    print("\n📊 Testing compression methods:")
    
    # Method 1: Run-length encoding
    rle_compressed, rle_metrics = run_length_encoding(sample_text)
    print(f"   RLE: {rle_metrics['compression_ratio']:.2f}x reduction")
    
    # Method 2: Dictionary compression
    dict_compressed, dict_metrics = dictionary_compression(sample_text)
    print(f"   Dictionary: {dict_metrics['compression_ratio']:.2f}x reduction")
    
    # Method 3: Semantic token compression
    semantic_compressed, semantic_metrics = semantic_token_compression(sample_text)
    print(f"   Semantic: {semantic_metrics['compression_ratio']:.2f}x reduction")
    
    # Method 4: Hybrid compression
    hybrid_compressed, hybrid_metrics = hybrid_text_compression(sample_text)
    print(f"   Hybrid: {hybrid_metrics['compression_ratio']:.2f}x reduction")
    
    # Method 5: Standard algorithms
    standard_results = standard_compression_comparison(sample_text)
    print("\n📊 Standard compression algorithms:")
    for method, metrics in standard_results.items():
        if 'error' not in metrics:
            print(f"   {method}: {metrics['compression_ratio']:.2f}x reduction")
        else:
            print(f"   {method}: FAILED - {metrics['error']}")
    
    # Quality analysis
    print("\n🔍 Quality analysis:")
    quality_metrics = calculate_compression_quality(sample_text, hybrid_compressed)
    print(f"   Size reduction: {quality_metrics['size_reduction_percent']:.1f}%")
    print(f"   Entropy preservation: {quality_metrics['entropy_preservation']:.3f}")
    print(f"   Frequency correlation: {quality_metrics['frequency_correlation']:.3f}")
    
    print("\n✅ Semantic text compression test completed!")
