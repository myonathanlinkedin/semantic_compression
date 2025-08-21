#!/usr/bin/env python3
"""
Main benchmark runner that saves results per index.
"""

import time
import os
import json
from typing import Dict
from benchmark_core import (
    build_flat_index, build_ivf_index, build_pq_index,
    test_search_performance, calculate_recall
)
from benchmark_opq import build_opq_index, test_opq_search


def save_result_per_index(method: str, result: Dict, output_dir: str):
    """Save result for a single index method."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save individual result
    result_file = os.path.join(output_dir, f"{method}_result.json")
    with open(result_file, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    
    print(f"💾 Saved {method.upper()} result to {result_file}")


def run_robust_benchmark(n_embeddings=100000, embedding_dim=1536, 
                         n_queries=100, k=100, output_dir='results'):
    """Run benchmark with per-index result saving."""
    print(f"🚀 Starting Robust Benchmark with {n_embeddings:,} embeddings...")
    print(f"📊 Configuration: {embedding_dim}D, {n_queries} queries, k={k}")
    print("=" * 60)
    
    # Import data generation
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from data.synthetic_embeddings import generate_synthetic_embeddings
    
    # Generate data
    print("🔧 Step 1: Generating embeddings...")
    embeddings = generate_synthetic_embeddings(n_embeddings, embedding_dim)
    queries = generate_synthetic_embeddings(n_queries, embedding_dim, seed=1000)
    
    results = {}
    
    # Test Flat Index
    print("\n⚡ Step 2: Testing Flat Index...")
    try:
        flat_index, flat_stats = build_flat_index(
            embeddings, embedding_dim, n_queries, k)
        
        # Test search
        search_stats = test_search_performance(
            flat_index, queries, k, n_queries)
        
        # Combine results
        flat_result = {**flat_stats, **search_stats, 'recall': 1.0}
        results['flat'] = flat_result
        
        print(f"✅ Flat Index: build={flat_stats['build_time']:.4f}s, "
              f"memory={flat_stats['memory_mb']:.2f}MB, "
              f"search={search_stats['search_time']:.4f}s")
        
        # Save result immediately
        save_result_per_index('flat', flat_result, output_dir)
        
    except Exception as e:
        print(f"❌ Flat Index failed: {e}")
    
    # Test IVF Index
    print("\n⚡ Step 3: Testing IVF Index...")
    try:
        ivf_index, ivf_stats = build_ivf_index(
            embeddings, embedding_dim, n_queries, k)
        
        # Test search
        search_stats = test_search_performance(
            ivf_index, queries, k, n_queries)
        
        # Calculate recall
        recall = calculate_recall(
            results['flat']['indices'], search_stats['indices'])
        
        # Combine results
        ivf_result = {**ivf_stats, **search_stats, 'recall': recall}
        results['ivf'] = ivf_result
        
        print(f"✅ IVF Index: build={ivf_stats['build_time']:.4f}s, "
              f"memory={ivf_stats['memory_mb']:.2f}MB, "
              f"search={search_stats['search_time']:.4f}s, "
              f"recall={recall:.4f}")
        
        # Save result immediately
        save_result_per_index('ivf', ivf_result, output_dir)
        
    except Exception as e:
        print(f"❌ IVF Index failed: {e}")
    
    # Test PQ Index
    print("\n⚡ Step 4: Testing PQ Index...")
    try:
        pq_index, pq_stats = build_pq_index(
            embeddings, embedding_dim, n_queries, k)
        
        # Test search
        search_stats = test_search_performance(
            pq_index, queries, k, n_queries)
        
        # Calculate recall
        recall = calculate_recall(
            results['flat']['indices'], search_stats['indices'])
        
        # Combine results
        pq_result = {**pq_stats, **search_stats, 'recall': recall}
        results['pq'] = pq_result
        
        print(f"✅ PQ Index: build={pq_stats['build_time']:.4f}s, "
              f"memory={pq_stats['memory_mb']:.2f}MB, "
              f"search={search_stats['search_time']:.4f}s, "
              f"recall={recall:.4f}")
        
        # Save result immediately
        save_result_per_index('pq', pq_result, output_dir)
        
    except Exception as e:
        print(f"❌ PQ Index failed: {e}")
    
    # Test OPQ Index (optional)
    print("\n⚡ Step 5: Testing OPQ Index (optional)...")
    try:
        opq_data = build_opq_index(
            embeddings, embedding_dim, n_queries, k)
        
        if opq_data:
            opq_index, opq_stats = opq_data
            
            # Test search
            search_stats = test_opq_search(
                opq_data, queries, k, n_queries)
            
            if search_stats:
                # Calculate recall
                recall = calculate_recall(
                    results['flat']['indices'], search_stats['indices'])
                
                # Combine results
                opq_result = {**opq_stats, **search_stats, 'recall': recall}
                results['opq'] = opq_result
                
                print(f"✅ OPQ Index: build={opq_stats['build_time']:.4f}s, "
                      f"memory={opq_stats['memory_mb']:.2f}MB, "
                      f"search={search_stats['search_time']:.4f}s, "
                      f"recall={recall:.4f}")
                
                # Save result immediately
                save_result_per_index('opq', opq_result, output_dir)
        
    except Exception as e:
        print(f"❌ OPQ Index failed: {e}")
    
    # Save complete results
    complete_file = os.path.join(output_dir, 'complete_results.json')
    with open(complete_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n💾 Complete results saved to {complete_file}")
    
    # Generate charts
    print("\n🎨 Step 6: Generating charts...")
    try:
        import sys
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'analysis'))
        from plot_tradeoffs import plot_tradeoffs_3d
        
        chart_path = os.path.join(output_dir, '3d_tradeoff_analysis.png')
        plot_tradeoffs_3d(results, save_path=chart_path)
        print(f"✅ 3D charts saved to {chart_path}")
        
    except Exception as e:
        print(f"❌ Chart generation failed: {e}")
        print("   Charts can be generated manually later")
    
    # Test compression algorithms
    print("\n🔧 Step 7: Testing compression algorithms...")
    try:
        import sys
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'compression'))
        from semantic_compressor import hybrid_text_compression
        from embedding_compressor import compare_compression_methods
        
        # Test text compression on sample text
        sample_text = "Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn and make predictions from data."
        compressed_text, text_metrics = hybrid_text_compression(sample_text)
        
        print(f"✅ Text compression: {text_metrics['compression_ratio']:.2f}x reduction")
        
        # Test embedding compression
        if 'flat' in results and 'embeddings' in results['flat']:
            embeddings = results['flat']['embeddings']
            compression_results = compare_compression_methods(embeddings)
            
            print(f"✅ Embedding compression tested on {embeddings.shape}")
            
            # Save compression results
            compression_file = os.path.join(output_dir, 'compression_results.json')
            with open(compression_file, 'w') as f:
                json.dump(compression_results, f, indent=2, default=str)
            
            print(f"💾 Compression results saved to {compression_file}")
        
    except Exception as e:
        print(f"❌ Compression testing failed: {e}")
        print("   Compression can be tested manually later")
    
    print("🎉 Robust benchmark completed!")
    
    return results


if __name__ == "__main__":
    # Test with smaller dataset
    results = run_robust_benchmark(
        n_embeddings=50000,
        embedding_dim=1536,
        n_queries=100,
        k=100
    )
    
    print("\n📊 Final Results Summary:")
    for method, result in results.items():
        print(f"{method.upper()}: "
              f"Memory={result['memory_mb']:.1f}MB, "
              f"Speed={result['search_time']:.4f}s, "
              f"Recall={result['recall']:.3f}")
