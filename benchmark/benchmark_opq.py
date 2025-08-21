#!/usr/bin/env python3
"""
OPQ Index benchmark functions.
"""

import time
import psutil
import numpy as np
import faiss
from typing import Dict, Tuple, Optional


def build_opq_index(embeddings: np.ndarray, embedding_dim: int, 
                    n_queries: int, k: int) -> Optional[Tuple[faiss.Index, Dict]]:
    """Build OPQ Index with error handling."""
    try:
        print("📊 Testing OPQ Index...")
        start_time = time.time()
        
        # Import simple OPQ implementation
        import sys
        import os
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'index'))
        from simple_opq import build_simple_opq_index, search_opq_index
        
        # Build OPQ index
        print("   🎯 Building OPQ index (this will take a while)...")
        m = min(64, embedding_dim // 8)
        bits = 8
        
        opq_index, opq_matrix, opq_stats = build_simple_opq_index(
            embeddings, m, bits)
        
        build_time = time.time() - start_time
        memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
        
        return opq_index, {
            'build_time': build_time,
            'memory_mb': memory_mb,
            'index_type': 'opq',
            'vectors': embeddings.shape[0],
            'dimension': embedding_dim,
            'm': m,
            'bits': bits,
            'opq_matrix': opq_matrix
        }
        
    except Exception as e:
        print(f"❌ OPQ Index failed: {e}")
        print("   Skipping OPQ and continuing with other indices...")
        return None


def test_opq_search(opq_data: Tuple[faiss.Index, Dict], 
                    queries: np.ndarray, k: int, n_queries: int) -> Optional[Dict]:
    """Test OPQ search performance."""
    try:
        opq_index, opq_stats = opq_data
        opq_matrix = opq_stats['opq_matrix']
        
        print("   🔍 Testing OPQ search...")
        search_start = time.time()
        
        # Import search function
        import sys
        import os
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'index'))
        from simple_opq import search_opq_index
        
        distances, indices, search_time = search_opq_index(
            opq_index, opq_matrix, queries, k)
        
        return {
            'search_time': search_time,
            'avg_search_time': search_time / n_queries,
            'distances': distances,
            'indices': indices
        }
        
    except Exception as e:
        print(f"❌ OPQ search failed: {e}")
        return None
