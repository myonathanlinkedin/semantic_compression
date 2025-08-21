import pandas as pd
from typing import Dict


def create_summary_table(results: Dict) -> pd.DataFrame:
    """
    Create a summary table of all results.
    """
    summary_data = []
    
    for method, result in results.items():
        summary_data.append({
            'Index Type': method.upper(),
            'Build Time (s)': f"{result['build_time']:.4f}",
            'Memory (MB)': f"{result['memory_mb']:.2f}",
            'Search Time (s)': f"{result['search_time']:.4f}",
            'Avg Search Time (s)': f"{result['avg_search_time']:.6f}",
            'Recall': f"{result['recall']:.4f}"
        })
    
    df = pd.DataFrame(summary_data)
    return df


def generate_report(results: Dict, save_path: str = None):
    """
    Generate a comprehensive report of the benchmark results.
    """
    print("=" * 60)
    print("SEMANTIC COMPRESSION BENCHMARK REPORT")
    print("=" * 60)
    
    # Summary table
    df = create_summary_table(results)
    print("\nBenchmark Results Summary:")
    print(df.to_string(index=False))
    
    # Key findings
    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)
    
    # Fastest search
    fastest_method = min(results.keys(), 
                        key=lambda x: results[x]['search_time'])
    print(f"Fastest Search: {fastest_method.upper()} "
          f"({results[fastest_method]['search_time']:.4f}s)")
    
    # Lowest memory
    lowest_memory = min(results.keys(), 
                       key=lambda x: results[x]['memory_mb'])
    print(f"Lowest Memory: {lowest_memory.upper()} "
          f"({results[lowest_memory]['memory_mb']:.2f}MB)")
    
    # Best recall
    best_recall = max(results.keys(), 
                     key=lambda x: results[x]['recall'])
    print(f"Best Recall: {best_recall.upper()} "
          f"({results[best_recall]['recall']:.4f})")
    
    # Trade-off analysis
    print("\n" + "=" * 60)
    print("TRADE-OFF ANALYSIS")
    print("=" * 60)
    
    flat_results = results['flat']
    
    for method in ['ivf', 'pq', 'opq']:
        if method in results:
            method_results = results[method]
            
            speedup = flat_results['search_time'] / method_results['search_time']
            memory_reduction = flat_results['memory_mb'] / method_results['memory_mb']
            recall_ratio = method_results['recall'] / flat_results['recall']
            
            print(f"\n{method.upper()} vs Flat Index:")
            print(f"  Speedup: {speedup:.2f}x")
            print(f"  Memory Reduction: {memory_reduction:.2f}x")
            print(f"  Recall Ratio: {recall_ratio:.4f}")
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write("SEMANTIC COMPRESSION BENCHMARK REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(df.to_string(index=False))
            f.write("\n\n" + "=" * 60 + "\n")
            f.write("KEY FINDINGS\n")
            f.write("=" * 60 + "\n")
            f.write(f"Fastest Search: {fastest_method.upper()}\n")
            f.write(f"Lowest Memory: {lowest_memory.upper()}\n")
            f.write(f"Best Recall: {best_recall.upper()}\n")
        
        print(f"\nReport saved to {save_path}")


if __name__ == "__main__":
    # Test the report functions
    print("Testing report generation...")
    
    # Mock results for testing
    test_results = {
        'flat': {'build_time': 0.1, 'memory_mb': 100, 'search_time': 0.05, 
                 'avg_search_time': 0.001, 'recall': 1.0},
        'ivf': {'build_time': 0.5, 'memory_mb': 80, 'search_time': 0.02, 
                'avg_search_time': 0.0004, 'recall': 0.95},
        'pq': {'build_time': 0.3, 'memory_mb': 30, 'search_time': 0.01, 
               'avg_search_time': 0.0002, 'recall': 0.88},
        'opq': {'build_time': 0.4, 'memory_mb': 35, 'search_time': 0.008, 
                'avg_search_time': 0.00016, 'recall': 0.92}
    }
    
    # Generate report
    generate_report(test_results)
    print("Report generation test completed successfully!")
