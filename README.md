# Semantic Chunk Compression Project

A comprehensive benchmark system for evaluating different FAISS index types and compression algorithms for embeddings in RAG (Retrieval-Augmented Generation) systems.

## 🏗️ **Project Architecture**

```
semantic_compression/
├── data/
│   ├── semantic_chunking.py        # Semantic chunking utilities
│   └── synthetic_embeddings.py     # Generate synthetic embeddings & queries
├── index/
│   ├── baseline_index.py           # Baseline FAISS indices
│   ├── pq_index.py                 # Product Quantization indices
│   ├── simple_opq.py               # Working OPQ implementation
│   ├── gpu_index.py                # GPU-accelerated indices (experimental)
│   └── high_performance_index.py   # CPU-optimized large-scale indices
├── compression/
│   ├── embedding_compressor.py     # Embedding compression algorithms
│   └── semantic_compressor.py      # Semantic compression utilities
├── benchmark/
│   ├── benchmark_core.py           # Core benchmark functions (Flat, IVF, PQ)
│   ├── benchmark_opq.py            # OPQ index functions (optional)
│   └── benchmark_runner.py         # Main runner with per-index result saving
├── analysis/
│   ├── plot_tradeoffs.py           # 3D visualization functions
│   └── report_generator.py         # Report generation utilities
├── metrics/
│   └── compression_metrics.py      # Metrics for evaluating compression quality
├── utils/
│   └── progress.py                 # Progress bar utilities
├── results/                        # Benchmark results (auto-generated)
├── requirements.txt                # Python dependencies
├── LICENSE                         # Apache 2.0 License
└── NOTICE                          # Attribution notice
```

## 🚀 **Quick Start**

### **1. Install Dependencies**
```bash
pip install -r requirements.txt
```

### **2. Run Benchmark**
```bash
# Run complete benchmark (Flat, IVF, PQ, OPQ)
python benchmark/benchmark_runner.py

# Run individual components
python benchmark/benchmark_core.py      # Core indices only
python index/simple_opq.py             # Test OPQ separately
```

### **3. View Results**
Results are automatically saved to `results/` directory:
- `flat_result.json` - Flat index results
- `ivf_result.json` - IVF index results  
- `pq_result.json` - PQ index results
- `opq_result.json` - OPQ index results (if successful)
- `complete_results.json` - All results combined

## 📊 **Benchmark Features**

### **✅ Per-Index Result Saving**
- **Results saved immediately** after each index completes
- **No data loss** if one index fails
- **Incremental progress** visible in real-time

### **✅ Error Handling**
- **Graceful degradation** if OPQ fails
- **Continue processing** other indices
- **Detailed error logging** for debugging

### **✅ Progress Tracking**
- **Progress bars** for long operations
- **Batch processing** with status updates
- **Memory monitoring** throughout execution

## 🎨 **Chart Generation**

### **Current Status:**
- ✅ **Results saved** per index (JSON format)
- ✅ **Charts generated automatically** in `benchmark_runner.py`
- ✅ **Compression algorithms tested** automatically

### **Chart Types Generated:**
- **3D Scatter Plots** - Memory vs Speed vs Recall
- **Performance Comparison** - Bar charts, heatmaps
- **Trade-off Analysis** - Radar charts, surface plots

### **Compression Testing:**
- **Text compression** tested on sample text
- **Embedding compression** tested on benchmark data
- **Results saved** to `compression_results.json`

## 🔧 **COMPRESSION ALGORITHMS IMPLEMENTED:**

### **Text Compression:**
- **Run-Length Encoding (RLE)**: Basic pattern compression
- **Dictionary Compression**: Repeated pattern detection
- **Semantic Token Compression**: Common word replacement
- **Hybrid Text Compression**: Multi-stage optimization

### **Embedding Compression:**
- **PCA Compression**: Dimensionality reduction
- **Product Quantization (PQ)**: Vector quantization
- **Optimized PQ (OPQ)**: Enhanced PQ with transformations
- **Scalar Quantization**: Bit-level compression
- **Hybrid PCA+PQ**: Combined approach

### **Compression Metrics:**
- **Compression Ratio**: Size reduction measurement
- **Reconstruction Quality**: MSE, cosine similarity
- **Semantic Preservation**: Recall@k, rank correlation
- **Memory Efficiency**: Bits per dimension analysis

## ⚙️ **Configuration**

### **Default Settings (High-End Hardware)**
```python
config = {
    'n_embeddings': 100000,      # 100K embeddings
    'embedding_dim': 1536,       # OpenAI-like dimensions
    'n_queries': 100,            # Query volume
    'k': 100,                    # K-nearest neighbors
    'output_dir': 'results'      # Output directory
}
```

### **Hardware Requirements**
- **RAM:** 64GB+ recommended
- **CPU:** Multi-core for batch processing
- **GPU:** RTX4090+ (optional, for GPU indices)

## 🔧 **Troubleshooting**

### **Common Issues:**
1. **OPQ takes too long** → Skip OPQ, continue with other indices
2. **Memory issues** → Reduce `n_embeddings` or use batch processing
3. **Import errors** → Check Python path and dependencies

### **Performance Tips:**
- **Start small** (10K embeddings) for testing
- **Monitor memory** during execution
- **Use batch processing** for large datasets

## 📈 **Performance Metrics**

### **Measured Metrics:**
- **Build Time** - Index construction time
- **Memory Usage** - RAM consumption
- **Search Time** - Query response time
- **Recall** - Accuracy vs ground truth

### **Index Types:**
- **Flat Index** - Exact search, baseline performance
- **IVF Index** - Approximate search, faster than flat
- **PQ Index** - Compressed search, memory efficient
- **OPQ Index** - Optimized PQ, best compression

## 🤝 **Contributing**

1. **Fork** the repository
2. **Create** feature branch
3. **Test** with different configurations
4. **Submit** pull request

## 📄 **License**

Apache License 2.0 - see [LICENSE](LICENSE) file for details.

Copyright 2023 Semantic Compression Project Contributors

All contributions to this project must be properly attributed to the original authors.
Any use of this software must include attribution to the original authors as specified
in the Apache License, Version 2.0.

---

**Note:** This project focuses on **real benchmark results** with **incremental saving** and **robust error handling**. All results are generated from actual FAISS index operations, not fabricated data.