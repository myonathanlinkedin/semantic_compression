import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from typing import Dict
from mpl_toolkits.mplot3d import Axes3D


def plot_tradeoffs_3d(results: Dict, save_path: str = None):
    """
    Create beautiful 3D visualizations of trade-offs between speed, memory, and recall.
    """
    # Set modern style
    plt.style.use('default')
    sns.set_style("whitegrid")
    
    # Create figure with better layout to avoid overlaps
    fig = plt.figure(figsize=(18, 12))
    
    # Custom color palette
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
    
    methods = list(results.keys())
    method_colors = {method: colors[i % len(colors)] 
                    for i, method in enumerate(methods)}
    
    # Extract data
    memory_values = [results[method]['memory_mb'] for method in methods]
    search_times = [results[method]['search_time'] for method in methods]
    recall_values = [results[method]['recall'] for method in methods]
    
    # Plot 1: 3D Scatter Plot - Main Trade-off Visualization
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    
    # Create 3D scatter plot
    for i, method in enumerate(methods):
        ax1.scatter(memory_values[i], search_times[i], recall_values[i], 
                   c=method_colors[method], s=200, alpha=0.8, 
                   edgecolors='white', linewidth=2)
        
        # Add method labels (smaller to reduce overlap)
        ax1.text(memory_values[i], search_times[i], recall_values[i], 
                method.upper(), fontsize=9, fontweight='bold', 
                bbox=dict(boxstyle="round,pad=0.2", 
                         facecolor=method_colors[method], alpha=0.7))
    
    # Customize 3D plot
    ax1.set_xlabel('Memory (MB)', fontsize=10, fontweight='bold')
    ax1.set_ylabel('Search Time (s)', fontsize=10, fontweight='bold')
    ax1.set_zlabel('Recall', fontsize=10, fontweight='bold')
    ax1.set_title('3D Trade-off Analysis', fontsize=12, fontweight='bold')
    
    # Add grid and styling
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.pane.fill = False
    ax1.yaxis.pane.fill = False
    ax1.zaxis.pane.fill = False
    ax1.xaxis.pane.set_edgecolor('w')
    ax1.yaxis.pane.set_edgecolor('w')
    ax1.zaxis.pane.set_edgecolor('w')
    
    # Plot 2: 3D Surface Plot - Performance Landscape
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    
    # Create surface plot
    ax2.plot_trisurf(memory_values, search_times, recall_values, 
                     cmap='viridis', alpha=0.6, linewidth=0.5)
    
    # Add scatter points on surface
    for i, method in enumerate(methods):
        ax2.scatter(memory_values[i], search_times[i], recall_values[i], 
                   c=method_colors[method], s=150, alpha=0.9, 
                   edgecolors='white', linewidth=2)
    
    ax2.set_xlabel('Memory (MB)', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Search Time (s)', fontsize=10, fontweight='bold')
    ax2.set_zlabel('Recall', fontsize=10, fontweight='bold')
    ax2.set_title('Performance Landscape', fontsize=12, fontweight='bold')
    
    # Plot 3: 3D Bar Chart
    ax3 = fig.add_subplot(2, 3, 3, projection='3d')
    
    # Create 3D bars
    xpos = np.arange(len(methods))
    ypos = np.zeros(len(methods))
    zpos = np.zeros(len(methods))
    
    dx = np.ones(len(methods)) * 0.8
    dy = np.ones(len(methods)) * 0.8
    dz = np.array(recall_values) * 2  # Scale for visibility
    
    for i, method in enumerate(methods):
        ax3.bar3d(xpos[i], ypos[i], zpos[i], dx[i], dy[i], dz[i], 
                  color=method_colors[method], alpha=0.8, 
                  edgecolor='white', linewidth=1)
    
    ax3.set_xlabel('Index Type', fontsize=10, fontweight='bold')
    ax3.set_ylabel('', fontsize=10)
    ax3.set_zlabel('Recall', fontsize=10, fontweight='bold')
    ax3.set_title('Recall Comparison (3D)', fontsize=12, fontweight='bold')
    ax3.set_xticks(xpos + 0.4)
    ax3.set_xticklabels([m.upper() for m in methods], rotation=45)
    
    # Plot 4: Radar Chart (2D but modern)
    ax4 = fig.add_subplot(2, 3, 4)
    
    # Normalize values for radar chart
    norm_memory = np.array(memory_values) / max(memory_values)
    norm_search = np.array(search_times) / max(search_times)
    norm_recall = np.array(recall_values) / max(recall_values)
    
    # Create radar chart
    angles = np.linspace(0, 2 * np.pi, 3, endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    for i, method in enumerate(methods):
        values = [norm_memory[i], norm_search[i], norm_recall[i], norm_memory[i]]  # Close the loop
        ax4.plot(angles, values, 'o-', linewidth=2, 
                label=method.upper(), color=method_colors[method], 
                alpha=0.8, markersize=8)
        ax4.fill(angles, values, alpha=0.1, color=method_colors[method])
    
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(['Memory\nEfficiency', 'Speed\nEfficiency', 
                         'Accuracy\nEfficiency'])
    ax4.set_ylim(0, 1)
    ax4.set_title('Performance Radar Chart', fontsize=12, fontweight='bold')
    ax4.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0), fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Empty space for better layout
    ax5_empty = fig.add_subplot(2, 3, 5)
    ax5_empty.axis('off')  # Hide this subplot
    
    # Plot 6: Modern Heatmap
    ax5 = fig.add_subplot(2, 3, 6)
    
    # Create performance matrix
    performance_matrix = np.array([
        [norm_memory[i], norm_search[i], norm_recall[i]] 
        for i in range(len(methods))
    ])
    
    # Create heatmap
    im = ax5.imshow(performance_matrix, cmap='RdYlGn', aspect='auto', alpha=0.8)
    
    # Add text annotations
    for i in range(len(methods)):
        for j in range(3):
            ax5.text(j, i, f'{performance_matrix[i, j]:.2f}',
                    ha="center", va="center", color="black", fontweight='bold')
    
    ax5.set_xticks(range(3))
    ax5.set_xticklabels(['Memory', 'Speed', 'Accuracy'])
    ax5.set_yticks(range(len(methods)))
    ax5.set_yticklabels([m.upper() for m in methods])
    ax5.set_title('Performance Matrix Heatmap', fontsize=12, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax5, shrink=0.8)
    cbar.set_label('Normalized Performance', fontsize=10, fontweight='bold')
    
    # Add legend
    import matplotlib.patches as mpatches
    legend_elements = [mpatches.Patch(color=method_colors[method], 
                                    label=method.upper()) 
                      for method in methods]
    fig.legend(handles=legend_elements, loc='upper center', 
               bbox_to_anchor=(0.5, 0.02), ncol=len(methods), fontsize=12)
    
    # Adjust layout to prevent overlaps
    plt.tight_layout(pad=2.0)
    plt.subplots_adjust(bottom=0.08, top=0.95, left=0.05, right=0.95, 
                        hspace=0.3, wspace=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"3D Plot saved to {save_path}")
    
    plt.show()


def plot_tradeoffs(results: Dict, save_path: str = None):
    """
    Legacy function - now calls the new 3D visualization.
    """
    plot_tradeoffs_3d(results, save_path)


if __name__ == "__main__":
    # Test the 3D plotting functions
    print("Testing 3D plotting functions...")
    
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
    
    # Generate 3D plots
    plot_tradeoffs_3d(test_results)
    print("3D visualization test completed successfully!")
