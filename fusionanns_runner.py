#!/usr/bin/env python3
"""
FusionANNS Setup and Runner
Runner script for the FusionANNS implementation
"""

import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import json
import argparse
from pathlib import Path

# Import the FusionANNS implementation
try:
    from fusionanns import FusionANNS, FusionConfig, QueryResult
except ImportError:
    print("Error: Please save the FusionANNS implementation as 'fusionanns.py' in the same directory")
    sys.exit(1)

class FusionANNSRunner:
    """Runner class for FusionANNS with various testing scenarios"""
    
    def __init__(self, config_file: str = None):
        self.config = self._load_config(config_file) if config_file else self._default_config()
        self.fusion_anns = None
        self.dataset = None
        self.query_vectors = None
        
    def _default_config(self) -> FusionConfig:
        """Default configuration for testing"""
        return FusionConfig(
            dimension=128,
            num_vectors=50000,  # Start with manageable size
            num_posting_lists=5000,
            replication_factor=4,
            pq_subspaces=8,
            pq_clusters_per_subspace=256,
            batch_size=1000,
            mini_batch_size=20,
            heuristic_threshold=0.1,
            stability_counter_threshold=1,
            ssd_page_size=4096,
            gpu_memory_blocks=16
        )
    
    def _load_config(self, config_file: str) -> FusionConfig:
        """Load configuration from JSON file"""
        try:
            with open(config_file, 'r') as f:
                config_dict = json.load(f)
            return FusionConfig(**config_dict)
        except Exception as e:
            print(f"Error loading config: {e}. Using default config.")
            return self._default_config()
    
    def generate_dataset(self, distribution: str = "uniform") -> Dict[int, np.ndarray]:
        """Generate synthetic dataset"""
        print(f"Generating {self.config.num_vectors} vectors with {distribution} distribution...")
        
        np.random.seed(42)  # For reproducibility
        vectors = {}
        
        if distribution == "uniform":
            for i in range(self.config.num_vectors):
                vectors[i] = np.random.uniform(-1, 1, self.config.dimension).astype(np.float32)
        elif distribution == "normal":
            for i in range(self.config.num_vectors):
                vectors[i] = np.random.randn(self.config.dimension).astype(np.float32)
        elif distribution == "clustered":
            # Create clustered data with multiple centers
            num_clusters = 10
            cluster_centers = np.random.randn(num_clusters, self.config.dimension)
            
            for i in range(self.config.num_vectors):
                cluster_id = i % num_clusters
                noise = np.random.randn(self.config.dimension) * 0.3
                vectors[i] = (cluster_centers[cluster_id] + noise).astype(np.float32)
        else:
            raise ValueError(f"Unknown distribution: {distribution}")
        
        self.dataset = vectors
        print(f"Generated dataset with {len(vectors)} vectors")
        return vectors
    
    def generate_query_vectors(self, num_queries: int = 1000) -> List[np.ndarray]:
        """Generate query vectors for testing"""
        print(f"Generating {num_queries} query vectors...")
        
        np.random.seed(123)  # Different seed for queries
        queries = []
        
        for _ in range(num_queries):
            query = np.random.randn(self.config.dimension).astype(np.float32)
            queries.append(query)
        
        self.query_vectors = queries
        return queries
    
    def build_index(self) -> None:
        """Build the FusionANNS index"""
        if self.dataset is None:
            print("Error: No dataset available. Generate dataset first.")
            return
        
        print("Building FusionANNS index...")
        start_time = time.time()
        
        self.fusion_anns = FusionANNS(self.config)
        self.fusion_anns.build_index(self.dataset)
        
        build_time = time.time() - start_time
        print(f"Index built in {build_time:.2f} seconds")
    
    def run_single_query(self, query_vector: np.ndarray = None, k: int = 10) -> QueryResult:
        """Run a single query"""
        if self.fusion_anns is None:
            raise RuntimeError("Index not built. Call build_index() first.")
        
        if query_vector is None:
            query_vector = np.random.randn(self.config.dimension).astype(np.float32)
        
        result = self.fusion_anns.search(query_vector, k=k)
        return result
    
    def run_benchmark(self, num_queries: int = 100, k_values: List[int] = None) -> Dict:
        """Run comprehensive benchmark"""
        if k_values is None:
            k_values = [1, 10, 50, 100]
        
        if self.query_vectors is None:
            self.generate_query_vectors(num_queries)
        
        print(f"Running benchmark with {num_queries} queries...")
        
        results = {
            'k_values': k_values,
            'latencies': {},
            'throughput': {},
            'io_operations': {},
            'accuracy': {}
        }
        
        for k in k_values:
            print(f"Testing k={k}...")
            
            latencies = []
            io_ops = []
            
            start_time = time.time()
            
            for i in range(min(num_queries, len(self.query_vectors))):
                query = self.query_vectors[i]
                result = self.fusion_anns.search(query, k=k)
                
                latencies.append(result.latency_ms)
                io_ops.append(result.io_operations)
                
                if (i + 1) % 10 == 0:
                    print(f"  Completed {i + 1}/{num_queries} queries")
            
            total_time = time.time() - start_time
            throughput = len(latencies) / total_time  # QPS
            
            results['latencies'][k] = latencies
            results['throughput'][k] = throughput
            results['io_operations'][k] = io_ops
            
            print(f"  Average latency: {np.mean(latencies):.2f} ms")
            print(f"  Throughput: {throughput:.2f} QPS")
            print(f"  Average I/O ops: {np.mean(io_ops):.2f}")
        
        return results
    
    def run_scalability_test(self, vector_counts: List[int] = None) -> Dict:
        """Test scalability with different dataset sizes"""
        if vector_counts is None:
            vector_counts = [1000, 5000, 10000, 25000, 50000]
        
        print("Running scalability test...")
        
        original_num_vectors = self.config.num_vectors
        results = {
            'vector_counts': vector_counts,
            'build_times': [],
            'query_latencies': [],
            'memory_usage': []
        }
        
        for count in vector_counts:
            if count > 100000:
                print(f"Skipping {count} vectors (too large for demo)")
                continue
            
            print(f"Testing with {count} vectors...")
            
            # Update config
            self.config.num_vectors = count
            self.config.num_posting_lists = max(100, count // 10)
            
            # Generate dataset
            self.generate_dataset()
            
            # Build index and measure time
            start_time = time.time()
            self.build_index()
            build_time = time.time() - start_time
            
            # Test query performance
            query = np.random.randn(self.config.dimension).astype(np.float32)
            result = self.run_single_query(query)
            
            results['build_times'].append(build_time)
            results['query_latencies'].append(result.latency_ms)
            
            print(f"  Build time: {build_time:.2f}s, Query latency: {result.latency_ms:.2f}ms")
        
        # Restore original config
        self.config.num_vectors = original_num_vectors
        return results
    
    def run_accuracy_test(self, num_queries: int = 50) -> Dict:
        """Test accuracy by comparing with brute force"""
        print("Running accuracy test (comparing with brute force)...")
        
        if self.query_vectors is None:
            self.generate_query_vectors(num_queries)
        
        k_values = [1, 10, 50]
        results = {'k_values': k_values, 'recall_scores': {}}
        
        for k in k_values:
            print(f"Testing accuracy for k={k}...")
            
            recalls = []
            
            for i in range(min(num_queries, len(self.query_vectors))):
                query = self.query_vectors[i]
                
                # FusionANNS result
                fusion_result = self.fusion_anns.search(query, k=k)
                fusion_ids = set(fusion_result.vector_ids)
                
                # Brute force ground truth (on subset for efficiency)
                subset_size = min(10000, len(self.dataset))
                subset_ids = list(self.dataset.keys())[:subset_size]
                
                distances = []
                for vid in subset_ids:
                    vector = self.dataset[vid]
                    dist = np.linalg.norm(query - vector)
                    distances.append((dist, vid))
                
                distances.sort()
                ground_truth = set([vid for _, vid in distances[:k]])
                
                # Calculate recall
                intersection = len(fusion_ids.intersection(ground_truth))
                recall = intersection / k if k > 0 else 0
                recalls.append(recall)
                
                if (i + 1) % 10 == 0:
                    print(f"  Completed {i + 1}/{num_queries} accuracy tests")
            
            avg_recall = np.mean(recalls)
            results['recall_scores'][k] = recalls
            print(f"  Average recall@{k}: {avg_recall:.3f}")
        
        return results
    
    def save_results(self, results: Dict, filename: str) -> None:
        """Save results to JSON file"""
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        results_serializable = convert_numpy(results)
        
        with open(filename, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        
        print(f"Results saved to {filename}")
    
    def plot_results(self, results: Dict, save_plots: bool = True) -> None:
        """Plot benchmark results"""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("Matplotlib not available. Install with: pip install matplotlib")
            return
        
        if 'k_values' in results and 'latencies' in results:
            # Plot latency vs k
            plt.figure(figsize=(12, 8))
            
            plt.subplot(2, 2, 1)
            k_vals = results['k_values']
            avg_latencies = [np.mean(results['latencies'][k]) for k in k_vals]
            plt.plot(k_vals, avg_latencies, 'b-o', linewidth=2, markersize=8)
            plt.xlabel('k (number of results)')
            plt.ylabel('Average Latency (ms)')
            plt.title('Latency vs k')
            plt.grid(True, alpha=0.3)
            
            # Plot throughput vs k
            plt.subplot(2, 2, 2)
            throughputs = [results['throughput'][k] for k in k_vals]
            plt.plot(k_vals, throughputs, 'g-s', linewidth=2, markersize=8)
            plt.xlabel('k (number of results)')
            plt.ylabel('Throughput (QPS)')
            plt.title('Throughput vs k')
            plt.grid(True, alpha=0.3)
            
            # Plot I/O operations vs k
            plt.subplot(2, 2, 3)
            avg_io_ops = [np.mean(results['io_operations'][k]) for k in k_vals]
            plt.plot(k_vals, avg_io_ops, 'r-^', linewidth=2, markersize=8)
            plt.xlabel('k (number of results)')
            plt.ylabel('Average I/O Operations')
            plt.title('I/O Operations vs k')
            plt.grid(True, alpha=0.3)
            
            # Plot latency distribution for k=10
            plt.subplot(2, 2, 4)
            if 10 in results['latencies']:
                plt.hist(results['latencies'][10], bins=20, alpha=0.7, color='purple')
                plt.xlabel('Latency (ms)')
                plt.ylabel('Frequency')
                plt.title('Latency Distribution (k=10)')
                plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_plots:
                plt.savefig('fusionanns_benchmark_results.png', dpi=300, bbox_inches='tight')
                print("Plot saved as 'fusionanns_benchmark_results.png'")
            
            plt.show()

def create_sample_config():
    """Create a sample configuration file"""
    config = {
        "dimension": 128,
        "num_vectors": 10000,
        "num_posting_lists": 1000,
        "replication_factor": 4,
        "pq_subspaces": 8,
        "pq_clusters_per_subspace": 256,
        "batch_size": 1000,
        "mini_batch_size": 20,
        "heuristic_threshold": 0.1,
        "stability_counter_threshold": 1,
        "ssd_page_size": 4096,
        "gpu_memory_blocks": 16
    }
    
    with open('fusionanns_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("Sample configuration saved as 'fusionanns_config.json'")

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description='FusionANNS Runner')
    parser.add_argument('--config', type=str, help='Configuration file path')
    parser.add_argument('--mode', type=str, default='demo', 
                       choices=['demo', 'benchmark', 'scalability', 'accuracy', 'create-config'],
                       help='Running mode')
    parser.add_argument('--num-queries', type=int, default=100, 
                       help='Number of queries for benchmark')
    parser.add_argument('--distribution', type=str, default='uniform',
                       choices=['uniform', 'normal', 'clustered'],
                       help='Dataset distribution')
    parser.add_argument('--save-results', action='store_true',
                       help='Save results to JSON file')
    parser.add_argument('--plot', action='store_true',
                       help='Generate plots')
    
    args = parser.parse_args()
    
    if args.mode == 'create-config':
        create_sample_config()
        return
    
    # Initialize runner
    runner = FusionANNSRunner(args.config)
    
    print("FusionANNS Runner")
    print("=" * 50)
    print(f"Configuration:")
    print(f"  Dimension: {runner.config.dimension}")
    print(f"  Vectors: {runner.config.num_vectors}")
    print(f"  Posting Lists: {runner.config.num_posting_lists}")
    print(f"  PQ Subspaces: {runner.config.pq_subspaces}")
    print()
    
    if args.mode == 'demo':
        # Quick demo
        print("Running quick demo...")
        runner.generate_dataset(args.distribution)
        runner.build_index()
        
        # Single query test
        result = runner.run_single_query(k=10)
        print(f"Sample query result:")
        print(f"  Found {len(result.vector_ids)} results")
        print(f"  Latency: {result.latency_ms:.2f} ms")
        print(f"  I/O operations: {result.io_operations}")
        print(f"  Sample distances: {result.distances[:3]}")
        
    elif args.mode == 'benchmark':
        print("Running comprehensive benchmark...")
        runner.generate_dataset(args.distribution)
        runner.build_index()
        
        results = runner.run_benchmark(args.num_queries)
        
        if args.save_results:
            runner.save_results(results, 'benchmark_results.json')
        
        if args.plot:
            runner.plot_results(results)
    
    elif args.mode == 'scalability':
        print("Running scalability test...")
        results = runner.run_scalability_test()
        
        if args.save_results:
            runner.save_results(results, 'scalability_results.json')
    
    elif args.mode == 'accuracy':
        print("Running accuracy test...")
        runner.generate_dataset(args.distribution)
        runner.build_index()
        
        results = runner.run_accuracy_test(args.num_queries)
        
        if args.save_results:
            runner.save_results(results, 'accuracy_results.json')
    
    print("\nFusionANNS testing completed!")

if __name__ == "__main__":
    main()
