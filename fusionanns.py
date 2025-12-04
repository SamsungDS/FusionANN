#!/usr/bin/env python3
"""
FusionANNS: High-throughput, Low-latency Billion-scale Vector Search
Implementation based on the USENIX FAST'25 paper by Tian et al.

This implementation demonstrates the key components:
1. Multi-tiered indexing (CPU memory, GPU HBM, SSD storage)
2. CPU/GPU collaborative filtering
3. Heuristic re-ranking with mini-batches
4. Redundant-aware I/O deduplication
"""

import numpy as np
import threading
import queue
import time
import hashlib
import pickle
import mmap
import os
from typing import List, Tuple, Dict, Optional, Set
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import heapq
from collections import defaultdict

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    import numpy as cp
    GPU_AVAILABLE = False
    print("Warning: CuPy not available, using NumPy for GPU operations")

@dataclass
class FusionConfig:
    """Configuration for FusionANNS system"""
    dimension: int = 128
    num_vectors: int = 1000000
    num_posting_lists: int = 100000  # ~10% of total vectors as per paper
    replication_factor: int = 8  # boundary vector replication
    pq_subspaces: int = 8
    pq_clusters_per_subspace: int = 256
    batch_size: int = 1000
    mini_batch_size: int = 10
    heuristic_threshold: float = 0.1  # epsilon in paper
    stability_counter_threshold: int = 1  # beta in paper
    ssd_page_size: int = 4096
    gpu_memory_blocks: int = 32

@dataclass
class QueryResult:
    """Result structure for ANNS queries"""
    vector_ids: List[int]
    distances: List[float]
    latency_ms: float
    io_operations: int

class ProductQuantizer:
    """Product Quantization for vector compression"""
    
    def __init__(self, dimension: int, num_subspaces: int, clusters_per_subspace: int):
        self.dimension = dimension
        self.num_subspaces = num_subspaces
        self.clusters_per_subspace = clusters_per_subspace
        self.subspace_dim = dimension // num_subspaces
        self.codebooks = []
        
    def train(self, vectors: np.ndarray) -> None:
        """Train PQ codebooks using k-means clustering"""
        print(f"Training PQ with {self.num_subspaces} subspaces...")
        
        for i in range(self.num_subspaces):
            start_dim = i * self.subspace_dim
            end_dim = (i + 1) * self.subspace_dim
            subspace_vectors = vectors[:, start_dim:end_dim]
            
            # Simple k-means implementation
            centroids = self._kmeans(subspace_vectors, self.clusters_per_subspace)
            self.codebooks.append(centroids)
    
    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Encode vectors using trained codebooks"""
        codes = np.zeros((len(vectors), self.num_subspaces), dtype=np.uint8)
        
        for i, vector in enumerate(vectors):
            for j in range(self.num_subspaces):
                start_dim = j * self.subspace_dim
                end_dim = (j + 1) * self.subspace_dim
                subvector = vector[start_dim:end_dim]
                
                # Find nearest centroid
                distances = np.linalg.norm(self.codebooks[j] - subvector, axis=1)
                codes[i, j] = np.argmin(distances)
                
        return codes
    
    def compute_distance_table(self, query_vector: np.ndarray) -> np.ndarray:
        """Compute distance lookup table for query vector"""
        distance_table = np.zeros((self.num_subspaces, self.clusters_per_subspace))
        
        for i in range(self.num_subspaces):
            start_dim = i * self.subspace_dim
            end_dim = (i + 1) * self.subspace_dim
            query_subvector = query_vector[start_dim:end_dim]
            
            for j in range(self.clusters_per_subspace):
                distance_table[i, j] = np.linalg.norm(
                    query_subvector - self.codebooks[i][j]
                )
        
        return distance_table
    
    def _kmeans(self, data: np.ndarray, k: int, max_iters: int = 100) -> np.ndarray:
        """Simple k-means clustering implementation"""
        centroids = data[np.random.choice(len(data), k, replace=False)]
        
        for _ in range(max_iters):
            distances = np.linalg.norm(data[:, np.newaxis] - centroids, axis=2)
            assignments = np.argmin(distances, axis=1)
            
            new_centroids = np.array([
                data[assignments == i].mean(axis=0) if np.any(assignments == i) 
                else centroids[i] for i in range(k)
            ])
            
            if np.allclose(centroids, new_centroids):
                break
            centroids = new_centroids
            
        return centroids

class GPUMemoryManager:
    """GPU memory management for concurrent queries"""
    
    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self.available_blocks = queue.Queue()
        self.lock = threading.Lock()
        
        # Initialize available blocks
        for i in range(num_blocks):
            self.available_blocks.put(i)
    
    def allocate_block(self) -> Optional[int]:
        """Allocate a GPU memory block"""
        try:
            return self.available_blocks.get_nowait()
        except queue.Empty:
            return None
    
    def release_block(self, block_id: int) -> None:
        """Release a GPU memory block"""
        self.available_blocks.put(block_id)

class SSDStorage:
    """SSD storage with optimized layout and I/O deduplication"""
    
    def __init__(self, filename: str, vector_dim: int, page_size: int = 4096):
        self.filename = filename
        self.vector_dim = vector_dim
        self.page_size = page_size
        self.vector_size = vector_dim * 4  # float32
        self.vectors_per_page = page_size // self.vector_size
        self.mapping_table = {}  # vector_id -> (page_id, offset)
        self.buffer_cache = {}  # page_id -> page_data
        self.max_cache_size = 1000
        
    def store_vectors(self, vectors: Dict[int, np.ndarray]) -> None:
        """Store vectors with optimized layout"""
        print("Storing vectors to SSD with optimized layout...")
        
        # Group vectors by similarity (simplified clustering)
        clustered_vectors = self._cluster_vectors_for_storage(vectors)
        
        with open(self.filename, 'wb') as f:
            page_id = 0
            current_page = bytearray(self.page_size)
            page_offset = 0
            
            for cluster in clustered_vectors:
                for vector_id, vector in cluster:
                    if page_offset + self.vector_size > self.page_size:
                        # Write current page and start new one
                        f.write(current_page)
                        page_id += 1
                        current_page = bytearray(self.page_size)
                        page_offset = 0
                    
                    # Store vector in current page
                    vector_bytes = vector.astype(np.float32).tobytes()
                    current_page[page_offset:page_offset + len(vector_bytes)] = vector_bytes
                    
                    self.mapping_table[vector_id] = (page_id, page_offset)
                    page_offset += self.vector_size
            
            # Write final page
            if page_offset > 0:
                f.write(current_page)
    
    def read_vectors(self, vector_ids: List[int]) -> Tuple[Dict[int, np.ndarray], int]:
        """Read vectors with I/O deduplication"""
        # Group vector_ids by page
        page_requests = defaultdict(list)
        for vector_id in vector_ids:
            if vector_id in self.mapping_table:
                page_id, offset = self.mapping_table[vector_id]
                page_requests[page_id].append((vector_id, offset))
        
        # Deduplicate and batch I/O operations
        vectors = {}
        io_ops = 0
        
        with open(self.filename, 'rb') as f:
            for page_id, vector_requests in page_requests.items():
                # Check cache first
                if page_id in self.buffer_cache:
                    page_data = self.buffer_cache[page_id]
                else:
                    # Read page from SSD
                    f.seek(page_id * self.page_size)
                    page_data = f.read(self.page_size)
                    io_ops += 1
                    
                    # Update cache
                    if len(self.buffer_cache) >= self.max_cache_size:
                        # Simple LRU eviction
                        oldest_page = next(iter(self.buffer_cache))
                        del self.buffer_cache[oldest_page]
                    self.buffer_cache[page_id] = page_data
                
                # Extract vectors from page
                for vector_id, offset in vector_requests:
                    vector_bytes = page_data[offset:offset + self.vector_size]
                    vector = np.frombuffer(vector_bytes, dtype=np.float32)[:self.vector_dim]
                    vectors[vector_id] = vector
        
        return vectors, io_ops
    
    def _cluster_vectors_for_storage(self, vectors: Dict[int, np.ndarray]) -> List[List[Tuple[int, np.ndarray]]]:
        """Simple clustering for optimized storage layout"""
        # For simplicity, just group vectors sequentially
        # In practice, this would use actual clustering based on similarity
        cluster_size = 100
        clusters = []
        current_cluster = []
        
        for vector_id, vector in vectors.items():
            current_cluster.append((vector_id, vector))
            if len(current_cluster) >= cluster_size:
                clusters.append(current_cluster)
                current_cluster = []
        
        if current_cluster:
            clusters.append(current_cluster)
        
        return clusters

class HeuristicReranker:
    """Heuristic re-ranking with mini-batch processing"""
    
    def __init__(self, mini_batch_size: int, threshold: float, stability_threshold: int):
        self.mini_batch_size = mini_batch_size
        self.threshold = threshold
        self.stability_threshold = stability_threshold
    
    def rerank(self, query_vector: np.ndarray, candidate_ids: List[int], 
               storage: SSDStorage, k: int) -> Tuple[List[int], List[float], int]:
        """Perform heuristic re-ranking as described in Algorithm 1"""
        
        priority_queue = []  # max-heap for top-k results
        stability_counter = 0
        total_io_ops = 0
        
        # Process candidates in mini-batches
        for i in range(0, len(candidate_ids), self.mini_batch_size):
            batch_end = min(i + self.mini_batch_size, len(candidate_ids))
            batch_ids = candidate_ids[i:batch_end]
            
            # Get previous top-k vector IDs
            prev_top_k = [item[1] for item in sorted(priority_queue)[-k:]] if priority_queue else []
            
            # Read vectors for current mini-batch
            batch_vectors, io_ops = storage.read_vectors(batch_ids)
            total_io_ops += io_ops
            
            # Calculate distances and update priority queue
            for vector_id, vector in batch_vectors.items():
                distance = np.linalg.norm(query_vector - vector)
                
                if len(priority_queue) < k:
                    heapq.heappush(priority_queue, (-distance, vector_id))
                elif distance < -priority_queue[0][0]:  # Better than worst in top-k
                    heapq.heapreplace(priority_queue, (-distance, vector_id))
            
            # Calculate change rate
            current_top_k = [item[1] for item in sorted(priority_queue)[-k:]]
            change_rate = len(set(current_top_k) - set(prev_top_k)) / k if prev_top_k else 1.0
            
            # Check termination condition
            if change_rate <= self.threshold:
                stability_counter += 1
                if stability_counter >= self.stability_threshold:
                    break
            else:
                stability_counter = 0
        
        # Extract final results
        final_results = sorted(priority_queue, key=lambda x: -x[0])
        result_ids = [item[1] for item in final_results]
        result_distances = [-item[0] for item in final_results]
        
        return result_ids, result_distances, total_io_ops

class NavigationGraph:
    """In-memory navigation graph for posting list centroids"""
    
    def __init__(self, centroids: np.ndarray, k: int = 64):
        self.centroids = centroids
        self.k = k
        self.graph = self._build_graph()
    
    def _build_graph(self) -> Dict[int, List[int]]:
        """Build navigation graph using simplified SPTAG approach"""
        graph = {}
        
        for i, centroid in enumerate(self.centroids):
            # Find k nearest neighbors for each centroid
            distances = np.linalg.norm(self.centroids - centroid, axis=1)
            neighbors = np.argsort(distances)[1:self.k+1]  # Exclude self
            graph[i] = neighbors.tolist()
        
        return graph
    
    def search(self, query_vector: np.ndarray, m: int) -> List[int]:
        """Search for top-m nearest posting lists"""
        # Start from a random centroid (simplified entry point selection)
        current = np.random.randint(len(self.centroids))
        visited = set()
        candidates = []
        
        # Greedy graph traversal
        for _ in range(min(1000, len(self.centroids))):  # Limit iterations
            if current in visited:
                break
            
            visited.add(current)
            distance = np.linalg.norm(query_vector - self.centroids[current])
            candidates.append((distance, current))
            
            # Find best unvisited neighbor
            best_neighbor = None
            best_distance = float('inf')
            
            for neighbor in self.graph.get(current, []):
                if neighbor not in visited:
                    neighbor_distance = np.linalg.norm(query_vector - self.centroids[neighbor])
                    if neighbor_distance < best_distance:
                        best_distance = neighbor_distance
                        best_neighbor = neighbor
            
            if best_neighbor is None:
                break
            current = best_neighbor
        
        # Return top-m candidates
        candidates.sort()
        return [candidate[1] for candidate in candidates[:m]]

class FusionANNS:
    """Main FusionANNS system implementation"""
    
    def __init__(self, config: FusionConfig):
        self.config = config
        self.pq = ProductQuantizer(
            config.dimension, 
            config.pq_subspaces, 
            config.pq_clusters_per_subspace
        )
        self.gpu_memory_manager = GPUMemoryManager(config.gpu_memory_blocks)
        self.storage = SSDStorage("fusionanns_vectors.bin", config.dimension)
        self.reranker = HeuristicReranker(
            config.mini_batch_size,
            config.heuristic_threshold,
            config.stability_counter_threshold
        )
        
        # Multi-tiered index components
        self.posting_lists_metadata = {}  # posting_list_id -> [vector_ids]
        self.navigation_graph = None
        self.gpu_compressed_vectors = None
        self.vector_id_to_compressed_idx = {}
        
    def build_index(self, vectors: Dict[int, np.ndarray]) -> None:
        """Build multi-tiered index structure"""
        print("Building FusionANNS multi-tiered index...")
        
        # Step 1: Hierarchical balanced clustering
        self._perform_clustering(vectors)
        
        # Step 2: Train product quantization
        vector_array = np.array(list(vectors.values()))
        self.pq.train(vector_array)
        
        # Step 3: Compress vectors and store in GPU memory
        self._prepare_gpu_storage(vectors)
        
        # Step 4: Store raw vectors on SSD
        self.storage.store_vectors(vectors)
        
        print("Index building completed!")
    
    def search(self, query_vector: np.ndarray, k: int = 10, m: int = 50, 
               n: int = 100) -> QueryResult:
        """Perform ANNS search using CPU/GPU collaborative filtering"""
        start_time = time.time()
        total_io_ops = 0
        
        # Step 1: Graph traversal to find top-m posting lists
        if self.navigation_graph is None:
            raise RuntimeError("Index not built. Call build_index() first.")
        
        top_m_lists = self.navigation_graph.search(query_vector, m)
        
        # Step 2: Collect candidate vector IDs
        candidate_ids = []
        for list_id in top_m_lists:
            if list_id in self.posting_lists_metadata:
                candidate_ids.extend(self.posting_lists_metadata[list_id])
        
        # Step 3: GPU collaborative filtering
        if GPU_AVAILABLE:
            top_n_candidates = self._gpu_filtering(query_vector, candidate_ids, n)
        else:
            # Fallback to CPU-based filtering
            top_n_candidates = self._cpu_filtering(query_vector, candidate_ids, n)
        
        # Step 4: Heuristic re-ranking
        final_ids, final_distances, rerank_io_ops = self.reranker.rerank(
            query_vector, top_n_candidates, self.storage, k
        )
        
        total_io_ops += rerank_io_ops
        latency_ms = (time.time() - start_time) * 1000
        
        return QueryResult(
            vector_ids=final_ids[:k],
            distances=final_distances[:k],
            latency_ms=latency_ms,
            io_operations=total_io_ops
        )
    
    def _perform_clustering(self, vectors: Dict[int, np.ndarray]) -> None:
        """Perform hierarchical balanced clustering"""
        print("Performing hierarchical balanced clustering...")
        
        # Simple k-means clustering (in practice, use hierarchical balanced clustering)
        vector_array = np.array(list(vectors.values()))
        vector_ids = list(vectors.keys())
        
        # Create posting list centroids
        num_clusters = min(self.config.num_posting_lists, len(vectors) // 10)
        centroids = vector_array[np.random.choice(len(vector_array), num_clusters, replace=False)]
        
        # Assign vectors to clusters with replication for boundary vectors
        self.posting_lists_metadata = defaultdict(list)
        
        for i, (vector_id, vector) in enumerate(vectors.items()):
            distances = np.linalg.norm(centroids - vector, axis=1)
            closest_clusters = np.argsort(distances)
            
            # Assign to closest cluster
            self.posting_lists_metadata[closest_clusters[0]].append(vector_id)
            
            # Boundary vector replication (simplified)
            min_distance = distances[closest_clusters[0]]
            for j in range(1, min(self.config.replication_factor, len(closest_clusters))):
                cluster_id = closest_clusters[j]
                if distances[cluster_id] <= 1.1 * min_distance:  # epsilon = 0.1
                    self.posting_lists_metadata[cluster_id].append(vector_id)
        
        # Create navigation graph
        self.navigation_graph = NavigationGraph(centroids)
    
    def _prepare_gpu_storage(self, vectors: Dict[int, np.ndarray]) -> None:
        """Prepare compressed vectors for GPU storage"""
        print("Preparing GPU storage with compressed vectors...")
        
        vector_array = np.array(list(vectors.values()))
        vector_ids = list(vectors.keys())
        
        # Compress vectors using PQ
        compressed_vectors = self.pq.encode(vector_array)
        
        if GPU_AVAILABLE:
            self.gpu_compressed_vectors = cp.array(compressed_vectors)
        else:
            self.gpu_compressed_vectors = compressed_vectors
        
        # Create mapping from vector_id to compressed vector index
        for i, vector_id in enumerate(vector_ids):
            self.vector_id_to_compressed_idx[vector_id] = i
    
    def _gpu_filtering(self, query_vector: np.ndarray, candidate_ids: List[int], n: int) -> List[int]:
        """GPU-based collaborative filtering"""
        # Allocate GPU memory block
        block_id = self.gpu_memory_manager.allocate_block()
        if block_id is None:
            # Fallback to CPU if no GPU memory available
            return self._cpu_filtering(query_vector, candidate_ids, n)
        
        try:
            # Compute distance table on GPU
            distance_table = self.pq.compute_distance_table(query_vector)
            gpu_distance_table = cp.array(distance_table)
            
            # Deduplicate candidate IDs
            unique_candidates = list(set(candidate_ids))
            
            # Calculate PQ distances on GPU
            distances = []
            for vector_id in unique_candidates:
                if vector_id in self.vector_id_to_compressed_idx:
                    idx = self.vector_id_to_compressed_idx[vector_id]
                    pq_code = self.gpu_compressed_vectors[idx]
                    
                    # Calculate PQ distance
                    distance = 0
                    for j in range(self.config.pq_subspaces):
                        distance += gpu_distance_table[j, pq_code[j]]
                    
                    distances.append((float(distance), vector_id))
            
            # Sort and return top-n
            distances.sort()
            return [vector_id for _, vector_id in distances[:n]]
            
        finally:
            self.gpu_memory_manager.release_block(block_id)
    
    def _cpu_filtering(self, query_vector: np.ndarray, candidate_ids: List[int], n: int) -> List[int]:
        """CPU-based filtering (fallback)"""
        distance_table = self.pq.compute_distance_table(query_vector)
        unique_candidates = list(set(candidate_ids))
        
        distances = []
        for vector_id in unique_candidates:
            if vector_id in self.vector_id_to_compressed_idx:
                idx = self.vector_id_to_compressed_idx[vector_id]
                pq_code = self.gpu_compressed_vectors[idx]
                
                # Calculate PQ distance
                distance = sum(distance_table[j, pq_code[j]] for j in range(self.config.pq_subspaces))
                distances.append((distance, vector_id))
        
        distances.sort()
        return [vector_id for _, vector_id in distances[:n]]

def demo_fusionanns():
    """Demonstration of FusionANNS system"""
    print("FusionANNS Demo - Billion-scale Vector Search System")
    print("=" * 60)
    
    # Configuration
    config = FusionConfig(
        dimension=128,
        num_vectors=10000,  # Reduced for demo
        num_posting_lists=1000,
        pq_subspaces=8,
        mini_batch_size=10
    )
    
    # Generate synthetic dataset
    print("Generating synthetic dataset...")
    np.random.seed(42)
    vectors = {}
    for i in range(config.num_vectors):
        vectors[i] = np.random.randn(config.dimension).astype(np.float32)
    
    # Initialize FusionANNS
    fusion_anns = FusionANNS(config)
    
    # Build index
    fusion_anns.build_index(vectors)
    
    # Perform searches
    print("\nPerforming sample searches...")
    query_vector = np.random.randn(config.dimension).astype(np.float32)
    
    # Search with different parameters
    for k in [10, 50, 100]:
        result = fusion_anns.search(query_vector, k=k, m=20, n=50)
        print(f"Top-{k} search:")
        print(f"  Latency: {result.latency_ms:.2f} ms")
        print(f"  I/O operations: {result.io_operations}")
        print(f"  Results: {len(result.vector_ids)} vectors")
        print(f"  Sample distances: {result.distances[:3]}")
        print()
    
    print("Demo completed successfully!")

if __name__ == "__main__":
    demo_fusionanns()
