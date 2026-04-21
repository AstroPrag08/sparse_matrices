# benchmarks/graph_benchmarks.py

from utils.generators import generate_random_graph
from utils.metrics import time_function
from utils.plotting import (
    plot_runtime_scaling,
    plot_convergence,
    plot_multiple_lines
)

from graph.bfs import bfs
from graph.dfs import dfs
from graph.dijkstra import dijkstra
from graph.pagerank import pagerank


# ============================================================
# 1. Single Graph Benchmark
# ============================================================

def run_single_graph_benchmark(n=1000, edge_prob=0.01):
    """
    Run BFS, DFS, Dijkstra, PageRank on one graph
    """

    # --- Correct: unweighted graph for BFS/DFS ---
    G_unweighted = generate_random_graph(n, edge_prob, weighted=False)

    # --- Weighted graph for Dijkstra ---
    G_weighted = generate_random_graph(n, edge_prob, weighted=True)

    results = {}

    # BFS
    _, t = time_function(bfs, G_unweighted, 0)
    results["BFS"] = t

    # DFS
    _, t = time_function(dfs, G_unweighted, 0)
    results["DFS"] = t

    # Dijkstra (requires weights)
    _, t = time_function(dijkstra, G_weighted, 0)
    results["Dijkstra"] = t

    # PageRank (unweighted graph is fine)
    _, t = time_function(pagerank, G_unweighted, max_iter=50)
    results["PageRank"] = t

    return results


# ============================================================
# 2. Scaling Benchmark (nodes)
# ============================================================

def run_size_scaling(sizes, edge_prob=0.01):
    """
    Measure scaling with number of nodes
    """

    results = {
        "BFS": [],
        "DFS": [],
        "Dijkstra": [],
        "PageRank": []
    }

    for n in sizes:
        print(f"Running graph size = {n}")

        res = run_single_graph_benchmark(n, edge_prob)

        for key in results:
            results[key].append(res[key])

    return results


# ============================================================
# 3. Density Scaling Benchmark
# ============================================================

def run_density_scaling(n=1000, probs=None):
    """
    Measure scaling with edge density
    """

    if probs is None:
        probs = [0.001, 0.005, 0.01, 0.02]

    results = {
        "BFS": [],
        "DFS": [],
        "Dijkstra": [],
        "PageRank": []
    }

    for p in probs:
        print(f"Running edge probability = {p}")

        res = run_single_graph_benchmark(n, p)

        for key in results:
            results[key].append(res[key])

    return results


# ============================================================
# 4. PageRank Convergence (FIXED)
# ============================================================

def track_pagerank_convergence(G, max_iter=50):
    prev = None
    diffs = []

    for i in range(1, max_iter + 1):
        curr, _ = pagerank(G, max_iter=i)   

        if prev is None:
            diffs.append(1.0)
        else:
            diff = sum(abs(curr[j] - prev[j]) for j in range(len(curr)))
            diffs.append(diff)

        prev = curr

    return list(range(1, max_iter + 1)), diffs


# ============================================================
# 5. Plotting Functions
# ============================================================

def plot_size_results(sizes, results):
    plot_multiple_lines(
        sizes,
        results,
        title="Graph Algorithm Runtime vs Nodes",
        xlabel="Number of Nodes",
        ylabel="Time (seconds)"
    )


def plot_density_results(probs, results):
    plot_multiple_lines(
        probs,
        results,
        title="Graph Algorithm Runtime vs Density",
        xlabel="Edge Probability",
        ylabel="Time (seconds)"
    )


def plot_pagerank_convergence(iters, diffs):
    plot_convergence(
        iters,
        diffs,
        title="PageRank Convergence"
    )


# ============================================================
# 6. Full Benchmark Runner
# ============================================================

def run_all_graph_benchmarks():
    print("=== GRAPH BENCHMARKS ===")

    # ---- Size scaling ----
    sizes = [200, 400, 800, 1200]

    size_results = run_size_scaling(sizes)
    print("\nSize Scaling Results:")
    for k, v in size_results.items():
        print(f"{k}: {v}")

    plot_size_results(sizes, size_results)

    # ---- Density scaling ----
    probs = [0.001, 0.005, 0.01, 0.02]

    density_results = run_density_scaling(1000, probs)
    print("\nDensity Scaling Results:")
    for k, v in density_results.items():
        print(f"{k}: {v}")

    plot_density_results(probs, density_results)

    # ---- PageRank convergence ----
    print("\nPageRank Convergence")

    G = generate_random_graph(500, 0.01, weighted=False)
    iters, diffs = track_pagerank_convergence(G)

    plot_pagerank_convergence(iters, diffs)


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    run_all_graph_benchmarks()