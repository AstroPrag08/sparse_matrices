# benchmarks/operation_benchmarks.py

from utils.generators import (
    generate_random_sparse,
    generate_sparse_vector
)
from utils.metrics import (
    time_function,
    count_nnz
)
from utils.plotting import (
    plot_runtime_scaling,
    plot_multiple_lines
)

from operations.addition import add_csr as sparse_add
from operations.transpose import transpose as sparse_transpose
from operations.spmv import spmv_csr as spmv
from operations.spmm import spmm_csr as spmm


# ============================================================
# 1. Single Operation Benchmarks
# ============================================================

def benchmark_addition(A, B):
    _, t = time_function(sparse_add, A, B)
    return t


def benchmark_transpose(A):
    _, t = time_function(sparse_transpose, A)
    return t


def benchmark_spmv(A, x):
    _, t = time_function(spmv, A, x)
    return t


def benchmark_spmm(A, B):
    _, t = time_function(spmm, A, B)
    return t


# ============================================================
# 2. Run Benchmark for One Size
# ============================================================

def run_single_benchmark(size=1000, density=0.01):
    """
    Run all operation benchmarks for a single matrix size
    """

    # Generate matrices
    A = generate_random_sparse(size, size, density)
    B = generate_random_sparse(size, size, density)

    # Vector for SpMV
    x = generate_sparse_vector(size, density)

    results = {}

    results["addition"] = benchmark_addition(A, B)
    results["transpose"] = benchmark_transpose(A)
    results["spmv"] = benchmark_spmv(A, x)
    results["spmm"] = benchmark_spmm(A, B)

    nnz = count_nnz(A)

    return results, nnz


# ============================================================
# 3. Scaling Benchmark (Size Scaling)
# ============================================================

def run_scaling_benchmark(sizes, density=0.01):
    """
    Measure how operations scale with matrix size
    """

    results = {
        "addition": [],
        "transpose": [],
        "spmv": [],
        "spmm": []
    }

    nnz_values = []

    for size in sizes:
        print(f"Running size = {size}")

        res, nnz = run_single_benchmark(size, density)

        for key in results:
            results[key].append(res[key])

        nnz_values.append(nnz)

    return results, nnz_values


# ============================================================
# 4. Density Benchmark
# ============================================================

def run_density_benchmark(size=1000, densities=None):
    """
    Measure how operations scale with density
    """

    if densities is None:
        densities = [0.001, 0.005, 0.01, 0.02]

    results = {
        "addition": [],
        "transpose": [],
        "spmv": [],
        "spmm": []
    }

    nnz_values = []

    for density in densities:
        print(f"Running density = {density}")

        res, nnz = run_single_benchmark(size, density)

        for key in results:
            results[key].append(res[key])

        nnz_values.append(nnz)

    return results, nnz_values


# ============================================================
# 5. Plotting Functions
# ============================================================

def plot_size_scaling(sizes, results):
    """
    Plot runtime vs matrix size
    """

    plot_multiple_lines(
        sizes,
        results,
        title="Operation Runtime vs Matrix Size",
        xlabel="Matrix Size (n x n)",
        ylabel="Time (seconds)"
    )


def plot_density_scaling(densities, results):
    """
    Plot runtime vs density
    """

    plot_multiple_lines(
        densities,
        results,
        title="Operation Runtime vs Density",
        xlabel="Density",
        ylabel="Time (seconds)"
    )


def plot_nnz_scaling(nnz_values, results):
    """
    Plot runtime vs nnz (IMPORTANT for report)
    """

    plot_multiple_lines(
        nnz_values,
        results,
        title="Operation Runtime vs nnz",
        xlabel="Number of Non-Zero Elements (nnz)",
        ylabel="Time (seconds)"
    )


# ============================================================
# 6. Full Benchmark Runner
# ============================================================

def run_all_operation_benchmarks():
    print("=== OPERATION BENCHMARKS ===")

    # ---- Size Scaling ----
    sizes = [200, 400, 800, 1200]

    size_results, nnz_values = run_scaling_benchmark(sizes)

    print("\nSize Scaling Results:")
    for op in size_results:
        print(f"{op}: {size_results[op]}")

    plot_size_scaling(sizes, size_results)
    plot_nnz_scaling(nnz_values, size_results)

    # ---- Density Scaling ----
    densities = [0.001, 0.005, 0.01, 0.02]

    density_results, _ = run_density_benchmark(1000, densities)

    print("\nDensity Scaling Results:")
    for op in density_results:
        print(f"{op}: {density_results[op]}")

    plot_density_scaling(densities, density_results)


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    run_all_operation_benchmarks()