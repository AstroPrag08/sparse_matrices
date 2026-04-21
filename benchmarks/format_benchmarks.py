# benchmarks/format_benchmarks.py

from utils.generators import (
    generate_random_sparse,
    generate_banded_matrix
)
from utils.metrics import (
    estimate_memory,
    count_nnz,
    time_function,
    matrix_summary
)
from utils.plotting import (
    plot_runtime_scaling,
    plot_memory_usage,
    plot_bar
)

from formats.conversions import (
    csr_to_coo,
    csr_to_csc,
    csr_to_dok,
    csr_to_lil,
    csr_to_dia,
    csr_to_ell
)


# ============================================================
# 1. Convert CSR to all formats
# ============================================================

def convert_all_formats(csr):
    return {
        "CSR": csr,
        "COO": csr_to_coo(csr),
        "CSC": csr_to_csc(csr),
        "DOK": csr_to_dok(csr),
        "LIL": csr_to_lil(csr),
        "DIA": csr_to_dia(csr),
        "ELL": csr_to_ell(csr)
    }


# ============================================================
# 2. Benchmark memory usage
# ============================================================

def benchmark_memory(csr):
    formats = convert_all_formats(csr)

    memory_results = {}
    nnz_results = {}

    for name, mat in formats.items():
        memory_results[name] = estimate_memory(mat)
        nnz_results[name] = count_nnz(mat)

    return memory_results, nnz_results


# ============================================================
# 3. Benchmark conversion time
# ============================================================

def benchmark_conversion(csr):
    results = {}

    conversions = {
        "COO": csr_to_coo,
        "CSC": csr_to_csc,
        "DOK": csr_to_dok,
        "LIL": csr_to_lil,
        "DIA": csr_to_dia,
        "ELL": csr_to_ell
    }

    for name, func in conversions.items():
        _, t = time_function(func, csr)
        results[name] = t

    results["CSR"] = 0.0  # base format

    return results


# ============================================================
# 4. Run benchmark for a single matrix
# ============================================================

def run_single_benchmark(matrix_type="random", size=1000, density=0.01):
    """
    matrix_type: "random" or "banded"
    """

    if matrix_type == "random":
        csr = generate_random_sparse(size, size, density)
    elif matrix_type == "banded":
        csr = generate_banded_matrix(size, bandwidth=5)
    else:
        raise ValueError("Unknown matrix type")

    memory, nnz = benchmark_memory(csr)
    conversion = benchmark_conversion(csr)

    summary = matrix_summary(csr)

    return {
        "summary": summary,
        "memory": memory,
        "nnz": nnz,
        "conversion_time": conversion
    }


# ============================================================
# 5. Scaling Benchmark
# ============================================================

def run_scaling_benchmark(sizes, density=0.01):
    """
    Evaluate how formats scale with matrix size
    """

    memory_results = {fmt: [] for fmt in ["CSR", "COO", "CSC", "DOK", "LIL", "DIA", "ELL"]}
    time_results = {fmt: [] for fmt in ["CSR", "COO", "CSC", "DOK", "LIL", "DIA", "ELL"]}

    for size in sizes:
        csr = generate_random_sparse(size, size, density)

        memory, _ = benchmark_memory(csr)
        conversion = benchmark_conversion(csr)

        for fmt in memory_results:
            memory_results[fmt].append(memory[fmt])
            time_results[fmt].append(conversion.get(fmt, 0.0))

    return memory_results, time_results


# ============================================================
# 6. Plot Results
# ============================================================

def plot_format_results(memory, conversion, title_prefix=""):
    """
    Plot memory + conversion time
    """

    # Memory plot
    plot_bar(
        labels=list(memory.keys()),
        values=list(memory.values()),
        title=f"{title_prefix} Memory Usage",
        xlabel="Format",
        ylabel="Memory (bytes)"
    )

    # Conversion time plot
    plot_bar(
        labels=list(conversion.keys()),
        values=list(conversion.values()),
        title=f"{title_prefix} Conversion Time",
        xlabel="Format",
        ylabel="Time (seconds)"
    )


def plot_scaling_results(sizes, memory_results, time_results):
    """
    Plot scaling behavior
    """

    plot_runtime_scaling(
        sizes,
        memory_results,
        title="Memory Scaling Across Formats"
    )

    plot_runtime_scaling(
        sizes,
        time_results,
        title="Conversion Time Scaling Across Formats"
    )


# ============================================================
# 7. Main Benchmark Runner
# ============================================================

def run_all_format_benchmarks():
    """
    Run full benchmark suite
    """

    print("=== FORMAT BENCHMARKS ===")

    # ---- Single test ----
    result = run_single_benchmark(size=1000, density=0.01)

    print("\nMatrix Summary:")
    for k, v in result["summary"].items():
        print(f"{k}: {v}")

    print("\nMemory Usage:")
    for k, v in result["memory"].items():
        print(f"{k}: {v}")

    print("\nConversion Time:")
    for k, v in result["conversion_time"].items():
        print(f"{k}: {v:.6f}")

    # Plot single result
    plot_format_results(result["memory"], result["conversion_time"])

    # ---- Scaling ----
    sizes = [200, 400, 800, 1200]

    memory_results, time_results = run_scaling_benchmark(sizes)

    plot_scaling_results(sizes, memory_results, time_results)


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    run_all_format_benchmarks()