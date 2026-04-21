# benchmarks/comparison_scipy.py

import numpy as np

from utils.generators import (
    generate_random_sparse,
    generate_spd_matrix,
    generate_sparse_vector
)
from utils.metrics import time_function
from utils.plotting import plot_runtime_scaling

from operations.spmv import spmv_csr as spmv
from operations.spmm import spmm_csr as spmm
from solvers.iterative.conjugate_gradient import conjugate_gradient_solver

# SciPy
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg


# ============================================================
# 1. Conversion: Custom CSR → SciPy CSR
# ============================================================

def to_scipy_csr(A):
    """
    Convert custom CSR to SciPy CSR
    """
    return csr_matrix(
        (A.values, A.col_index, A.row_ptr),
        shape=(A.rows, A.cols)
    )


# ============================================================
# 2. SpMV Comparison
# ============================================================

def benchmark_spmv_comparison(A, x):
    """
    Compare SpMV (custom vs SciPy)
    """

    A_scipy = to_scipy_csr(A)
    x_np = np.array(x)

    # Custom
    y_custom, t_custom = time_function(spmv, A, x)

    # SciPy
    y_scipy, t_scipy = time_function(lambda M, v: M.dot(v), A_scipy, x_np)

    y_scipy = y_scipy.tolist()

    # Error
    error = np.linalg.norm(np.array(y_custom) - np.array(y_scipy))

    return {
        "custom_time": t_custom,
        "scipy_time": t_scipy,
        "error": error
    }


# ============================================================
# 3. SpMM Comparison
# ============================================================

def benchmark_spmm_comparison(A, B):
    """
    Compare SpMM (custom vs SciPy)
    """

    A_scipy = to_scipy_csr(A)
    B_scipy = to_scipy_csr(B)

    # Custom
    _, t_custom = time_function(spmm, A, B)

    # SciPy
    _, t_scipy = time_function(lambda M1, M2: M1.dot(M2), A_scipy, B_scipy)

    return {
        "custom_time": t_custom,
        "scipy_time": t_scipy
    }


# ============================================================
# 4. CG Solver Comparison (FIXED: SPD ONLY)
# ============================================================

def benchmark_cg_comparison(A, b):
    """
    Compare Conjugate Gradient (custom vs SciPy)
    A MUST be SPD
    """

    A_scipy = to_scipy_csr(A)
    b_np = np.array(b)

    # Custom
    (x_custom, _), t_custom = time_function(
        conjugate_gradient_solver,
        A,
        b,
        tol=1e-8,
        max_iter=500
    )

    # SciPy
    (x_scipy, _), t_scipy = time_function(
        cg,
        A_scipy,
        b_np,
        rtol=1e-8,
        maxiter=500
    )

    x_scipy = x_scipy.tolist()

    error = np.linalg.norm(np.array(x_custom) - np.array(x_scipy))

    return {
        "custom_time": t_custom,
        "scipy_time": t_scipy,
        "error": error
    }


# ============================================================
# 5. Scaling Benchmark
# ============================================================

def run_scaling_comparison(sizes, density=0.01):
    """
    Compare scaling vs SciPy
    """

    spmv_custom = []
    spmv_scipy = []

    cg_custom = []
    cg_scipy = []

    for size in sizes:
        print(f"Running size = {size}")

        # ---- SpMV uses general sparse matrix ----
        A = generate_random_sparse(size, size, density)
        x = generate_sparse_vector(size, density=0.1)

        spmv_res = benchmark_spmv_comparison(A, x)
        spmv_custom.append(spmv_res["custom_time"])
        spmv_scipy.append(spmv_res["scipy_time"])

        # ---- CG uses SPD matrix (FIXED) ----
        A_spd = generate_spd_matrix(size, density)
        x_true = generate_sparse_vector(size, density=0.5)
        b = spmv(A_spd, x_true)

        try:
            cg_res = benchmark_cg_comparison(A_spd, b)
            cg_custom.append(cg_res["custom_time"])
            cg_scipy.append(cg_res["scipy_time"])
        except Exception:
            cg_custom.append(None)
            cg_scipy.append(None)

    return {
        "SpMV (Custom)": spmv_custom,
        "SpMV (SciPy)": spmv_scipy,
        "CG (Custom)": cg_custom,
        "CG (SciPy)": cg_scipy
    }


# ============================================================
# 6. Plot Results
# ============================================================

def plot_comparison(sizes, results):
    """
    Plot comparison results
    """

    # SpMV
    plot_runtime_scaling(
        sizes,
        {
            "Custom": results["SpMV (Custom)"],
            "SciPy": results["SpMV (SciPy)"]
        },
        title="SpMV: Custom vs SciPy"
    )

    # CG
    plot_runtime_scaling(
        sizes,
        {
            "Custom": results["CG (Custom)"],
            "SciPy": results["CG (SciPy)"]
        },
        title="CG Solver: Custom vs SciPy"
    )


# ============================================================
# 7. Full Runner
# ============================================================

def run_all_comparisons():
    print("=== SCIPY COMPARISON ===")

    # ---- Single test ----

    # SpMV
    A = generate_random_sparse(500, 500, 0.01)
    x = generate_sparse_vector(500, 0.1)

    print("\nSpMV Comparison:")
    print(benchmark_spmv_comparison(A, x))

    # CG (FIXED → SPD)
    A_spd = generate_spd_matrix(500, 0.01)
    x_true = generate_sparse_vector(500, 0.5)
    b = spmv(A_spd, x_true)

    print("\nCG Comparison:")
    print(benchmark_cg_comparison(A_spd, b))

    # ---- Scaling ----
    sizes = [200, 400, 800, 1200]

    results = run_scaling_comparison(sizes)
    plot_comparison(sizes, results)


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    run_all_comparisons()