# benchmarks/solver_benchmarks.py

import math

from utils.generators import (
    generate_spd_matrix,
    generate_diagonally_dominant,
    generate_sparse_vector
)
from utils.metrics import time_function
from utils.plotting import (
    plot_runtime_scaling,
    plot_convergence,
    plot_bar
)

from operations.spmv import spmv_csr as spmv

from solvers.iterative.jacobi import jacobi_solver
from solvers.iterative.gauss_seidel import gauss_seidel_solver
from solvers.iterative.conjugate_gradient import conjugate_gradient_solver
from solvers.iterative.gmres import gmres_solver
from solvers.iterative.bicgstab import bicgstab_solver

from solvers.direct.lu import solve_lu as lu_solve
from solvers.direct.cholesky import solve_cholesky as cholesky_solve


# ============================================================
# 1. Residual Computation
# ============================================================

def compute_residual(A, x, b):
    """
    Compute ||Ax - b||_2
    """
    Ax = spmv(A, x)
    return math.sqrt(sum((Ax[i] - b[i]) ** 2 for i in range(len(b))))


# ============================================================
# 2. Solver Wrapper
# ============================================================

def run_solver(solver_func, A, b, **kwargs):
    """
    Runs solver and returns:
        solution, runtime, residual
    """
    result, t = time_function(solver_func, A, b, **kwargs)

    # Handle both iterative and direct solvers
    if isinstance(result, tuple):
        x, _ = result
    else:
        x = result

    residual = compute_residual(A, x, b)
    return x, t, residual


# ============================================================
# 3. SPD Benchmark (Correct usage)
# ============================================================

def run_spd_benchmark(size=500, density=0.01):
    """
    Compare solvers on SPD matrices
    """

    A = generate_spd_matrix(size, density)
    x_true = generate_sparse_vector(size, density=0.5)
    b = spmv(A, x_true)

    results = {}

    # Iterative solvers (SPD-compatible)
    iterative = {
        "CG": conjugate_gradient_solver,
        "GMRES": gmres_solver,
        "BiCGSTAB": bicgstab_solver
    }

    for name, solver in iterative.items():
        try:
            _, t, res = run_solver(solver, A, b, tol=1e-8, max_iter=500)
            results[name] = {"time": t, "residual": res}
        except Exception as e:
            results[name] = {"time": None, "residual": None}
            print(e)

    # Direct solvers
    for name, solver in {
        "Cholesky": cholesky_solve,
        "LU": lu_solve
    }.items():
        try:
            _, t, res = run_solver(solver, A, b)
            results[name] = {"time": t, "residual": res}
        except Exception as e:
            results[name] = {"time": None, "residual": None}
            print(e)

    return results


# ============================================================
# 4. General Matrix Benchmark
# ============================================================

def run_general_benchmark(size=500, density=0.01):
    """
    Compare solvers on diagonally dominant matrices
    """

    A = generate_diagonally_dominant(size, density)
    x_true = generate_sparse_vector(size, density=0.5)
    b = spmv(A, x_true)

    results = {}

    solvers = {
        "Jacobi": jacobi_solver,
        "Gauss-Seidel": gauss_seidel_solver,
        "GMRES": gmres_solver,
        "BiCGSTAB": bicgstab_solver
    }

    for name, solver in solvers.items():
        try:
            _, t, res = run_solver(solver, A, b, tol=1e-8, max_iter=500)
            results[name] = {"time": t, "residual": res}
        except Exception as e:
            results[name] = {"time": None, "residual": None}
            print(e)

    return results


# ============================================================
# 5. Convergence Tracking (FIXED)
# ============================================================

def track_convergence(solver_func, A, b, max_iter=50):
    """
    Track convergence by running solver with increasing iterations
    (robust approach)
    """

    residuals = []

    for k in range(1, max_iter + 1):
        try:
            x, _ = solver_func(A, b, tol=1e-12, max_iter=k)
            r = compute_residual(A, x, b)
            residuals.append(r)
        except Exception:
            residuals.append(None)

    return list(range(1, max_iter + 1)), residuals


# ============================================================
# 6. Scaling Benchmark
# ============================================================

def run_scaling_benchmark(sizes, density=0.01):
    """
    Compare solver runtime scaling (SPD case)
    """

    results = {
        "CG": [],
        "GMRES": [],
        "BiCGSTAB": []
    }

    for size in sizes:
        print(f"Running size = {size}")

        A = generate_spd_matrix(size, density)
        x_true = generate_sparse_vector(size, density=0.5)
        b = spmv(A, x_true)

        for name, solver in {
            "CG": conjugate_gradient_solver,
            "GMRES": gmres_solver,
            "BiCGSTAB": bicgstab_solver
        }.items():

            try:
                _, t, _ = run_solver(solver, A, b, tol=1e-8, max_iter=500)
                results[name].append(t)
            except Exception:
                results[name].append(None)

    return results


# ============================================================
# 7. Plotting (FIXED)
# ============================================================

def plot_solver_comparison(results, title="Solver Comparison"):
    """
    Correct categorical plotting
    """

    labels = list(results.keys())
    times = [results[k]["time"] for k in labels]

    plot_bar(
        labels=labels,
        values=times,
        title=title,
        xlabel="Solver",
        ylabel="Time (seconds)"
    )


# ============================================================
# 8. Main Runner
# ============================================================

def run_all_solver_benchmarks():
    print("=== SOLVER BENCHMARKS ===")

    # ---- SPD ----
    print("\nSPD Matrix Benchmark")
    spd_results = run_spd_benchmark()
    print(spd_results)
    plot_solver_comparison(spd_results, "SPD Solver Comparison")

    # ---- General ----
    print("\nGeneral Matrix Benchmark")
    gen_results = run_general_benchmark()
    print(gen_results)
    plot_solver_comparison(gen_results, "General Solver Comparison")

    # ---- Convergence ----
    print("\nConvergence (CG)")

    A = generate_spd_matrix(300, 0.01)
    x_true = generate_sparse_vector(300, 0.5)
    b = spmv(A, x_true)

    iters, residuals = track_convergence(conjugate_gradient_solver, A, b)
    plot_convergence(iters, residuals, title="CG Convergence")

    # ---- Scaling ----
    sizes = [200, 400, 800]

    scaling_results = run_scaling_benchmark(sizes)
    plot_runtime_scaling(sizes, scaling_results, title="Solver Scaling")


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    run_all_solver_benchmarks()