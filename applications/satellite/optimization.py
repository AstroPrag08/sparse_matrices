# applications/satellite/optimization.py

from formats.conversions import to_csr
from formats.coo import COO
from applications.satellite.coverage import compute_coverage
from applications.satellite.overlap import compute_weighted_overlap
from solvers.iterative.conjugate_gradient import conjugate_gradient_solver


# -----------------------------
# Build Optimization System (Sparse)
# -----------------------------

def build_system(V, target_priority, overlap_weight=1.0):
    """
    Construct sparse system Ax = b

    A = I + λ * overlap
    b = coverage

    Returns:
        A (CSR), b (vector)
    """

    # Coverage vector (benefit)
    b = compute_coverage(V, target_priority)

    # Overlap matrix (dense small matrix)
    overlap = compute_weighted_overlap(V, target_priority)

    n = len(overlap)

    # Build sparse matrix directly using COO
    coo = COO(n, n)

    for i in range(n):
        for j in range(n):
            val = overlap_weight * overlap[i][j]

            if i == j:
                val += 1.0  # add identity

            # Only store non-zero values
            if val != 0.0:
                coo.add_entry(i, j, val)

    A = coo.to_csr()

    return A, b


# -----------------------------
# Solve Optimization Problem
# -----------------------------

def optimize_satellite_weights(V, target_priority,
                              overlap_weight=1.0,
                              tol=1e-8,
                              max_iter=1000,
                              x0=None):
    """
    Solve:
        (I + λ overlap) x = coverage

    Uses Conjugate Gradient (requires SPD matrix)

    Returns:
        x : optimal weights
    """

    A, b = build_system(V, target_priority, overlap_weight)

    # Solve using CG (A is symmetric + diagonally dominant → suitable)
    x, _ = conjugate_gradient_solver(
        A,
        b,
        tol=tol,
        max_iter=max_iter,
        x0=x0
    )

    return x


# -----------------------------
# Greedy Selection
# -----------------------------

def select_top_k(x, k):
    """
    Select top-k satellites based on weights
    """

    indexed = list(enumerate(x))
    indexed.sort(key=lambda item: item[1], reverse=True)

    return [idx for idx, _ in indexed[:k]]


# -----------------------------
# Full Optimization Pipeline
# -----------------------------

def run_optimization(V, target_priority,
                     k=None,
                     overlap_weight=1.0,
                     tol=1e-8,
                     max_iter=1000):
    """
    Full pipeline:
        1. Solve optimization system
        2. Optional top-k selection
    """

    x = optimize_satellite_weights(
        V,
        target_priority,
        overlap_weight,
        tol=tol,
        max_iter=max_iter
    )

    if k is not None:
        selected = select_top_k(x, k)
        return x, selected

    return x, None


# -----------------------------
# Normalize Weights
# -----------------------------

def normalize_weights(x):
    """
    Normalize weights so sum = 1
    """

    total = sum(x)

    if total == 0:
        return x

    return [xi / total for xi in x]