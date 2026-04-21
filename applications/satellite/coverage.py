# applications/satellite/coverage.py

from formats.conversions import to_csr
from operations.spmv import spmv_csr


def compute_coverage(V, target_priority):
    """
    Compute coverage score for each satellite

    Coverage = V * target_priority

    Parameters:
        V                : visibility matrix (any format → CSR)
                           shape = (num_sats, num_targets)
        target_priority  : vector of size num_targets

    Returns:
        coverage         : vector of size num_sats
    """

    V = to_csr(V)

    num_sats = V.rows
    num_targets = V.cols

    if len(target_priority) != num_targets:
        raise ValueError("Target priority vector size mismatch")

    # Sparse matrix-vector multiplication
    coverage = spmv_csr(V, target_priority)

    return coverage


# -----------------------------
# Normalized Coverage
# -----------------------------

def compute_normalized_coverage(V, target_priority):
    """
    Compute normalized coverage per satellite

    Normalization:
        coverage_i / total_possible_priority

    Useful for comparing satellites fairly
    """

    coverage = compute_coverage(V, target_priority)

    total_priority = sum(target_priority)

    if total_priority == 0:
        return coverage

    return [c / total_priority for c in coverage]


# -----------------------------
# Target-side Coverage
# -----------------------------

def compute_target_coverage(V, sat_weights=None):
    """
    Compute how many satellites cover each target

    Equivalent to:
        V^T * sat_weights

    Parameters:
        V            : visibility matrix
        sat_weights  : optional weights per satellite

    Returns:
        target_cov   : coverage per target
    """

    V = to_csr(V)

    num_sats = V.rows
    num_targets = V.cols

    if sat_weights is None:
        sat_weights = [1.0] * num_sats
    else:
        if len(sat_weights) != num_sats:
            raise ValueError("Satellite weight size mismatch")

    # Compute transpose via CSC
    Vt = V.to_csc()

    # Now SpMV on transposed structure
    target_cov = [0.0] * num_targets

    for j in range(num_targets):
        start = Vt.col_ptr[j]
        end = Vt.col_ptr[j + 1]

        for k in range(start, end):
            i = Vt.row_index[k]
            val = Vt.values[k]

            target_cov[j] += val * sat_weights[i]

    return target_cov


# -----------------------------
# Coverage Statistics
# -----------------------------

def coverage_stats(coverage):
    """
    Compute summary statistics for coverage

    Returns:
        dict with min, max, avg
    """

    if not coverage:
        return {"min": 0, "max": 0, "avg": 0}

    total = sum(coverage)
    n = len(coverage)

    return {
        "min": min(coverage),
        "max": max(coverage),
        "avg": total / n
    }