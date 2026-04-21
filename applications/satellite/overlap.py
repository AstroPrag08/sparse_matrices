# applications/satellite/overlap.py

from formats.conversions import to_csr, to_csc


# -----------------------------
# Basic Overlap (Unweighted)
# -----------------------------

def compute_overlap(V):
    """
    Compute overlap matrix between satellites

    Overlap[i][j] = number of common targets seen by satellites i and j

    Equivalent to:
        V * V^T

    Parameters:
        V : visibility matrix (any format → CSR)

    Returns:
        overlap : dense matrix (num_sats x num_sats)
    """

    V = to_csr(V)
    Vt = V.to_csc()

    num_sats = V.rows

    # Initialize dense result (small dimension typically)
    overlap = [[0.0 for _ in range(num_sats)] for _ in range(num_sats)]

    for i in range(num_sats):
        row_start = V.row_ptr[i]
        row_end = V.row_ptr[i + 1]

        for k in range(row_start, row_end):
            target = V.col_index[k]

            # Find all satellites that see this target
            col_start = Vt.col_ptr[target]
            col_end = Vt.col_ptr[target + 1]

            for t in range(col_start, col_end):
                j = Vt.row_index[t]

                overlap[i][j] += 1.0

    return overlap


# -----------------------------
# Weighted Overlap
# -----------------------------

def compute_weighted_overlap(V, target_weights):
    """
    Compute weighted overlap:

        Overlap = V * W * V^T

    where W is diagonal matrix of target weights

    Parameters:
        V               : visibility matrix
        target_weights  : vector of size num_targets

    Returns:
        overlap matrix
    """

    V = to_csr(V)
    Vt = V.to_csc()

    num_sats = V.rows
    num_targets = V.cols

    if len(target_weights) != num_targets:
        raise ValueError("Target weight size mismatch")

    overlap = [[0.0 for _ in range(num_sats)] for _ in range(num_sats)]

    for i in range(num_sats):
        row_start = V.row_ptr[i]
        row_end = V.row_ptr[i + 1]

        for k in range(row_start, row_end):
            target = V.col_index[k]
            weight = target_weights[target]

            # Traverse V^T column
            col_start = Vt.col_ptr[target]
            col_end = Vt.col_ptr[target + 1]

            for t in range(col_start, col_end):
                j = Vt.row_index[t]

                overlap[i][j] += weight

    return overlap


# -----------------------------
# Self-overlap removal
# -----------------------------

def remove_self_overlap(overlap):
    """
    Set diagonal to zero (ignore self-overlap)
    """

    n = len(overlap)

    for i in range(n):
        overlap[i][i] = 0.0

    return overlap


# -----------------------------
# Overlap score per satellite
# -----------------------------

def overlap_score(overlap):
    """
    Compute total redundancy per satellite

    score[i] = sum_j overlap[i][j]
    """

    n = len(overlap)
    score = [0.0] * n

    for i in range(n):
        score[i] = sum(overlap[i])

    return score


# -----------------------------
# Normalize overlap
# -----------------------------

def normalize_overlap(overlap):
    """
    Normalize overlap matrix by maximum value
    """

    max_val = max(max(row) for row in overlap) if overlap else 0

    if max_val == 0:
        return overlap

    return [
        [val / max_val for val in row]
        for row in overlap
    ]