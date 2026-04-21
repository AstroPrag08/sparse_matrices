# utils/generators.py

import random
from formats.coo import COO
from formats.conversions import to_coo


# ============================================================
# Helper
# ============================================================

def _set_seed(seed):
    if seed is not None:
        random.seed(seed)


# ============================================================
# 1. Random Sparse Matrix
# ============================================================

def generate_random_sparse(m, n, density=0.01, value_range=(1.0, 10.0), seed=None):
    """
    Generate a random sparse matrix (COO → CSR)
    """

    _set_seed(seed)

    nnz = max(1, int(m * n * density))  # ensure at least 1 entry
    coo = COO(m, n)

    seen = set()

    while len(seen) < nnz:
        i = random.randint(0, m - 1)
        j = random.randint(0, n - 1)

        if (i, j) in seen:
            continue

        seen.add((i, j))
        val = random.uniform(*value_range)
        coo.add_entry(i, j, val)

    return coo.to_csr()


# ============================================================
# 2. Diagonally Dominant Matrix
# ============================================================

def generate_diagonally_dominant(n, density=0.01, seed=None):
    """
    Strictly diagonally dominant matrix
    (guarantees convergence for Jacobi / Gauss-Seidel)
    """

    _set_seed(seed)

    coo = COO(n, n)

    for i in range(n):
        row_sum = 0.0

        for j in range(n):
            if i == j:
                continue

            if random.random() < density:
                val = random.uniform(-1.0, 1.0)
                coo.add_entry(i, j, val)
                row_sum += abs(val)

        # enforce strict dominance
        diag_val = row_sum + random.uniform(1.0, 5.0)
        coo.add_entry(i, i, diag_val)

    return coo.to_csr()


# ============================================================
# 3. Symmetric Positive Definite Matrix
# ============================================================

def generate_spd_matrix(n, density=0.01, seed=None):
    """
    Generate symmetric positive definite matrix.

    Construction:
        A = M * M^T + alpha * I

    Guarantees:
        - symmetric
        - positive definite
    """

    _set_seed(seed)

    # Step 1: Generate random sparse M
    M = generate_random_sparse(n, n, density, seed=seed)

    # Convert to COO for easier access
    M_coo = to_coo(M)

    # Build row dictionary: row -> {col: value}
    rows = {i: {} for i in range(n)}

    for k in range(len(M_coo.values)):
        i = M_coo.row_index[k]
        j = M_coo.col_index[k]
        val = M_coo.values[k]

        rows[i][j] = rows[i].get(j, 0.0) + val

    # Step 2: Compute A = M * M^T (FULL, not partial)
    coo = COO(n, n)

    for i in range(n):
        for j in range(i, n):  # exploit symmetry
            val = 0.0

            row_i = rows[i]
            row_j = rows[j]

            # intersection of columns
            common = set(row_i.keys()) & set(row_j.keys())

            for k in common:
                val += row_i[k] * row_j[k]

            if val != 0.0:
                coo.add_entry(i, j, val)
                if i != j:
                    coo.add_entry(j, i, val)  # enforce symmetry

    # Step 3: Add alpha * I to ensure positive definiteness
    for i in range(n):
        coo.add_entry(i, i, random.uniform(1.0, 5.0))

    return coo.to_csr()


# ============================================================
# 4. Banded Matrix (DIA-friendly)
# ============================================================

def generate_banded_matrix(n, bandwidth=2, seed=None):
    """
    Generate banded matrix (good for DIA format)
    """

    _set_seed(seed)

    coo = COO(n, n)

    for i in range(n):
        for k in range(-bandwidth, bandwidth + 1):
            j = i + k

            if 0 <= j < n:
                val = random.uniform(1.0, 10.0)
                coo.add_entry(i, j, val)

    return coo.to_csr()


# ============================================================
# 5. Sparse Vector
# ============================================================

def generate_sparse_vector(n, density=0.01, value_range=(1.0, 10.0), seed=None):
    """
    Generate sparse vector (dense representation)
    """

    _set_seed(seed)

    vec = [0.0] * n

    nnz = max(1, int(n * density))
    indices = random.sample(range(n), min(nnz, n))

    for i in indices:
        vec[i] = random.uniform(*value_range)

    return vec


# ============================================================
# 6. Random Graph (Adjacency Matrix)
# ============================================================

def generate_random_graph(n, edge_prob=0.01, weighted=False, seed=None):
    """
    Generate sparse adjacency matrix (CSR)
    """

    _set_seed(seed)

    coo = COO(n, n)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue

            if random.random() < edge_prob:
                val = random.uniform(1.0, 10.0) if weighted else 1.0
                coo.add_entry(i, j, val)

    return coo.to_csr()


# ============================================================
# 7. Identity Matrix
# ============================================================

def generate_identity(n):
    """
    Generate identity matrix (CSR)
    """

    coo = COO(n, n)

    for i in range(n):
        coo.add_entry(i, i, 1.0)

    return coo.to_csr()


# ============================================================
# 8. Zero Matrix
# ============================================================

def generate_zero(m, n):
    """
    Generate empty sparse matrix
    """

    return COO(m, n).to_csr()