# solvers/direct/fill_in.py

from formats.conversions import to_csr
from solvers.direct.lu import lu_decomposition


# -----------------------------
# Count non-zeros
# -----------------------------

def count_nnz(A):
    A = to_csr(A)
    return len(A.values)


# -----------------------------
# Compute fill-in
# -----------------------------

def compute_fill_in(A):
    """
    Compute fill-in introduced by LU decomposition

    fill-in = nnz(L) + nnz(U) - nnz(A)
    """

    A = to_csr(A)

    nnz_A = count_nnz(A)

    L, U = lu_decomposition(A)

    nnz_L = count_nnz(L)
    nnz_U = count_nnz(U)

    fill_in = nnz_L + nnz_U - nnz_A

    return fill_in, nnz_A, nnz_L, nnz_U


# -----------------------------
# Degree of each row
# -----------------------------

def compute_row_degrees(A):
    """
    Degree = number of non-zeros in each row
    """
    A = to_csr(A)

    degrees = []

    for i in range(A.rows):
        start = A.row_ptr[i]
        end = A.row_ptr[i + 1]

        degrees.append(end - start)

    return degrees


# -----------------------------
# Simple reordering (degree-based)
# -----------------------------

def reorder_by_degree(A):
    """
    Reorder matrix rows/columns by increasing degree

    This is a simple approximation of minimum degree ordering
    """

    A = to_csr(A)
    n = A.rows

    degrees = compute_row_degrees(A)

    # Create permutation: sort indices by degree
    perm = list(range(n))
    perm.sort(key=lambda x: degrees[x])

    return apply_permutation(A, perm)


# -----------------------------
# Apply permutation
# -----------------------------

def apply_permutation(A, perm):
    """
    Apply symmetric permutation P A P^T
    """
    from formats.coo import COO

    A = to_csr(A)
    n = A.rows

    coo = COO(n, n)

    for i in range(n):
        start = A.row_ptr[i]
        end = A.row_ptr[i + 1]

        for k in range(start, end):
            j = A.col_index[k]
            val = A.values[k]

            new_i = perm[i]
            new_j = perm[j]

            coo.add_entry(new_i, new_j, val)

    return coo.to_csr()


# -----------------------------
# Compare fill-in before/after reordering
# -----------------------------

def analyze_fill_in(A):
    """
    Compare fill-in before and after reordering
    """

    # Original
    fill_orig, nnz_A, nnz_L, nnz_U = compute_fill_in(A)

    # Reordered
    A_reordered = reorder_by_degree(A)
    fill_reordered, _, _, _ = compute_fill_in(A_reordered)

    return {
        "original_fill_in": fill_orig,
        "reordered_fill_in": fill_reordered,
        "nnz_original": nnz_A,
        "nnz_L": nnz_L,
        "nnz_U": nnz_U
    }