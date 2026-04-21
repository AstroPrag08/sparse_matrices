# solvers/direct/lu.py

from formats.conversions import to_csr
from formats.coo import COO


# -----------------------------
# Helpers
# -----------------------------

def csr_to_dict(A):
    """
    Convert CSR → list of row dictionaries
    """
    rows = A.rows
    data = []

    for i in range(rows):
        row = {}
        start = A.row_ptr[i]
        end = A.row_ptr[i + 1]

        for k in range(start, end):
            j = A.col_index[k]
            row[j] = A.values[k]

        data.append(row)

    return data


def dict_to_csr(data, rows, cols):
    """
    Convert list-of-dicts → CSR
    """
    coo = COO(rows, cols)

    for i in range(rows):
        for j, val in data[i].items():
            if val != 0:
                coo.add_entry(i, j, val)

    return coo.to_csr()


# -----------------------------
# LU Decomposition (No Pivoting)
# -----------------------------

def lu_decomposition(A):
    """
    Compute LU decomposition using Gaussian elimination (no pivoting)

    A = L * U

    Returns:
        L (CSR), U (CSR)
    """

    A = to_csr(A)
    n = A.rows

    # Work on mutable structure
    A_dict = csr_to_dict(A)

    # Initialize L and U
    L = [{} for _ in range(n)]
    U = [{} for _ in range(n)]

    for i in range(n):
        L[i][i] = 1.0  # unit diagonal

    # Gaussian elimination
    for k in range(n):

        # ---- Pivot (diagonal element) ----
        pivot = A_dict[k].get(k, 0.0)
        if pivot == 0:
            raise ValueError("Zero pivot encountered (no pivoting implemented)")

        # ---- Construct U row k ----
        for j, val in A_dict[k].items():
            U[k][j] = val

        # ---- Eliminate below pivot ----
        for i in range(k + 1, n):

            a_ik = A_dict[i].get(k, 0.0)
            if a_ik == 0:
                continue

            # Compute multiplier
            lik = a_ik / pivot
            L[i][k] = lik

            # Update row i
            for j, u_kj in U[k].items():
                if j in A_dict[i]:
                    A_dict[i][j] -= lik * u_kj
                else:
                    A_dict[i][j] = -lik * u_kj

                # Remove exact zeros to maintain sparsity
                if A_dict[i][j] == 0:
                    del A_dict[i][j]

            # Remove eliminated entry
            if k in A_dict[i]:
                del A_dict[i][k]

    return dict_to_csr(L, n, n), dict_to_csr(U, n, n)


# -----------------------------
# Forward Substitution: Ly = b
# -----------------------------

def forward_substitution(L, b):
    """
    Solve Ly = b where L is unit lower triangular
    """
    L = to_csr(L)
    n = L.rows

    y = [0.0] * n

    for i in range(n):
        start = L.row_ptr[i]
        end = L.row_ptr[i + 1]

        sum_val = 0.0

        for k in range(start, end):
            j = L.col_index[k]
            val = L.values[k]

            if j < i:
                sum_val += val * y[j]

        # diagonal is 1
        y[i] = b[i] - sum_val

    return y


# -----------------------------
# Backward Substitution: Ux = y
# -----------------------------

def backward_substitution(U, y):
    """
    Solve Ux = y where U is upper triangular
    """
    U = to_csr(U)
    n = U.rows

    x = [0.0] * n

    for i in range(n - 1, -1, -1):
        start = U.row_ptr[i]
        end = U.row_ptr[i + 1]

        sum_val = 0.0
        diag = 0.0

        for k in range(start, end):
            j = U.col_index[k]
            val = U.values[k]

            if j == i:
                diag = val
            elif j > i:
                sum_val += val * x[j]

        if diag == 0:
            raise ValueError("Zero diagonal in U")

        x[i] = (y[i] - sum_val) / diag

    return x


# -----------------------------
# Solve Ax = b using LU
# -----------------------------

def solve_lu(A, b):
    """
    Solve Ax = b using LU decomposition
    """

    L, U = lu_decomposition(A)

    # Step 1: Ly = b
    y = forward_substitution(L, b)

    # Step 2: Ux = y
    x = backward_substitution(U, y)

    return x