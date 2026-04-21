import math
from formats.conversions import to_csr
from formats.coo import COO
from operations.transpose import transpose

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
        for k in range(A.row_ptr[i], A.row_ptr[i + 1]):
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
            if abs(val) > 1e-12:
                coo.add_entry(i, j, val)

    return coo.to_csr()


# -----------------------------
# Cholesky Decomposition
# -----------------------------

def cholesky_decomposition(A):
    """
    Compute Cholesky factorization:
        A = L L^T

    Assumes A is symmetric positive definite (SPD)
    """

    A = to_csr(A)
    n = A.rows

    A_dict = csr_to_dict(A)

    # Lower triangular matrix (row-wise dict)
    L = [{} for _ in range(n)]

    for k in range(n):

        # ---- Diagonal ----
        sum_diag = 0.0
        for j in range(k):
            val = L[k].get(j, 0.0)
            sum_diag += val * val

        a_kk = A_dict[k].get(k, 0.0)
        diag_val = a_kk - sum_diag

        if diag_val <= 0:
            raise ValueError("Matrix is not positive definite")

        L[k][k] = math.sqrt(diag_val)

        # ---- Column below diagonal ----
        for i in range(k + 1, n):

            a_ik = A_dict[i].get(k, 0.0)

            sum_val = 0.0
            for j in range(k):
                lij = L[i].get(j, 0.0)
                lkj = L[k].get(j, 0.0)
                sum_val += lij * lkj

            val = (a_ik - sum_val) / L[k][k]

            if abs(val) > 1e-12:
                L[i][k] = val

    return dict_to_csr(L, n, n)


# -----------------------------
# Forward Substitution: Ly = b
# -----------------------------

def forward_substitution(L, b):
    L = to_csr(L)
    n = L.rows

    y = [0.0] * n

    for i in range(n):
        sum_val = 0.0
        diag = 0.0

        for k in range(L.row_ptr[i], L.row_ptr[i + 1]):
            j = L.col_index[k]
            val = L.values[k]

            if j < i:
                sum_val += val * y[j]
            elif j == i:
                diag = val

        if diag == 0:
            raise ValueError("Zero diagonal in L")

        y[i] = (b[i] - sum_val) / diag

    return y


# -----------------------------
# Backward Substitution: L^T x = y
# -----------------------------

def backward_substitution_transpose(L, y):
    """
    Solve L^T x = y using L directly
    """
    L = to_csr(L)
    n = L.rows

    x = [0.0] * n

    for i in range(n - 1, -1, -1):
        sum_val = 0.0
        diag = 0.0

        # Instead of looking at row i,
        # we must look at ALL rows j > i where L[j][i] exists
        for j in range(i + 1, n):
            # scan row j to find column i
            for k in range(L.row_ptr[j], L.row_ptr[j + 1]):
                if L.col_index[k] == i:
                    sum_val += L.values[k] * x[j]
                elif L.col_index[k] > i:
                    break

        # get diagonal
        for k in range(L.row_ptr[i], L.row_ptr[i + 1]):
            if L.col_index[k] == i:
                diag = L.values[k]
                break

        if diag == 0:
            raise ValueError("Zero diagonal in L^T")

        x[i] = (y[i] - sum_val) / diag

    return x


# -----------------------------
# Solve Ax = b
# -----------------------------

def solve_cholesky(A, b):
    L = cholesky_decomposition(A)
    y = forward_substitution(L, b)
    x = backward_substitution_transpose(L, y)
    return x