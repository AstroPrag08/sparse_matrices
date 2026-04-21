# operations/transpose.py

from formats.csr import CSR
from formats.csc import CSC
from formats.conversions import to_csr, to_csc


# ---------------------------------
# CSR → CSC (Transpose)
# ---------------------------------

def transpose_csr(A):
    """
    Compute transpose of CSR matrix
    Returns CSC matrix representing A^T
    """

    rows = A.rows
    cols = A.cols
    nnz = len(A.values)

    # Step 1: count entries per column
    col_count = [0] * cols
    for k in range(nnz):
        col = A.col_index[k]
        col_count[col] += 1

    # Step 2: prefix sum → col_ptr
    col_ptr = [0] * (cols + 1)
    for i in range(1, cols + 1):
        col_ptr[i] = col_ptr[i - 1] + col_count[i - 1]

    # Step 3: allocate arrays
    values = [0] * nnz
    row_index = [0] * nnz

    temp = col_ptr.copy()

    # Step 4: fill CSC (transpose)
    for i in range(rows):
        start = A.row_ptr[i]
        end = A.row_ptr[i + 1]

        for k in range(start, end):
            j = A.col_index[k]
            dest = temp[j]

            values[dest] = A.values[k]
            row_index[dest] = i

            temp[j] += 1

    return CSC(cols, rows, values, row_index, col_ptr)


# ---------------------------------
# CSC → CSR (Transpose)
# ---------------------------------

def transpose_csc(A):
    """
    Compute transpose of CSC matrix
    Returns CSR matrix representing A^T
    """

    rows = A.rows
    cols = A.cols
    nnz = len(A.values)

    # Step 1: count entries per row
    row_count = [0] * rows
    for k in range(nnz):
        row = A.row_index[k]
        row_count[row] += 1

    # Step 2: prefix sum → row_ptr
    row_ptr = [0] * (rows + 1)
    for i in range(1, rows + 1):
        row_ptr[i] = row_ptr[i - 1] + row_count[i - 1]

    # Step 3: allocate arrays
    values = [0] * nnz
    col_index = [0] * nnz

    temp = row_ptr.copy()

    # Step 4: fill CSR (transpose)
    for j in range(cols):
        start = A.col_ptr[j]
        end = A.col_ptr[j + 1]

        for k in range(start, end):
            i = A.row_index[k]
            dest = temp[i]

            values[dest] = A.values[k]
            col_index[dest] = j

            temp[i] += 1

    return CSR(cols, rows, values, col_index, row_ptr)


# ---------------------------------
# Generic transpose
# ---------------------------------

def transpose(matrix):
    """
    Compute transpose of any supported matrix format
    Returns either CSR or CSC depending on input
    """

    if isinstance(matrix, CSR):
        return transpose_csr(matrix)

    if isinstance(matrix, CSC):
        return transpose_csc(matrix)

    # fallback: convert to CSR then transpose
    csr = to_csr(matrix)
    return transpose_csr(csr)