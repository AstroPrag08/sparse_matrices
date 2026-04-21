# operations/spmm.py

from formats.csr import CSR
from formats.conversions import to_csr


def spmm_csr(A, B):
    """
    Sparse Matrix-Matrix Multiplication (CSR × CSR)

    Computes:
        C = A * B

    Parameters:
        A, B : sparse matrices (converted to CSR internally)

    Returns:
        CSR matrix C
    """

    # Ensure CSR format
    A = to_csr(A)
    B = to_csr(B)

    # Dimension check
    if A.cols != B.rows:
        raise ValueError("Matrix dimensions do not match for multiplication")

    rows = A.rows
    cols = B.cols

    values = []
    col_index = []
    row_ptr = [0]

    # Process each row of A
    for i in range(rows):

        row_result = {}  # accumulator: column -> value

        a_start = A.row_ptr[i]
        a_end = A.row_ptr[i + 1]

        # For each non-zero in row i of A
        for a_pos in range(a_start, a_end):
            k = A.col_index[a_pos]
            a_val = A.values[a_pos]

            # Traverse row k of B (CSR access)
            b_start = B.row_ptr[k]
            b_end = B.row_ptr[k + 1]

            for b_pos in range(b_start, b_end):
                j = B.col_index[b_pos]
                b_val = B.values[b_pos]

                # Accumulate
                if j in row_result:
                    row_result[j] += a_val * b_val
                else:
                    row_result[j] = a_val * b_val

        # Store row in sorted column order
        if row_result:
            cols_sorted = sorted(row_result.keys())

            for j in cols_sorted:
                val = row_result[j]
                if val != 0:
                    values.append(val)
                    col_index.append(j)

        row_ptr.append(len(values))

    return CSR(rows, cols, values, col_index, row_ptr)