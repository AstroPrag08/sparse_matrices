# operations/spmv.py

def spmv_csr(A, x):
    """
    Sparse Matrix-Vector Multiplication using CSR format

    A : CSR matrix
    x : dense vector

    returns y = A * x
    """

    # dimension check
    if len(x) != A.cols:
        raise ValueError("Dimension mismatch")

    y = [0] * A.rows

    # iterate over rows
    for i in range(A.rows):
        start = A.row_ptr[i]
        end = A.row_ptr[i + 1]

        total = 0

        # iterate over non-zero elements in row i
        for k in range(start, end):
            val = A.values[k]
            j = A.col_index[k]

            total += val * x[j]

        y[i] = total

    return y