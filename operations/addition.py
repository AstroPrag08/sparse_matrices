# operations/addition.py

from formats.csr import CSR


def add_csr(A, B):
    """
    Add two CSR matrices: C = A + B

    Returns CSR matrix
    """

    # dimension check
    if A.rows != B.rows or A.cols != B.cols:
        raise ValueError("Matrix dimensions must match")

    rows = A.rows
    cols = A.cols

    values = []
    col_index = []
    row_ptr = [0]

    # process each row
    for i in range(rows):

        a_start = A.row_ptr[i]
        a_end = A.row_ptr[i + 1]

        b_start = B.row_ptr[i]
        b_end = B.row_ptr[i + 1]

        p = a_start
        q = b_start

        # merge rows
        while p < a_end and q < b_end:

            col_a = A.col_index[p]
            col_b = B.col_index[q]

            if col_a == col_b:
                val = A.values[p] + B.values[q]

                if val != 0:
                    values.append(val)
                    col_index.append(col_a)

                p += 1
                q += 1

            elif col_a < col_b:
                values.append(A.values[p])
                col_index.append(col_a)
                p += 1

            else:
                values.append(B.values[q])
                col_index.append(col_b)
                q += 1

        # remaining entries from A
        while p < a_end:
            values.append(A.values[p])
            col_index.append(A.col_index[p])
            p += 1

        # remaining entries from B
        while q < b_end:
            values.append(B.values[q])
            col_index.append(B.col_index[q])
            q += 1

        row_ptr.append(len(values))

    return CSR(rows, cols, values, col_index, row_ptr)