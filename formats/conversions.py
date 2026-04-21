from formats.coo import COO
from formats.csr import CSR
from formats.csc import CSC
from formats.dok import DOK
from formats.lil import LIL
from formats.dia import DIA
from formats.ell import ELL

# ---------------------------------
# GENERIC CONVERSIONS
# ---------------------------------

def to_coo(matrix):
    if isinstance(matrix, COO):
        return matrix

    if isinstance(matrix, DOK):
        return matrix.to_coo()

    if isinstance(matrix, LIL):
        return matrix.to_coo()

    if isinstance(matrix, DIA):
        return matrix.to_coo()

    if isinstance(matrix, ELL):
        return matrix.to_coo()

    if isinstance(matrix, CSR):
        return csr_to_coo(matrix)

    if isinstance(matrix, CSC):
        return csc_to_coo(matrix)

    raise ValueError("Unsupported format")


def to_csr(matrix):
    if isinstance(matrix, CSR):
        return matrix
    return to_coo(matrix).to_csr()


def to_csc(matrix):
    if isinstance(matrix, CSC):
        return matrix
    return csr_to_csc(to_csr(matrix))


# ---------------------------------
# CSR / CSC CONVERSIONS
# ---------------------------------

def csr_to_csc(A):
    rows, cols = A.rows, A.cols
    nnz = len(A.values)

    col_count = [0] * cols
    for col in A.col_index:
        col_count[col] += 1

    col_ptr = [0] * (cols + 1)
    for i in range(1, cols + 1):
        col_ptr[i] = col_ptr[i - 1] + col_count[i - 1]

    values = [0] * nnz
    row_index = [0] * nnz
    temp = col_ptr.copy()

    for i in range(rows):
        for k in range(A.row_ptr[i], A.row_ptr[i + 1]):
            col = A.col_index[k]
            dest = temp[col]

            values[dest] = A.values[k]
            row_index[dest] = i

            temp[col] += 1

    return CSC(rows, cols, values, row_index, col_ptr)


def csc_to_csr(A):
    rows, cols = A.rows, A.cols
    nnz = len(A.values)

    row_count = [0] * rows
    for row in A.row_index:
        row_count[row] += 1

    row_ptr = [0] * (rows + 1)
    for i in range(1, rows + 1):
        row_ptr[i] = row_ptr[i - 1] + row_count[i - 1]

    values = [0] * nnz
    col_index = [0] * nnz
    temp = row_ptr.copy()

    for j in range(cols):
        for k in range(A.col_ptr[j], A.col_ptr[j + 1]):
            row = A.row_index[k]
            dest = temp[row]

            values[dest] = A.values[k]
            col_index[dest] = j

            temp[row] += 1

    return CSR(rows, cols, values, col_index, row_ptr)


# ---------------------------------
# COO CONVERSIONS
# ---------------------------------

def csr_to_coo(A):
    coo = COO(A.rows, A.cols)

    for i in range(A.rows):
        for k in range(A.row_ptr[i], A.row_ptr[i + 1]):
            coo.add_entry(i, A.col_index[k], A.values[k])

    return coo


def csc_to_coo(A):
    coo = COO(A.rows, A.cols)

    for j in range(A.cols):
        for k in range(A.col_ptr[j], A.col_ptr[j + 1]):
            coo.add_entry(A.row_index[k], j, A.values[k])

    return coo


# ---------------------------------
# CSR → OTHER FORMATS
# ---------------------------------

def csr_to_dok(A):
    dok = DOK(A.rows, A.cols)

    for i in range(A.rows):
        for k in range(A.row_ptr[i], A.row_ptr[i + 1]):
            dok.set(i, A.col_index[k], A.values[k])

    return dok


def csr_to_lil(A):
    lil = LIL(A.rows, A.cols)

    for i in range(A.rows):
        for k in range(A.row_ptr[i], A.row_ptr[i + 1]):
            lil.set(i, A.col_index[k], A.values[k])

    return lil


def csr_to_dia(A):
    dia = DIA(A.rows, A.cols)

    for i in range(A.rows):
        for k in range(A.row_ptr[i], A.row_ptr[i + 1]):
            j = A.col_index[k]
            val = A.values[k]

            try:
                dia.set(i, j, val)
            except ValueError:
                # Skip entries that cannot be represented
                continue

    return dia


def csr_to_ell(A):
    ell = ELL(A.rows, A.cols)

    # First pass: determine max nnz per row
    max_nnz = 0
    for i in range(A.rows):
        row_len = A.row_ptr[i + 1] - A.row_ptr[i]
        max_nnz = max(max_nnz, row_len)

    # Expand ELL to required width
    for _ in range(max_nnz):
        ell._expand()

    # Fill data
    for i in range(A.rows):
        start = A.row_ptr[i]
        end = A.row_ptr[i + 1]

        for idx, k in enumerate(range(start, end)):
            ell.data[i][idx] = A.values[k]
            ell.indices[i][idx] = A.col_index[k]

    return ell