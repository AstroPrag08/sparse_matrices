# utils/metrics.py

import time
import sys


# ============================================================
# 1. Timing Utilities
# ============================================================

def time_function(func, *args, repeat=1, **kwargs):
    """
    Measure execution time (average over runs)
    """
    total_time = 0.0
    result = None

    for _ in range(repeat):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        total_time += (end - start)

    return result, total_time / repeat


def time_once(func, *args, **kwargs):
    """
    Measure execution time for a single run
    """
    start = time.perf_counter()
    result = func(*args, **kwargs)
    end = time.perf_counter()

    return result, (end - start)


# ============================================================
# 2. Strict Format Detection (FIXED)
# ============================================================

def _is_coo(matrix):
    return hasattr(matrix, "row_index") and hasattr(matrix, "col_index")


def _is_csr(matrix):
    return hasattr(matrix, "row_ptr") and hasattr(matrix, "col_index")


def _is_csc(matrix):
    return hasattr(matrix, "col_ptr") and hasattr(matrix, "row_index")


def _is_dok(matrix):
    return hasattr(matrix, "data") and isinstance(matrix.data, dict)


def _is_dia(matrix):
    # IMPORTANT: check DIA BEFORE LIL
    return hasattr(matrix, "offsets") and hasattr(matrix, "data")


def _is_ell(matrix):
    return hasattr(matrix, "indices") and hasattr(matrix, "data")


def _is_lil(matrix):
    """
    LIL is list of rows, each row is list of (col, val)
    This avoids collision with DIA (which is list of numbers)
    """
    if not (hasattr(matrix, "data") and isinstance(matrix.data, list)):
        return False

    if len(matrix.data) == 0:
        return True

    first_row = matrix.data[0]

    if not isinstance(first_row, list):
        return False

    if len(first_row) == 0:
        return True

    return isinstance(first_row[0], tuple)


# ============================================================
# 3. Memory Estimation
# ============================================================

def _deep_size_list(lst):
    size = sys.getsizeof(lst)
    for item in lst:
        size += sys.getsizeof(item)
    return size


def _deep_size_nested(lst):
    size = sys.getsizeof(lst)
    for sub in lst:
        size += sys.getsizeof(sub)
        if isinstance(sub, list):
            for item in sub:
                size += sys.getsizeof(item)
    return size


def estimate_memory(matrix):
    """
    Estimate memory usage (bytes)
    """

    if matrix is None:
        return 0

    total = sys.getsizeof(matrix)

    # ---- ORDER MATTERS ----

    # COO
    if _is_coo(matrix):
        total += _deep_size_list(matrix.values)
        total += _deep_size_list(matrix.row_index)
        total += _deep_size_list(matrix.col_index)
        return total

    # CSR
    if _is_csr(matrix):
        total += _deep_size_list(matrix.values)
        total += _deep_size_list(matrix.col_index)
        total += _deep_size_list(matrix.row_ptr)
        return total

    # CSC
    if _is_csc(matrix):
        total += _deep_size_list(matrix.values)
        total += _deep_size_list(matrix.row_index)
        total += _deep_size_list(matrix.col_ptr)
        return total

    # DOK
    if _is_dok(matrix):
        total += sys.getsizeof(matrix.data)
        for k, v in matrix.data.items():
            total += sys.getsizeof(k) + sys.getsizeof(v)
        return total

    # DIA (must come before LIL)
    if _is_dia(matrix):
        total += _deep_size_list(matrix.offsets)
        total += _deep_size_nested(matrix.data)
        return total

    # ELL
    if _is_ell(matrix):
        total += _deep_size_nested(matrix.data)
        total += _deep_size_nested(matrix.indices)
        return total

    # LIL (after DIA)
    if _is_lil(matrix):
        total += _deep_size_nested(matrix.data)
        return total

    return total


# ============================================================
# 4. Count Non-Zero Elements (FIXED)
# ============================================================

def count_nnz(matrix):
    """
    Count number of non-zero entries
    """

    if matrix is None:
        return 0

    # COO
    if _is_coo(matrix):
        return len(matrix.values)

    # CSR / CSC
    if _is_csr(matrix) or _is_csc(matrix):
        return len(matrix.values)

    # DOK
    if _is_dok(matrix):
        return len(matrix.data)

    # DIA (must come before LIL)
    if _is_dia(matrix):
        return sum(1 for diag in matrix.data for val in diag if val != 0)

    # ELL
    if _is_ell(matrix):
        return sum(1 for row in matrix.data for val in row if val != 0)

    # LIL
    if _is_lil(matrix):
        return sum(len(row) for row in matrix.data)

    return 0


# ============================================================
# 5. Density
# ============================================================

def compute_density(matrix):
    """
    density = nnz / (rows * cols)
    """

    if matrix is None:
        return 0

    m = matrix.rows
    n = matrix.cols

    if m * n == 0:
        return 0

    return count_nnz(matrix) / (m * n)


# ============================================================
# 6. Benchmark Wrapper
# ============================================================

def benchmark(func, *args, repeat=1, **kwargs):
    result, t = time_function(func, *args, repeat=repeat, **kwargs)

    return {
        "time": t,
        "result": result
    }


# ============================================================
# 7. Matrix Summary
# ============================================================

def matrix_summary(matrix):
    return {
        "rows": matrix.rows,
        "cols": matrix.cols,
        "nnz": count_nnz(matrix),
        "density": compute_density(matrix),
        "memory_bytes": estimate_memory(matrix)
    }


# ============================================================
# 8. Compare Two Functions
# ============================================================

def compare_functions(func1, func2, args=(), kwargs=None, repeat=1):
    if kwargs is None:
        kwargs = {}

    _, t1 = time_function(func1, *args, repeat=repeat, **kwargs)
    _, t2 = time_function(func2, *args, repeat=repeat, **kwargs)

    return {
        "func1_time": t1,
        "func2_time": t2,
        "speedup": (t2 / t1) if t1 != 0 else float("inf")
    }