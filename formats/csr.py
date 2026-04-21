# formats/csr.py

class CSR:
    def __init__(self, rows, cols, values, col_index, row_ptr):
        """
        Initialize CSR matrix

        values     : list of non-zero values
        col_index  : column indices of values
        row_ptr    : row pointer array (size rows + 1)
        """
        self.rows = rows
        self.cols = cols

        self.values = values
        self.col_index = col_index
        self.row_ptr = row_ptr

    def get_nnz(self):
        """
        Return number of non-zero entries
        """
        return len(self.values)

    def print_matrix(self):
        """
        Print CSR representation
        """
        print("Values:", self.values)
        print("Column indices:", self.col_index)
        print("Row pointer:", self.row_ptr)

    def to_dense(self):
        """
        Convert CSR to dense matrix (for testing/debugging)
        """
        dense = []

        # initialize with zeros
        for i in range(self.rows):
            row = []
            for j in range(self.cols):
                row.append(0)
            dense.append(row)

        # fill non-zero values
        for i in range(self.rows):
            start = self.row_ptr[i]
            end = self.row_ptr[i + 1]

            for k in range(start, end):
                j = self.col_index[k]
                dense[i][j] = self.values[k]

        return dense

    def get_row(self, i):
        """
        Return non-zero entries of row i as (col, value) pairs
        """
        if i < 0 or i >= self.rows:
            raise ValueError("Row index out of bounds")

        result = []

        start = self.row_ptr[i]
        end = self.row_ptr[i + 1]

        for k in range(start, end):
            col = self.col_index[k]
            val = self.values[k]
            result.append((col, val))

        return result

    def get_value(self, i, j):
        """
        Get value at position (i, j)
        (slow operation, linear in row size)
        """
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            raise ValueError("Index out of bounds")

        start = self.row_ptr[i]
        end = self.row_ptr[i + 1]

        for k in range(start, end):
            if self.col_index[k] == j:
                return self.values[k]

        return 0

    def transpose(self):
        """
        Compute transpose of CSR matrix
        Returns CSC (or CSR-like transpose)
        """
        from formats.csc import CSC

        nnz = len(self.values)

        # Step 1: count entries per column
        col_count = [0] * self.cols

        for k in range(nnz):
            col = self.col_index[k]
            col_count[col] += 1

        # Step 2: build col_ptr (like row_ptr)
        col_ptr = [0] * (self.cols + 1)

        for i in range(1, self.cols + 1):
            col_ptr[i] = col_ptr[i - 1] + col_count[i - 1]

        # Step 3: allocate arrays
        values_t = [0] * nnz
        row_index_t = [0] * nnz

        temp = col_ptr.copy()

        # Step 4: fill transpose
        for i in range(self.rows):
            start = self.row_ptr[i]
            end = self.row_ptr[i + 1]

            for k in range(start, end):
                col = self.col_index[k]
                dest = temp[col]

                values_t[dest] = self.values[k]
                row_index_t[dest] = i

                temp[col] += 1

        return CSC(self.cols, self.rows, values_t, row_index_t, col_ptr)