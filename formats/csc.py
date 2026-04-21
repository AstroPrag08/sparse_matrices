# formats/csc.py

class CSC:
    def __init__(self, rows, cols, values, row_index, col_ptr):
        """
        Initialize CSC matrix

        values     : list of non-zero values
        row_index  : row indices of values
        col_ptr    : column pointer array (size cols + 1)
        """
        self.rows = rows
        self.cols = cols

        self.values = values
        self.row_index = row_index
        self.col_ptr = col_ptr

    def get_nnz(self):
        """
        Return number of non-zero entries
        """
        return len(self.values)

    def print_matrix(self):
        """
        Print CSC representation
        """
        print("Values:", self.values)
        print("Row indices:", self.row_index)
        print("Column pointer:", self.col_ptr)

    def to_dense(self):
        """
        Convert CSC to dense matrix (for testing/debugging)
        """
        dense = []

        # initialize with zeros
        for i in range(self.rows):
            row = []
            for j in range(self.cols):
                row.append(0)
            dense.append(row)

        # fill non-zero values
        for j in range(self.cols):
            start = self.col_ptr[j]
            end = self.col_ptr[j + 1]

            for k in range(start, end):
                i = self.row_index[k]
                dense[i][j] = self.values[k]

        return dense

    def get_column(self, j):
        """
        Return non-zero entries of column j as (row, value) pairs
        """
        if j < 0 or j >= self.cols:
            raise ValueError("Column index out of bounds")

        result = []

        start = self.col_ptr[j]
        end = self.col_ptr[j + 1]

        for k in range(start, end):
            row = self.row_index[k]
            val = self.values[k]
            result.append((row, val))

        return result

    def get_value(self, i, j):
        """
        Get value at position (i, j)
        (slow operation, linear in column size)
        """
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            raise ValueError("Index out of bounds")

        start = self.col_ptr[j]
        end = self.col_ptr[j + 1]

        for k in range(start, end):
            if self.row_index[k] == i:
                return self.values[k]

        return 0

    def transpose(self):
        """
        Transpose CSC matrix → returns CSR
        """
        from formats.csr import CSR

        nnz = len(self.values)

        # Step 1: count entries per row
        row_count = [0] * self.rows

        for k in range(nnz):
            row = self.row_index[k]
            row_count[row] += 1

        # Step 2: build row_ptr
        row_ptr = [0] * (self.rows + 1)

        for i in range(1, self.rows + 1):
            row_ptr[i] = row_ptr[i - 1] + row_count[i - 1]

        # Step 3: allocate arrays
        values_t = [0] * nnz
        col_index_t = [0] * nnz

        temp = row_ptr.copy()

        # Step 4: fill transpose
        for j in range(self.cols):
            start = self.col_ptr[j]
            end = self.col_ptr[j + 1]

            for k in range(start, end):
                row = self.row_index[k]
                dest = temp[row]

                values_t[dest] = self.values[k]
                col_index_t[dest] = j

                temp[row] += 1

        return CSR(self.cols, self.rows, values_t, col_index_t, row_ptr)