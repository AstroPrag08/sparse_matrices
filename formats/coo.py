# formats/coo.py

class COO:
    def __init__(self, rows, cols):
        """
        Initialize empty COO matrix
        """
        self.rows = rows
        self.cols = cols

        # triplet representation
        self.values = []
        self.row_index = []
        self.col_index = []

    # -----------------------------
    # Basic Operations
    # -----------------------------

    def add_entry(self, i, j, value):
        """
        Add value at position (i, j)

        NOTE:
        - Allows duplicates temporarily
        - Duplicates are merged during CSR conversion
        """
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            raise ValueError("Index out of bounds")

        if value != 0:
            self.values.append(value)
            self.row_index.append(i)
            self.col_index.append(j)

    def get_nnz(self):
        """
        Return number of stored entries (may include duplicates)
        """
        return len(self.values)

    def print_matrix(self):
        """
        Print COO representation
        """
        print("COO format:")
        for k in range(len(self.values)):
            print(f"({self.row_index[k]}, {self.col_index[k]}) -> {self.values[k]}")

    # -----------------------------
    # Dense Conversion
    # -----------------------------

    def to_dense(self):
        """
        Convert to dense matrix (for testing/debugging)
        Handles duplicates correctly
        """
        dense = [[0 for _ in range(self.cols)] for _ in range(self.rows)]

        for k in range(len(self.values)):
            i = self.row_index[k]
            j = self.col_index[k]
            dense[i][j] += self.values[k]  # important: sum duplicates

        return dense

    # -----------------------------
    # Internal Utilities
    # -----------------------------

    def _compress_duplicates(self):
        """
        Merge duplicate (i, j) entries by summing values
        """
        temp = {}

        for k in range(len(self.values)):
            i = self.row_index[k]
            j = self.col_index[k]
            val = self.values[k]

            key = (i, j)
            temp[key] = temp.get(key, 0) + val

        # rebuild arrays (removing zeros if they cancel out)
        self.values = []
        self.row_index = []
        self.col_index = []

        for (i, j), val in temp.items():
            if val != 0:
                self.values.append(val)
                self.row_index.append(i)
                self.col_index.append(j)

    def _sort_by_row_col(self):
        """
        Sort entries by (row, col)
        """
        entries = list(zip(self.row_index, self.col_index, self.values))
        entries.sort()  # Python Timsort → O(nnz log nnz)

        self.row_index = [e[0] for e in entries]
        self.col_index = [e[1] for e in entries]
        self.values = [e[2] for e in entries]

    # -----------------------------
    # Conversion to CSR
    # -----------------------------

    def to_csr(self):
        """
        Convert COO → CSR format
        Ensures:
        - duplicates are merged
        - entries are sorted
        """
        from formats.csr import CSR

        # Step 1: merge duplicates
        self._compress_duplicates()

        # Step 2: sort entries
        self._sort_by_row_col()

        nnz = len(self.values)

        # Step 3: build row_ptr
        row_ptr = [0] * (self.rows + 1)

        for i in self.row_index:
            row_ptr[i + 1] += 1

        # prefix sum
        for i in range(1, self.rows + 1):
            row_ptr[i] += row_ptr[i - 1]

        # Step 4: build values and col_index
        values = [0] * nnz
        col_index = [0] * nnz

        temp = row_ptr.copy()

        for k in range(nnz):
            i = self.row_index[k]
            dest = temp[i]

            values[dest] = self.values[k]
            col_index[dest] = self.col_index[k]

            temp[i] += 1

        return CSR(self.rows, self.cols, values, col_index, row_ptr)

    # -----------------------------
    # Conversion to CSC
    # -----------------------------

    def to_csc(self):
        """
        Convert COO → CSC via CSR transpose
        """
        csr = self.to_csr()
        return csr.transpose()

    # -----------------------------
    # Clear Matrix
    # -----------------------------

    def clear(self):
        """
        Remove all entries
        """
        self.values.clear()
        self.row_index.clear()
        self.col_index.clear()