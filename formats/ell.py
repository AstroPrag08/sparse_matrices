# formats/ell.py

class ELL:
    def __init__(self, rows, cols):
        """
        Initialize empty ELL matrix

        ELL format:
        - Each row has exactly max_nnz entries
        - Padding with zeros is used
        """
        self.rows = rows
        self.cols = cols

        self.max_nnz = 0

        # data[i][k] = value
        # indices[i][k] = column index
        self.data = [[] for _ in range(rows)]
        self.indices = [[] for _ in range(rows)]

    # -----------------------------
    # Internal Helpers
    # -----------------------------

    def _expand(self):
        """
        Increase max_nnz by 1 and pad all rows
        """
        self.max_nnz += 1

        for i in range(self.rows):
            self.data[i].append(0)
            self.indices[i].append(0)

    def _find_in_row(self, i, j):
        """
        Find column j in row i
        Returns index k or -1
        """
        for k in range(self.max_nnz):
            if self.data[i][k] != 0 and self.indices[i][k] == j:
                return k
        return -1

    def _find_empty_slot(self, i):
        """
        Find first empty slot in row i
        Returns index or -1 if full
        """
        for k in range(self.max_nnz):
            if self.data[i][k] == 0:
                return k
        return -1

    # -----------------------------
    # Core Operations
    # -----------------------------

    def set(self, i, j, value):
        """
        Set value at position (i, j)
        """
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            raise ValueError("Index out of bounds")

        # Case 1: value exists → update/remove
        pos = self._find_in_row(i, j)

        if pos != -1:
            if value == 0:
                # remove entry (set to zero)
                self.data[i][pos] = 0
                self.indices[i][pos] = 0
            else:
                self.data[i][pos] = value
            return

        # Case 2: new value
        if value == 0:
            return

        # find empty slot
        pos = self._find_empty_slot(i)

        if pos != -1:
            self.data[i][pos] = value
            self.indices[i][pos] = j
            return

        # Case 3: no space → expand all rows
        self._expand()

        # insert in newly created slot
        self.data[i][self.max_nnz - 1] = value
        self.indices[i][self.max_nnz - 1] = j

    def get(self, i, j):
        """
        Get value at position (i, j)
        """
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            raise ValueError("Index out of bounds")

        pos = self._find_in_row(i, j)

        if pos != -1:
            return self.data[i][pos]

        return 0

    def get_nnz(self):
        """
        Count non-zero entries
        """
        count = 0

        for i in range(self.rows):
            for k in range(self.max_nnz):
                if self.data[i][k] != 0:
                    count += 1

        return count

    def print_matrix(self):
        """
        Print ELL representation
        """
        print("ELL format:")
        print("max_nnz_per_row =", self.max_nnz)

        for i in range(self.rows):
            print(f"Row {i}")
            print("  data   :", self.data[i])
            print("  indices:", self.indices[i])

    # -----------------------------
    # Conversions
    # -----------------------------

    def to_dense(self):
        """
        Convert to dense matrix
        """
        dense = [[0 for _ in range(self.cols)] for _ in range(self.rows)]

        for i in range(self.rows):
            for k in range(self.max_nnz):
                val = self.data[i][k]
                col = self.indices[i][k]

                if val != 0:
                    dense[i][col] = val

        return dense

    def to_coo(self):
        """
        Convert ELL → COO
        """
        from formats.coo import COO

        coo = COO(self.rows, self.cols)

        for i in range(self.rows):
            for k in range(self.max_nnz):
                val = self.data[i][k]
                col = self.indices[i][k]

                if val != 0:
                    coo.add_entry(i, col, val)

        return coo

    # -----------------------------
    # Utility
    # -----------------------------

    def clear(self):
        """
        Remove all entries
        """
        self.max_nnz = 0

        for i in range(self.rows):
            self.data[i] = []
            self.indices[i] = []