# formats/dia.py

class DIA:
    def __init__(self, rows, cols):
        """
        Initialize empty DIA matrix

        DIA format:
        - Each diagonal has fixed length = min(rows, cols)
        - Offsets represent diagonals (k = j - i)
        - Invalid positions are padded with 0
        """
        self.rows = rows
        self.cols = cols

        self.offsets = []   # list of offsets
        self.data = []      # list of diagonals

        self.diag_len = min(rows, cols)

    # -----------------------------
    # Internal Helpers
    # -----------------------------

    def _find_offset_index(self, offset):
        for idx in range(len(self.offsets)):
            if self.offsets[idx] == offset:
                return idx
        return -1

    def _create_diagonal(self):
        return [0] * self.diag_len

    def _get_diag_index(self, i, j):
        """
        Map (i, j) to index in diagonal array

        We store diagonal using index k such that:
            i = k, j = k + offset   (if offset >= 0)
            i = k - offset, j = k   (if offset < 0)

        We always map to k in [0, diag_len)
        """
        offset = j - i

        if offset >= 0:
            k = i
        else:
            k = j

        # Validate mapping
        if k < 0 or k >= self.diag_len:
            return None

        return k

    # -----------------------------
    # Core Operations
    # -----------------------------

    def set(self, i, j, value):
        """
        Set value at position (i, j)
        """
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            raise ValueError("Index out of bounds")

        offset = j - i

        k = self._get_diag_index(i, j)

        # If cannot be represented → error (important fix)
        if k is None:
            raise ValueError("Entry cannot be represented in DIA format")

        idx = self._find_offset_index(offset)

        if idx == -1:
            # create new diagonal
            self.offsets.append(offset)
            self.data.append(self._create_diagonal())
            idx = len(self.offsets) - 1

        self.data[idx][k] = value

    def get(self, i, j):
        """
        Get value at position (i, j)
        """
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            raise ValueError("Index out of bounds")

        offset = j - i
        idx = self._find_offset_index(offset)

        if idx == -1:
            return 0

        k = self._get_diag_index(i, j)
        if k is None:
            return 0

        return self.data[idx][k]

    def get_nnz(self):
        """
        Count non-zero entries
        """
        count = 0
        for diag in self.data:
            for val in diag:
                if val != 0:
                    count += 1
        return count

    def print_matrix(self):
        """
        Print DIA representation
        """
        print("Offsets:", self.offsets)
        print("Data:")
        for d in range(len(self.data)):
            print(self.data[d])

    # -----------------------------
    # Conversions
    # -----------------------------

    def to_dense(self):
        """
        Convert DIA → dense matrix
        """
        dense = [[0 for _ in range(self.cols)] for _ in range(self.rows)]

        for d in range(len(self.offsets)):
            offset = self.offsets[d]
            diag = self.data[d]

            for k in range(self.diag_len):
                if offset >= 0:
                    i = k
                    j = k + offset
                else:
                    i = k - offset
                    j = k

                if 0 <= i < self.rows and 0 <= j < self.cols:
                    val = diag[k]
                    if val != 0:
                        dense[i][j] = val

        return dense

    def to_coo(self):
        """
        Convert DIA → COO format
        """
        from formats.coo import COO

        coo = COO(self.rows, self.cols)

        for d in range(len(self.offsets)):
            offset = self.offsets[d]
            diag = self.data[d]

            for k in range(self.diag_len):
                if offset >= 0:
                    i = k
                    j = k + offset
                else:
                    i = k - offset
                    j = k

                if 0 <= i < self.rows and 0 <= j < self.cols:
                    val = diag[k]
                    if val != 0:
                        coo.add_entry(i, j, val)

        return coo

    # -----------------------------
    # Utility
    # -----------------------------

    def clear(self):
        """
        Remove all diagonals
        """
        self.offsets.clear()
        self.data.clear()