# formats/lil.py

class LIL:
    def __init__(self, rows, cols):
        """
        Initialize empty LIL matrix
        """
        self.rows = rows
        self.cols = cols

        # list of rows
        # each row is a list of (col, value)
        self.data = []
        for i in range(rows):
            self.data.append([])

    def set(self, i, j, value):
        """
        Set value at position (i, j)
        """
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            raise ValueError("Index out of bounds")

        row = self.data[i]

        # check if column already exists
        for k in range(len(row)):
            col, val = row[k]

            if col == j:
                if value == 0:
                    # remove entry
                    row.pop(k)
                else:
                    # update value
                    row[k] = (j, value)
                return

        # if not found and value != 0, append
        if value != 0:
            row.append((j, value))

    def get(self, i, j):
        """
        Get value at position (i, j)
        """
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            raise ValueError("Index out of bounds")

        row = self.data[i]

        for k in range(len(row)):
            col, val = row[k]
            if col == j:
                return val

        return 0

    def get_nnz(self):
        """
        Return number of non-zero entries
        """
        count = 0
        for i in range(self.rows):
            count += len(self.data[i])
        return count

    def print_matrix(self):
        """
        Print LIL representation
        """
        print("LIL format:")
        for i in range(self.rows):
            print("Row", i, ":", self.data[i])

    def to_dense(self):
        """
        Convert to dense matrix (for testing/debugging)
        """
        dense = []

        for i in range(self.rows):
            row_dense = []
            for j in range(self.cols):
                row_dense.append(0)
            dense.append(row_dense)

        for i in range(self.rows):
            row = self.data[i]
            for k in range(len(row)):
                col, val = row[k]
                dense[i][col] = val

        return dense

    def to_coo(self):
        """
        Convert LIL → COO format
        """
        from formats.coo import COO

        coo = COO(self.rows, self.cols)

        for i in range(self.rows):
            row = self.data[i]
            for k in range(len(row)):
                col, val = row[k]
                coo.add_entry(i, col, val)

        return coo

    def clear(self):
        """
        Remove all entries
        """
        for i in range(self.rows):
            self.data[i] = []