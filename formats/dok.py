# formats/dok.py

class DOK:
    def __init__(self, rows, cols):
        """
        Initialize empty DOK matrix
        """
        self.rows = rows
        self.cols = cols

        # dictionary: (i, j) -> value
        self.data = {}

    def set(self, i, j, value):
        """
        Set value at position (i, j)
        """
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            raise ValueError("Index out of bounds")

        if value == 0:
            # remove entry if exists
            if (i, j) in self.data:
                del self.data[(i, j)]
        else:
            self.data[(i, j)] = value

    def get(self, i, j):
        """
        Get value at position (i, j)
        """
        if (i, j) in self.data:
            return self.data[(i, j)]
        return 0

    def get_nnz(self):
        """
        Return number of non-zero entries
        """
        return len(self.data)

    def print_matrix(self):
        """
        Print dictionary representation
        """
        print("DOK entries:")
        for key in self.data:
            print(key, ":", self.data[key])

    def to_dense(self):
        """
        Convert to dense matrix (for testing/debugging)
        """
        dense = []

        for i in range(self.rows):
            row = []
            for j in range(self.cols):
                row.append(0)
            dense.append(row)

        for (i, j) in self.data:
            dense[i][j] = self.data[(i, j)]

        return dense

    def to_coo(self):
        """
        Convert DOK → COO format
        """
        from formats.coo import COO

        coo = COO(self.rows, self.cols)

        for (i, j) in self.data:
            value = self.data[(i, j)]
            coo.add_entry(i, j, value)

        return coo

    def clear(self):
        """
        Remove all entries
        """
        self.data.clear()