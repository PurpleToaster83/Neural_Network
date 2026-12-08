class Matrix:
    def __init__(self, lis=[]):
        self.array = lis
        if lis:
            self.rows = len(self.array) if not self.is_scalar(self.array[0]) else 1
            self.columns = len(self.array[0]) if not self.is_scalar(self.array[0]) else len(self.array)
        else:
            self.rows = 0
            self.columns = 0
        self.max, self.min = self.max_min()

    def __add__(self, matrix_b):
        if(self.rows != matrix_b.rows):
            raise ValueError("number of rows does not match")
        if(self.columns != matrix_b.columns):
            raise ValueError("number of columns does not match")
        
        scalar = self.is_scalar(self.array[0][0])
        
        row_vec = False
        if self.is_scalar(self.array[0]):
            fixed_a = Matrix([self.array])
            row_vec = True
        else:
            fixed_a = Matrix(self.array)

        new_matrix = Matrix()
        for i in range(fixed_a.rows):
            row = []
            for j in range(fixed_a[0].columns):
                if scalar:
                    row.append(fixed_a[i][j] + matrix_b[i][j])
                else:
                    row.append(fixed_a[i][j] + matrix_b[i][j])
            new_matrix.append(row)

        if row_vec:
            return new_matrix[0]
        return new_matrix

    def __sub__(self, matrix_b):
        matrix_b = self.matrix_scalar_mult(-1)
        self.__add__(matrix_b)

    def __mul__(self, matrix_b):
        if self.is_scalar(matrix_b):
            self.array = self.matrix_scalar_mult(matrix_b)
        else:
            pass #TODO: put matrix multiplication here
        

    def matrix_scalar_mult(self, s):
        row_vec = False
        scalar = False
        if self.is_scalarself.array[0]:
            fixed = Matrix([self.array])
            row_vec = True
        else:
            fixed = Matrix(self.array)

        copy = []

        if type(fixed[0][0]) == int or type(fixed[0][0]) == float:
            scalar = True

        for i in range(len(fixed)):
            row = []
            for j in range(len(fixed[0])):
                if scalar:
                    row.append(s * fixed[i][j])
                else:
                    row.append(fixed[i][j].matrix_scalar_mult(s))
            copy.append(row)

        if row_vec:
            return Matrix(copy[0])
        return Matrix(copy)

    def __getitem__(self, idx):
        if self.is_scalar(self.array[idx]):
            return self.array[idx]
        return Matrix(self.array[idx])

    def __iter__(self):
        return iter(self.array)

    def __str__(self):
        #TODO, can recurvley use this for bracketed versions
        longest = max(len(str(self.max)), len(str(self.min)))

        toPrint = ""
        for r, row in enumerate(self.array):
            if r == 0:
                left = "┌"
                right = "┐"
            elif r== self.rows -1:
                left = "└"
                right = "┘"  
            else:
                left = right = "|"         

            toPrint += f"{left}"
            for e in row:
                toPrint += f"{round(e, 3):^{longest + 2}}"
            toPrint += right + "\n"

        return toPrint

    def append(self, item):
            if type(item) == Matrix:
                self.array.append(item.array)
            else:
                self.array.append(item)

    def is_scalar(self, num):
        return type(num) == int or type(num) == float

    def max_min(self):
        max_val = float('-inf')
        min_val = float('inf')

        if self.array:
            for row in self.array:
                if self.is_scalar(row):
                    max_val = max(max_val, row)
                    min_val = min(min_val, row)
                else:
                    for e in row:
                        if self.is_scalar(e):
                            max_val = max(max_val, e)
                            min_val = min(min_val, e)
                        else:
                            max_val, min_val = Matrix(e).max_min()

        return max_val, min_val