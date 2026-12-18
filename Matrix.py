class Matrix:
    def __init__(self, lis=None):
        self.array = self.unblock(lis) if lis else []
        self.rows = len(self.array)
        self.columns = len(self.array[0])

    def is_scalar(self, item):
        #TODO: is this even neccessary with unblock
        pass

    def __add__(self, matrix_b):
        # can just do matrix_a + matrix_b in implementation
        # test this function later

        scalar = False
        if(type(self.array[0][0]) == float or type(self.array[0][0]) == int):
            scalar = True
        
        row_vec = False
        if(type(self.array[0]) == float or type(self.array[0]) == int):
            fixed_a = [self.array]
            row_vec = True
        else:
            fixed_a = self.array

        new_matrix = []
        for i in range(len(fixed_a)):
            row = []
            for j in range(len(fixed_a[0])):
                if scalar:
                    row.append(fixed_a[i][j] + matrix_b[i][j])
                else:
                    row.append(Matrix(fixed_a[i][j]) + Matrix(matrix_b[i][j]))
            new_matrix.append(row)

        if row_vec:
            return Matrix(new_matrix[0])
        return Matrix(new_matrix)

    def __sub__(self, matrix_b):
        pass

    def __mul__(self, matrix_b):
        pass

    def scalar_mult(self, scalar):
        pass

    def recur_mult(self, matrix_b):
        pass

    def strassen_mult(self, matrix_b):
        pass

    def __getitem__(self, idx):
        if type(self.array[idx]) == int or type(self.array[idx]) == float:
            return self.array[idx]
        return Matrix(self.array[idx])

    def append(self, item):
        self.array.append(item)

    def __iter__(self):
        return iter(self.array)

    def __str__(self):
        #TODO, can recurvley use this for bracketed versions (not recursive if use unblock)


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

            toPrint += left
            for e in row:
                toPrint += f' {e} '
            toPrint +=  right + "\n"

        return toPrint

    def pad(self, matrix_b):
        pass

    def square(self, n):
        pass

    def block(self):
        pass

    def unblock(self, matrix):
        #TODO: fix unblock
        if type(matrix[0][0]) == float or type(matrix[0][0]) == int:
            return matrix
        if type(matrix[0][0][0]) == float or type(matrix[0][0][0]) == int:
            return [matrix[0][0] + matrix[1][0], matrix[0][1] + matrix[1][1]]

        unblocked = []
        for block_row in matrix:
            for e, element in enumerate(self.unblock(block_row)):
                if len(unblocked) > e and len(unblocked[e]) <= len(unblocked):
                    unblocked[e] += element
                else:
                    unblocked.append(element)
        return unblocked