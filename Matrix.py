class Matrix:
    def __init__(self, lis=None):
        self.array = lis if lis else []
        self.rows = len(self.array)
        self.columns = len(self.array[0]) if lis else 0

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
        return self.array[idx]

    def append(self, item):
        self.array.append(item)

    def __iter__(self):
        return iter(self.array)

    def __str__(self):
        toPrint = ""
        for r, row in enumerate(self.array):
            if self.rows == 1:
                left = "["
                right = "]"
            elif r == 0:
                left = "┌"
                right = "┐"
            elif r == self.rows - 1:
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
        # determine largest dimension amoung the two matrices
        max_d = max(self.rows, self.columns, matrix_b.rows, matrix_b.columns)

        # the side must be a power of 2
        power = max_d.bit_length() - 1 # look for the MSB of max_d
        if max_d % pow(2, power) != 0:
            max_d = pow(2, power + 1)

        self.square(max_d)
        self.rows = self.columns = max_d
        matrix_b.square(max_d)
        matrix_b.rows = matrix_b.columns = max_d

    def unpad(self, original_dimensions):
        #TODO: need to have a way to figure out the original size of the matrix
        # original dimensions should be tuple from sm_mult
        # since sm_mult is only that should be calling pad/unpad + block/unblock
        pass

    def square(self, n):
        # determine dimensions of matrix
        r = self.rows
        c = self.columns

        # add zero padding if not 2 power to rows or columns
        if r != n:
            for _ in range(n - r):
                self.append([0] * c)
        if c != n:
            for row in self.array:
                for _ in range(n - c):
                    row.append(0)

    def block(self):
        #TODO: everything should be done in matrices
        # do not return do stuff in place
        # utalize is_scalar function
        #TODO: this is currently not in place

        if (self.rows <= 2):
            return

        # determine dimensions of matrix
        r = self.rows
        col = self.columns

        a = Matrix() # make arrays by indexing and pass in then block these?
        b = Matrix()
        c = Matrix()
        d = Matrix()

        for ro, row in enumerate(self.array):
            one_par = []
            two_par = []

            # segregate between left and right
            for co, el in enumerate(row):
                if (co <= (col / 2) - 1):
                    one_par.append(el)
                else:
                    two_par.append(el)

            # segregate left and right based on up or down
            if (ro <= (r / 2) - 1):
                a.append(one_par)
                b.append(two_par)
            else:
                c.append(one_par)
                d.append(two_par)

        if a.rows > 2:
            self.array [[a.block, b.block()], [c.block(), d.block()]]
        else:
            self.array = [[a, b], [c, d]]

    def unblock(self):
        #TODO: fix unblock, also make it so it doesn't have weird outer brackets for row vectors
        if self.is_scalar(self.array[0][0]):
            return
        if self.is_scalar(self.array[0][0][0]):
            self.array = [self.array[0][0] + self.array[1][0], self.array[0][1] + self.array[1][1]]

        unblocked = []
        for block_row in self.array:
            for e, element in enumerate(block_row.unblock()):
                if len(unblocked) > e and len(unblocked[e]) <= len(unblocked):
                    unblocked[e] += element
                else:
                    unblocked.append(element)
        self.array = unblocked\

    def transpose(self):
        pass