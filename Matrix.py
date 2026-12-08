class Matrix:
    def __init__(self, lis):
        self.array = lis
        self.rows = len(self.array)
        self.columns = len(self.array[0])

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

    def __getitem__(self, idx):
        if type(self.array[idx]) == int or type(self.array[idx]) == float:
            return self.array[idx]
        return Matrix(self.array[idx])

    def append(self, item):
        self.array.append(item)

    def __iter__(self):
        return iter(self.array)

    def __str__(self):
        #TODO, can recurvley use this for bracketed versions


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