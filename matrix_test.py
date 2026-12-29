from Matrix import Matrix

def main():
    a = [
        [1],
        [4]
    ]

    b = [
        [1, 2, 3],
        [2, 4, 6]
    ]

    c = [
        [6, 4, 2],
        [3, 2, 1]
    ]

    d = [1, 4]

    A = Matrix(a)
    B = Matrix(b)
    C = Matrix(c)
    D = Matrix(d)
    EMPTY = Matrix()

    result = (-1 * B)
    print(result)

if __name__ == "__main__":
    main()