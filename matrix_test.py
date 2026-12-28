from Matrix import Matrix

def main():
    a = [
        [1, 4]
    ]

    b = [
        [1, 2, 3],
        [2, 4, 6]
    ]

    A = Matrix(a)
    B = Matrix(b)

    print(B)
    A.pad(B)
    # A.block()
    B.block()
    B.unblock()
    print(B)


if __name__ == "__main__":
    main()