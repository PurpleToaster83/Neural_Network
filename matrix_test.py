from Matrix import Matrix

def main():
    a = [
        [1, 4]
    ]

    b = [
        [1],
        [2]
]

    A = Matrix(a)
    B = Matrix(b)

    print(A)
    A.pad(B)
    print(A)

if __name__ == "__main__":
    main()