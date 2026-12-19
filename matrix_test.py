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

    print(B)
    A.pad(B)
    print(B)


if __name__ == "__main__":
    main()