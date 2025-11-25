import doctest
import gzip
from os.path import dirname, join

def read_labels(file_name: str) -> list[int]:
    """
    Returns the labels as a list of integers.
    
    Parameters:
        file_name (str): A file input in gz-format.

    Returns:
        read_labels(file) -> list[int]: Labels as integers in a list
    doctest:
    >>> print(read_labels(file_labels)[0:10])
    Magic number is 2049. Processing labels...
    <BLANKLINE>
    [7, 2, 1, 0, 4, 1, 4, 9, 5, 9]
    """
    with gzip.open(file_name, 'r') as f:

        # Magic number and asserts it's the correct one
        magic_number: int = int.from_bytes(f.read(4))
        assert magic_number == 2049, "Cannot proceed. Magic Number doesn't match 2049."
        print('Magic number is 2049. Processing labels...\n')

        # Number of images, rows, columns:
        num_labels:int = int.from_bytes(f.read(4))

        # Getting the list of labels as integers
        f_bytes = f.read()
        byte_conversion: list[int] = [b for b in f_bytes]

    return byte_conversion

def read_images(file_name: str) -> list:
    """
    Returns a 3-dim list[int], such that the function can read an image from the file.
    
    Parameters:
        file_name (str): A file input in gz-format.

    Returns:
        read_images(file) -> list[list[list[int]]]: 
            return a three dimensional list of integers, such that images[image][row][column] is a pixel value 
            (an integer in the range 0..255), and 0 ≤ row, column < 28 and 0 ≤ image < 10000.
    Doctest
    Testing for a single pixel value:
    >>> print(read_images(file_images)[0][14][19])
    Magic number is 2051. Processing images...
    <BLANKLINE>
    62
    """
    with gzip.open(file_name, 'r') as f:

        # Magic number and assert it's the correct one
        magic_number: int = int.from_bytes(f.read(4))
        assert magic_number == 2051, "Cannot proceed. Magic Number doesn't match 2051."
        print('Magic number is 2051. Processing images...\n')

        # Number of images, rows, columns:
        num_images: int = int.from_bytes(f.read(4))
        num_rows: int = int.from_bytes(f.read(4))
        num_columns: int = int.from_bytes(f.read(4))

        # Getting the pixel value for a picture
        images: list[list[list[int]]] = []             # Contains all images 

        for _ in range(num_images):
            image: list[list[int]] = []                # Contains all values for a single image

            for _ in range(num_rows):
                row: list[int] = []                    # Contains all values for a single row

                for _ in range(num_columns):
                    pixel: int = int.from_bytes(f.read(1))
                    row.append(pixel)
                image.append(row)
            images.append(image)

    return images

def add(U: list[float], V: list[float]): 
    """
    Returns the addition vector for U and V.
    >>> print(add([1,2],[3,4]))
    [4, 6]
    """
    

    assert len(U) == len(V), "Vectors must have same length."
    return [U[i] + V[i] for i in range(len(U))]

def sub(U: list[float], V: list[float]):
    """
    Returns the substraction vector for U and V.
    >>> print(sub([1,2],[3,4]))
    [-2, -2]
    """

    assert len(U) == len(V), "Vectors must have same length."
    return [U[i] - V[i] for i in range(len(U))]

def scalar_multiplication(scalar: float, V: list[float]): 
    """ 
    Returns the vector V scaled by some scalar.
    >>> print(scalar_multiplication(2,[3,4]))
    [6, 8]
    """
    return [scalar * v for v in V]

def multiply(V: list[float], M: list[list[float]]): 
    """
    Multiplies the vector V with a matrix M.
    >>> print(multiply([2,4],[[3,4],[2,4]]))
    [14, 24]
    """

    assert len(V) == len(M), "Number of rows must be equal to number of columns."  
    x = [sum([V[i] * M[i][j] for i in range(len(V))]) for j in range(len(M[0]))]
    return x

def transpose(M):  
    """
    Transposes the matrix M.
    >>> print(transpose([[1,1],[2,2]]))
    [[1, 2], [1, 2]]
    """
    return [list(row) for row in zip(*M)]

if __name__ == "__main__":
    # Path to the data:
    current_dir = dirname(__file__)
    folder_path = join(current_dir, "data")

    # data files
    file_labels = join(folder_path,'t10k-labels-idx1-ubyte.gz')
    file_images = join(folder_path,'t10k-images-idx3-ubyte.gz')
    file_train_images = join(folder_path,'train-images-idx3-ubyte.gz')
    file_train_labels = join(folder_path,'train-labels-idx1-ubyte.gz')
    file_mnist_weights = join(folder_path,'mnist_linear.weights')

    # test
    doctest.testmod(verbose=True)