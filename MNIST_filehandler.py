import gzip
import json
import shutil
import os

def read_labels(file_name: str) -> list[int]:
    """
    Returns the labels as a list of integers.
    
    Parameters:
        file_name (str): A file input in gz-format.

    Returns:
        read_labels(file) -> list[int]: Labels as integers in a list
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

        for i in range(num_images):
            image: list[list[int]] = []                # Contains all values for a single image

            for r in range(num_rows):
                row: list[int] = []                    # Contains all values for a single row

                for c in range(num_columns):
                    pixel: int = int.from_bytes(f.read(1))
                    row.append(pixel)
                image.append(row)
            images.append(image)

    return images

def linear_load(file_name: str) -> tuple:
    """
    Returns a tuple i.e linear classifier (A,b)
        A; matrix of size 784 x 10
        b; bias vector of size 10 x 1
    
    Parameters:
        file_name (str): file containing the mnist-weights.

    Returns:
        Returns a network as a tuple i.e network = (A,b)
    """
    with open(file_name, 'r') as f:
        data = f.read()
        result = json.loads(data)   # Parsing the data with json.loads
        A = result[0]
        b = result[1]
        network = (A,b)

    return network

def linear_save(file_name: str, network: tuple):
    """
    Saves a network into a file (file_name) in a single line as: [A,b].
    
    Parameters:
        file_name (str): Name of the file in which the network is saved in.
        network (tuple): A tuple containing the Matrix with the weights and the bias vector.

    Returns:
        returns a file with the network written as a single line.
    """
    FILE_OUT = file_name

    A, b = network
    A = str(A)
    b = str(b)
    with open (FILE_OUT, 'w') as f_out: 
        f_out.write(f'[{A},{b}]')

def move_file(subfolder_name, file_name):
    current_dir = os.path.dirname(__file__)
    
    source = os.path.join(current_dir,file_name)
    
    dst_folder = os.path.join(current_dir,subfolder_name)
    os.makedirs(dst_folder, exist_ok=True)

    dst = os.path.join(dst_folder, file_name)
    try:
        shutil.move(source, dst)
    except Exception as e:
        print(f"Something went wrong {e}")

def get_network_name(network_name):
    current_dir = os.path.dirname(__file__)
    source = os.path.join(current_dir, "networks")
    network = os.path.join(source, network_name)
    return network