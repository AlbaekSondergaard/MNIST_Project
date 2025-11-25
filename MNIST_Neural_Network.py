import gzip
import json
from os.path import dirname, join
from random import randint, uniform
import matplotlib.pyplot as plt

############ GROUP 1 ############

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

def plot_images(images: list, labels: list[int], prediction: list[int]=None):
    """
    Returns a plot of a set of images and their corresponding predictions as titles.
    If prediction is not the same as the image's labels, then title turns red and also prints the right answer as the title.
    
    Parameters:
        images: 3-dim list of integers
        labels (list[int]): A list of corresponding labels to the images.
        Optional:
            predictions (list[int]): List of predicted pictures by the network.
    
    Returns:
        A plot of subplots in a 1 x 5 grid, with the images in a readable colormap and predictions as their titles.
    """
    # Generates correct  number of rows based on number of images
    _flt = len(images) / 5
    _int = len(images) // 5

    rows = _int + 1 if _flt > _int else _int
    columns = 5

    # Figure title
    plt.suptitle("Handwritten numbers\n with titles based on neural networks answer", weight = 'bold')

    # Generating subplots
    for i in range(len(labels)):
        plt.subplot(rows, columns, i+1)
        plt.xticks([]) 
        plt.yticks([]) 
        plt.title(labels[i])
        plt.imshow(images[i], cmap = 'Greys')
        if prediction and prediction[i] != labels[i]:
                plt.title(f'{prediction[i]}, correct {labels[i]}', color='red')  
                plt.imshow(images[i], cmap = 'Reds')
    
    # Save file location:
    current_dir = dirname(__file__)
    folder_path = current_dir + '\\animation_plots'

    # Filename
    file_path_picture = join(folder_path, 'numbers.png')
    
    # Save Last frame
    print(f'Saving the plot')
    plt.savefig(file_path_picture)
    plt.show()

############ GROUP 2 ############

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

def image_to_vector(image: list) -> list[float]:
    """
    Returns an image described as a vector 1 x 784, where each entry is a float between (0,1) i.e (pixel value / 255)
    
    Parameters:
        image (list[list[int]]): 2-dim list containing integers which represents the pixels in the image.

    Returns:
        returns the image as a vector (list[float]) scaled down as a float of size between 0 and 1.
    """
    vector = [element / 255 for row in image for element in row]
    return vector

def add(U: list[float], V: list[float]): 
    """Returns the addition vector for U and V."""

    assert len(U) == len(V), "Vectors must have same length."
    return [U[i] + V[i] for i in range(len(U))]

def sub(U: list[float], V: list[float]):
    """Returns the substraction vector for U and V."""

    assert len(U) == len(V), "Vectors must have same length."
    return [U[i] - V[i] for i in range(len(U))]

def scalar_multiplication(scalar: float, V: list[float]): 
    """ Returns the vector V scaled by some scalar."""
    return [scalar * v for v in V]

def multiply(V: list[float], M: list[list[float]]): 
    """Multiplies the vector V with a matrix M."""

    assert len(V) == len(M), "Number of rows must be equal to number of columns."  
    x = [sum([V[i] * M[i][j] for i in range(len(V))]) for j in range(len(M[0]))]
    return x

def transpose(M):  
    """Transposes the matrix M."""
    return [list(row) for row in zip(*M)]

def mean_square_error(U: list[float], V: list[float]) -> float:
    """Calculates the mean square error for two vectors U and V."""

    assert len(U) == len(V), "Vectors must have same length."
    x = [(U[i] - V[i]) ** 2 for i in range(len(U))]
    return sum(x) / len(U)

def argmax(V: list[float]) -> int:
    """Returns the index into the list V with maximal value."""
    if len(V) == 0:
        return None
    else:
        max = V[0]
        for i in range(len(V)):
            if max <= V[i]:
                max = V[i]

        idx_max = V.index(max)
    return idx_max

def categorical(label: int, classes:int=10) -> list[int]:
    """
    Returns a categorical zero-vector of length 10, 
    with a 1 in the label'th entry in the list.
    """
    assert label <= classes, "Label-nr. is greater than length of class vector."
    vector = [0] * classes
    vector[label] = 1
    return vector

def predict(network: tuple, image: list[float]) -> list[float]:
    """
    Returns the output of the neural network a = xA + b, given a network and an image as a vector.
    
    Parameters:
        network (tuple)

    Returns:
        returns the output of the neural network given an image.
    """
    A, b = network
    M = multiply(image,A)
    result = add(M,b)
    return result

def evaluate(network: tuple, images: list, labels: list[int]) -> tuple:
    """
    Returns a tuple (prediction: list[int], cost: float, accuracy: float), given a network, images and labels.
    
    Parameters:
        network (tuple): A tuple containing the network.
        images (list): A list of all the images as vectors.
        labels (list[int]): A list of all the label.
    
    Returns:
        returns a tuple: 
            predictions: a list of labels predicted by the network.
            cost: the sum of MSE of every single image.
            accuracy: is a float between 0 and 1, which indicates the precision of the given network.
    """

    outputs = [predict(network, image_to_vector(image)) for image in images]
    categoricals = [categorical(label) for label in labels]
    predictions = [argmax(outputs[i]) for i in range(len(images))]

    assert len(images) == len(labels), "Number of labels and images must be equal."
    
    MSEi = [mean_square_error(outputs[i], categoricals[i]) for i in range(len(outputs))]
    cost = sum(MSEi) / len(images)
    accuracy = sum([predictions[i] == labels[i] for i in range(len(labels))]) / len(labels)
    return (predictions, cost, accuracy)

def plot_weights(network: tuple): 
    """
    Given a network plot_weights plots the each column 
    in the matrix A as a picture of the weights.
    """

    # Unpacks the network and weights:
    A, _ = network

    # Generating a 3-dim list containing the weights as 28 x 28 images. 
    # Such that weight_images[imagenr.][row][column] = weight-value for one pixel
    weight_images = [[transpose(A)[i][j:j+28] for j in range(0, 784, 28)] for i in range(len(transpose(A)))]

    # Creating the figure:
    fig = plt.figure(figsize=(5.5,3.5), layout="constrained")
     
    # Generating subplots
    for i, weight_image in enumerate(weight_images):
            ax = plt.subplot(2, 5, i + 1)
            im = ax.imshow(weight_image, cmap = 'plasma')
            ax.set_xticks([]) 
            ax.set_yticks([]) 
            ax.set_title(i)
    
    # Figure specifications
    fig.suptitle("Linear classifier weights\n(columns of weight matrix A reshaped to image)")
    fig.colorbar(im, 
                 ax=fig.axes, 
                 fraction=0.5,
                 pad=0.02,
                 shrink=0.8,
                 ticks=[])
    
    # Save file location:
    current_dir = dirname(__file__)
    folder_path = join(current_dir,'animation_plots')

    # Filename
    file_path_picture = join(folder_path, 'weights.png')
    
    # Save Last frame
    print(f'Saving the plot')
    plt.savefig(file_path_picture)
    plt.show()
 
############ GROUP 3 ############

def create_batches(values: list[float], batch_size:int) -> list[list[float]]:
    """Given a list, batches then converts the list into a 2-dim list, where each nested list has len=batch_size."""

    def perm(L: list[float]):
        """Given a list. Perm then permutes the elements in the list"""
        perm = [L.pop(randint(0,len(L)-1)) for _ in range(len(L))]
        return perm
    
    values = perm(values)
    return [values[i:i+batch_size] for i in range(0,len(values), batch_size)]

def update(network: tuple, images: list, labels: list) -> tuple:
    """Takes the network, images and labels and updates the network based on the images."""

    assert len(images) == len(labels), "Number of labels and images must be equal."
    
    # Setting up variables
    n: int = len(images)    # Batch size
    step_size: float = 0.1
    scalar: float = step_size / (5 * n)
    
    for i in range(n):
        # Unpacking the network
        A, b = network
        
        # Getting the vectors
        x = image_to_vector(images[i])
        y = categorical(labels[i])
        a = predict(network, x)
        
        # Calculating the updated bias-vector
        bd = scalar_multiplication(scalar, sub(a,y))
        b_update = sub(b,bd)
    
        # Calculating the matrix A of size 784 x 10 with row_j = x_j(a-y).
        Ad = [scalar_multiplication(scalar * x[j],sub(a,y)) for j in range(784)]
        A_update = [sub(A[row], Ad[row]) for row in range(784)]
        
        # Updated network
        network = (A_update, b_update)

    return network

def learn(images:list, labels: list, epochs: int, batch_size: int):
    """
    The function trains the network with the update-function as well.

    Parameters:
        images (list): Takes the images and converts them to vectors.
        labels (list): Takes the labels and converts them to a categorical vector
        epochs (int):  Epoch is the number of times the network is being trained with the images.
        batch_size (int): The number of images in a batch.

    Returns:
        Two files each containing a network:
            cost_network: A network saved based on the minimal cost
            accuracy_network: A network saved based on the highest precision. 
    """
    assert len(images) == len(labels), "Number of labels and images must be equal."
    print('Commencing learning algorithm...\n')
    # Setting up our matricies 
    print('Generating matrix A of size 748 x 10...')
    A = [[uniform(0, 1/784) for _ in range(10)] for _ in range(784)]
    
    print('Generating matrix b of size 10 x 1...')
    b = [uniform(0,1) for _ in range(10)]

    network = (A,b)

    # Setting up images and corresponding labels in pairs of tuples
    pairs = [(images[i], labels[i]) for i in range(len(labels))]

    # Saving each network during the learning process. A network is saved after each epoch
    
    bar = '-' * 23
    
    networks = []
    begin_string = f"\nBeginning to train the network with\n{epochs} Epochs and batch size {batch_size}\n"
    print(begin_string)
    print(bar)
    for epoch in range(epochs):
        epoch_string = f'Commencing Epoch {epoch+1} of {epochs}'
        print(epoch_string)
        print(bar)

        batch_num = 1
        batches = create_batches(pairs[:], batch_size)  # Creating copies of pairs
        for batch in batches:
            batch_string = f'Batch: {batch_num} / {len(batches)}\n'
            if batch_num % 10 == 0:
                print(batch_string)
            
            images = [a for a,_ in batch]
            labels = [l for _,l in batch]
            network_trained = update(network, images, labels)
            network = network_trained

            batch_num += 1
        networks.append(network_trained)
        done_string = f'Epoch {epoch+1} of {epochs} completed\nSaving current network'
        print(done_string)
        print(bar)
    complete_string = f'\nNetwork trained.\nFinding the best network of those saved.\n'
    print(complete_string)
    # Evaluates all networks based on each epoch
    evaluated_networks:list[tuple] = [evaluate(network, images, labels) for network in networks]

    # Finding the best network in terms of minimal cost for all epochs
    eval_min_cost = min(evaluated_networks, key = lambda t: t[1])   # For minimal cost
    idx_c = evaluated_networks.index(eval_min_cost)
    network_cost = networks[idx_c]

    # Saving the cost network
    file_cost = 'neural_network'
    linear_save(file_cost, network_cost)

    cost_string = f'Network saved as {file_cost}'
    print(cost_string)
    print("\n____LEARNING COMPLETE____\n")

if __name__ == "__main__":

    # Path to the data:
    current_dir = dirname(__file__)
    folder_path = join(current_dir, "data")

    # data files
    file_test_labels = join(folder_path,'t10k-labels-idx1-ubyte.gz')
    file_test_images = join(folder_path,'t10k-images-idx3-ubyte.gz')
    file_train_images = join(folder_path,'train-images-idx3-ubyte.gz')
    file_train_labels = join(folder_path,'train-labels-idx1-ubyte.gz')
    file_mnist_weights = join(folder_path,'mnist_linear.weights')

    # Train labels and images
    print('Reading images and labels:')
    train_labels = read_labels(file_train_labels)
    train_images = read_images(file_train_images)
    learn(train_images, train_labels, epochs=5, batch_size=100)

    print('Evaluating trained network on test images...\n')
    network = linear_load('neural_network')
    print('Evaluating Network:\n')
    
    pred_c, cost_c, acc_c = evaluate(network, read_images(file_test_images), read_labels(file_test_labels))
    print(f'Cost: {cost_c}, Accuracy: {acc_c}')
