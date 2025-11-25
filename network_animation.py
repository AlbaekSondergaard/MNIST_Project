import MNIST_Neural_Network_with_numpy as mnist 
import pickle
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpecFromSubplotSpec
from os.path import dirname, join
from random import randint, uniform
import numpy as np

# Path to the data:
current_dir = dirname(__file__)
folder_path = current_dir + '\\data'

# data files
file_labels = join(folder_path,'t10k-labels-idx1-ubyte.gz')
file_images = join(folder_path,'t10k-images-idx3-ubyte.gz')
file_train_images = join(folder_path,'train-images-idx3-ubyte.gz')
file_train_labels = join(folder_path,'train-labels-idx1-ubyte.gz')
file_mnist_weights = join(folder_path,'mnist_linear.weights')

#### ANIMATION ####
def learn_for_animation(images:list, labels: list, epochs: int, batch_size: int):
    """
    Reconstruction of the learn algorithm, 
    but modified to create data for an animation of the network,
    as it gets more precise the more we train it.
    """
    assert len(images) == len(labels), "Must have same number of images and labels."
    print('Commencing learning algorithm...\n')
    
    # Setting up our matricies 
    print('Generating matrix A of size 748 x 10...')
    A = np.random.uniform(0, 1 / 784, size=(784,10))
    print('Generating matrix b of size 10 x 1...')
    b = np.random.uniform(0, 1 / 784, size=10)

    A_int = A.copy()
    b_int = b.copy()
    network = (A_int,b_int)

    # Setting up images and corresponding labels in pairs of tuples
    flat_images = images.reshape(len(images), -1)
    pairs = np.array(list(zip(flat_images, labels)), dtype=object)

    # Saving each network during the learning process. A network is saved after each epoch
    
    bar = '-' * 23
    
    # Frames for animation:
    frames = epochs * (len(images) // batch_size) + 1
    begin_string = f"\nBeginning to train the network with\n{epochs} Epochs and batch size {batch_size}\n"
    print(f'Number of frames for animation: {frames-1}')

    # Initial values for network is computed:
    train_images = mnist.read_images(file_train_images)
    train_labels = mnist.read_labels(file_train_labels) 
    pred_initial, cost_initial, acc_initial = mnist.evaluate(network, train_images, train_labels)

    # Empty lists for data besides networks with an train network and values
    batch_labels  = np.zeros((frames, 10))
    batch_images  = np.zeros((frames, 10, 28, 28))
    predictions  = np.zeros((frames, 10))
    cost_values = np.zeros(frames)
    acc_values = np.zeros(frames)
    networks: list = [None] * frames

    # Appending initial values
    batch_labels[0] = train_labels[0:10]
    batch_images[0] = train_images[0:10]
    predictions[0] = pred_initial[0:10]
    cost_values[0] = cost_initial
    acc_values[0] = acc_initial
    networks[0] = network

    print(begin_string)
    print(bar)
    
    frame = 1
    for epoch in range(epochs):
        epoch_string = f'Commencing Epoch {epoch+1} of {epochs}'
        print(epoch_string)
        print(bar)

        batch_num = 1
        batches = mnist.create_batches(pairs[:], batch_size)  # Creating copies of pairs
        for batch in batches:
            batch_string = f'Batch: {batch_num} / {len(batches)}\n'
            print(batch_string)
            
            images, labels = batch
            # Updates the network
            network_trained = mnist.update(network, images, labels)
            network = network_trained
            _, cost, acc = mnist.evaluate(network_trained, train_images, train_labels)  # Gets the network accuracy and cost based on the whole training set
            pred,_,_ = mnist.evaluate(network_trained, images, labels)                  # Gets the predictions from the batches

            # Storing the data
            if frame < frames:
                networks[frame] = (network[0].copy(), network[1].copy())
                predictions[frame] = pred[0:10]
                cost_values[frame] = cost
                acc_values[frame] = acc
                batch_images[frame] = images[0:10].reshape(10, 28, 28)
                batch_labels[frame] = labels[0:10]

            batch_num += 1
            frame += 1
        done_string = f'Epoch {epoch+1} of {epochs} completed'
        print(done_string)
        print(bar)
    complete_string = f'\nNetwork trained.\nCreating the animation...\n'
    print(complete_string)

    print("\n____LEARNING COMPLETE RETURNING DATA FOR THE ANIMATION____\n")
    frame = 0
    data = {"networks":networks, 
            "costs":cost_values, 
            "accuracy":acc_values,
            "predictions":predictions,
            "images":batch_images,
            "labels":batch_labels
        }
    return data

def data_saver(file_name: str, data: dict):
    """
    Saves the data for network, batches etc.. into a file (file_name) in a single line as: 
    data = {"networks":networks, 
        "costs":cost_values, 
        "accuracy":acc_values,
        "predictions":predictions,
        "images":batch_images,
        "labels":batch_labels
    }.
    
    Parameters:
        file_name (str): Name of the file in which the network is saved in.
        data (dict): A dictionary containing every data from the trained network.

    Returns:
        returns a file with the data written as a single line.
    """
    FILE_OUT = file_name

    with open (FILE_OUT, 'wb') as f_out: 
        pickle.dump(data, f_out)  

def data_load(file_name: str) -> dict:
    """
    Returns the data of a trained network
    data_network = {"networks":networks, 
        "costs":cost_values, 
        "accuracy":acc_values,
        "predictions":predictions,
        "images":batch_images,
        "labels":batch_labels
    }
    
    Parameters:
        file_name (str): file containing the mnist-weights.

    Returns:
        Returns the data for a trained network
    """
    with open(file_name, 'rb') as f:
        data = pickle.load(f)

        data['costs'] = np.array(data['costs'])
        data['accuracy'] = np.array(data['accuracy'])
        data['predictions'] = np.array(data['predictions'])
        data['images'] = np.array(data['images'])
        data['labels'] = np.array(data['labels'])
        data['networks'] = [(np.array(W), np.array(b)) for (W,b) in data['networks']]

        return data   # Parsing the data with pickle.load

def plot_images_animation(images: list, labels: list[int], prediction: list[int]=None, axes: list =None):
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
    rows = 2
    columns = 5

    # # Figure title
    # plt.suptitle("Handwritten numbers\n with titles based on neural networks answer", weight = 'bold')
    if prediction is not None:
        prediction = prediction.tolist() if isinstance(prediction, np.ndarray) else prediction

    ims = []
    # Generating subplots
    for i in range(len(labels)):
        ax = axes[i] if axes else plt.subplot(rows, columns, i+1)
        ax.set_xticks([]) 
        ax.set_yticks([]) 
        ax.set_title(labels[i])
        im = ax.imshow(images[i], cmap = 'Greys')
        if prediction and prediction[i] != labels[i]:
                ax.set_title(f'{prediction[i]}, correct {labels[i]}', color='red')  
                ax.imshow(images[i], cmap = 'Reds')

        ims.append(im)
    return ims

def plot_weights_animation(network: tuple, axes: list = None): 
    """
    Given a network plot_weights plots the each column 
    in the matrix A as a picture of the weights.
    """

    # Unpacks the network and weights:
    A, _ = network
    A = np.array(A)
    weight_images = A.T.reshape(10, 28, 28)    

    ims = []
    # Generating subplots
    for i, weight_image in enumerate(weight_images):
            ax = axes[i] if axes else plt.subplot(2, 5, i + 1)
            im = ax.imshow(weight_image, cmap = 'plasma')
            ax.set_xticks([]) 
            ax.set_yticks([]) 
            ax.set_title(i)
            ims.append(im)
    
    return ims

def animate_network(data:dict, epochs, batch_size):
    """
    The function sets up a figure consisting of subplots as described under.
    Contains a nested update fuction, which updates the animation for each frame in the animation.

        Subplots:
        - images:   Where each batch is plotted with their corresponding label as a title.
                    If the predictions is wrong. The colormap and titlecolor changes.
        
        - weights:  Plots the weight_matricies for each output node, which their corresponding digit as title.
        
        - Cost and Accuracy plots:
                    Graphing the accuracy and cost along the training process.
    """
    lengths = [len(v) for v in data.values()]
    assert all(length == lengths[0] for length in lengths),"Each list must have same value"

    print("Data verified. Commencing animation process\n")
    frames = (len(images) // batch_size) * epochs + 1
    # networks = anim_data['networks']
    # costs = anim_data['costs']
    # accuracy = anim_data['accuracy']
    # predictions = anim_data['predictions']
    # images = anim_data['images']
    # labels = anim_data['labels']

    # Creating the figure and layout
    fig = plt.figure(figsize=(8,12), constrained_layout=True)
    grid = fig.add_gridspec(nrows=5, ncols=1, height_ratios=[1.2, 0.3, 1.5, 0.5, 0.5])

    image_spec = GridSpecFromSubplotSpec(2,5,subplot_spec=grid[0])

    # Grid which holds the images plot
    axes_images = []
    for r in range(2):
        for c in range(5):
            ax = fig.add_subplot(image_spec[r,c])
            ax.set_xticks([])
            ax.set_yticks([])
            axes_images.append(ax)

    weights_spec = GridSpecFromSubplotSpec(2,5,subplot_spec=grid[2])

    # Grid which holds the weights plot
    axes_weights = []
    for r in range(2):
        for c in range(5):
            ax.clear()
            ax = fig.add_subplot(weights_spec[r,c])
            ax.set_xticks([])
            ax.set_yticks([])
            axes_weights.append(ax)

    # Grid which holds the Title
    ax_title_weights = fig.add_subplot(grid[1])
    ax_title_weights.text(0.5,0.5,
                          "Linear classifier weights\n(columns of weight matrix A reshaped to image)",
                          ha = 'center', va = 'center', fontsize='16', weight='bold')
    
    ax_title_weights.set_xticks([])
    ax_title_weights.set_yticks([])
    ax_title_weights.axis('off')

    step = 20
    xticks = [x for x in range(0, frames+1, step)]
    x_val = [x for x in range(frames+1)]


    # Accuracy plot
    ax_accuracy = fig.add_subplot(grid[3])
    ax_accuracy.set_xticklabels([])
    ax_accuracy.set_xticks(xticks)
    ax_accuracy.set_xlim(0, frames)
    ax_accuracy.set_ylabel("Accuracy")
    ax_accuracy.set_ylim(0, 1)
    ax_accuracy.set_yticks([0, 0.5, 1])
    
    # Cost plot
    ax_cost = fig.add_subplot(grid[4])
    ax_cost.set_yticks([0, 0.5, 1])
    ax_cost.set_ylabel("Cost")
    ax_cost.set_ylim(0, 1)
    ax_cost.set_xticks(xticks)
    ax_cost.set_xlim(0, frames)

    # fig.tight_layout()

    # Max accuracy line
    max_accuracy = 0
    max_line = ax_accuracy.axhline(y=0,
                        xmin=0, xmax=len(data['networks'])+1, 
                        c='red', linestyle="--",
                        label=f"{max_accuracy}")
    ax_accuracy.set_title(f"{max_accuracy:.3f}",
                          color='red',va='center', 
                          y = max_accuracy+0.05)
 
    # Initial_graphs
    acc_line = ax_accuracy.plot(x_val[0], data['accuracy'][0], "g-", label="accuracy")[0]
    cost_line = ax_cost.plot(x_val[0], data['costs'][0], "r-", label="cost")[0]
    weight_ims = plot_weights_animation(data['networks'][0], axes=axes_weights)
    image_ims = plot_images_animation(data['images'][0], data['labels'][0], data['predictions'][0], axes=axes_images)

    # for frame in range(frames):
    #     predictions = data['predictions'][frame]
    #     labels = data['labels'][frame]
    #     print(f'Frame: {frame} Predictions and labels for frame: {frame}')
    #     print(predictions)
    #     print(labels)
    #     print()

    def update_animation(frame):
        # Update accuracy and cost lines
        acc_line.set_xdata(x_val[:frame+1])
        acc_line.set_ydata(data['accuracy'][:frame+1])

        cost_line.set_xdata(x_val[:frame+1])
        cost_line.set_ydata(data['costs'][:frame+1])

        # Update max accuracy line and label
        current_max = max(data['accuracy'][:frame+1])
        max_line.set_ydata([current_max, current_max])
        ax_accuracy.set_title(f"{current_max:.3f}", color='red', va='center', y=current_max+0.05)

        # Update weight images
        current_weights = data['networks'][frame][0].T.reshape(10, 28, 28)
        for i, im in enumerate(weight_ims):
            im.set_data(current_weights[i])

        # Update digit images and predictions
        current_images = data['images'][frame]
        current_labels = data['labels'][frame]
        current_preds = data['predictions'][frame]
        for i, ax in enumerate(axes_images):
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
            if current_preds[i] != current_labels[i]:
                ax.imshow(current_images[i], cmap='Reds')
                ax.set_title(f"{int(current_preds[i])}, correct {int(current_labels[i])}", color='red')
            else:
                ax.imshow(current_images[i], cmap='Greys')
                ax.set_title(f"{int(current_preds[i])}")
            
        return [acc_line, cost_line, max_line] + weight_ims + image_ims

    
    fig.colorbar(weight_ims[0], ax=axes_weights, location='left', fraction=0.3, pad=0.02, shrink=0.8, ticks=[])
    anim = animation.FuncAnimation(fig=fig, 
                                   func=update_animation, 
                                   frames=frames,
                                   repeat=False)
    
    # Save file location:
    current_dir = dirname(__file__)
    folder_path = join(current_dir, 'animation_plots')

    # Filenames
    file_path_video = join(folder_path,'training_network.mp4')
    file_path_picture = join(folder_path, 'last_frame.png')
    
    # Saving the animation
    print(f'Saving the animation as training_network.mp4')
    anim.save(file_path_video, writer='ffmpeg', fps=10)

    # Save Last frame
    print(f'Saving the last frame as last_frame')
    update_animation(frames - 1)  
    plt.savefig(file_path_picture)
    plt.show()

if __name__ == "__main__":
    # Final animation parameters
    num = 10000
    epochs = 2
    batch_size = 100

    # Train labels and images
    print('Reading images and labels:')
    labels = mnist.read_labels(file_train_labels)[0:num]
    images = mnist.read_images(file_train_images)[0:num]
    
    data = learn_for_animation(images, labels, epochs, batch_size)
    
    current_dir = dirname(__file__)
    folder_path = current_dir + '\\data'
    file = join(folder_path, 'network_animation_data')

    # Saving the data
    data_saver(file, data)

    print('data saved\nCommencing animation')

    # Loading the data
    data = data_load(file)
    # for i in range(len(data['predictions'])):
    #     print(data['predictions'][i])

    animate_network(data, epochs, batch_size)
    print('Animation saved')
