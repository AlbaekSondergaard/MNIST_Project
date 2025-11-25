"""
Code is commented out, so we could test individual task along the project.
"""
from os.path import dirname, join
import MNIST_Neural_Network as mnist

# Path to the data:
current_dir = dirname(__file__)
folder_path = current_dir + '\\data'

# data files
file_labels = join(folder_path,'t10k-labels-idx1-ubyte.gz')
file_images = join(folder_path,'t10k-images-idx3-ubyte.gz')
file_train_images = join(folder_path,'train-images-idx3-ubyte.gz')
file_train_labels = join(folder_path,'train-labels-idx1-ubyte.gz')
file_mnist_weights = join(folder_path,'mnist_linear.weights')

# # num = 1000
# epochs = 5
# batch_size = 100
# # # Train labels and images
# print('Reading images and labels:')
# labels = mnist.read_labels(file_train_labels)
# images = mnist.read_images(file_train_images)
# mnist.learn(images, labels, epochs, batch_size)

# print('Evaluating trained network on test images...\n')
# network_c = mnist.linear_load('neural_network')
# print('Evaluating Network:\n')
# cost_eval = mnist.evaluate(network_c, mnist.read_images(file_images), mnist.read_labels(file_labels))
# pred_c, cost_c, acc_c = cost_eval
# print(f'Cost: {cost_c}, Accuracy: {acc_c}')

### Group 1 ###
# part 2)
# labels: list[int] = MNIST.read_labels(file_labels)[0:10]
# print(labels)

# part 3)
# images = mnist.read_images(file_images)[0]
# print(images)
# print(f"First picture: {images[0]}\n14th row: {images[0][14]}\n19th column: {images[0][14][19]}")
# print(read_images.__doc__)


# part 4)
# num = 10
# test_labels = mnist.read_labels(file_labels)[0:num]
# test_images = mnist.read_images(file_images)[0:num]
# mnist.plot_images(test_images, test_labels, prediction = [7,2,1,0,4,1,4,9,6,9])

# 1. optional: (missing)

### Group 2 ###
# part 1)
# linear_load(file_mnist_weights)
# network = ([22,22,21,1], [0,1,2])
# file = 'New_Network'
# linear_save(file, network)

# part 2)
images = mnist.read_images(file_images)[0]
labels = mnist.read_labels(file_labels)[0]
vector = mnist.image_to_vector(images)
print(vector)
# print(image)
# print(vector)
# part 3)
# M = [j * [2 for _ in range(1,101)] for j in range(1,11)]
# x = [2 for _ in range(10)]
# b = [10 for _ in range(100)]
# A = multiply(x,M)
# print(f'Length of x:\n{len(x) = }\n')
# print(f'Matrix info:\nRows: {len(M) = }\nColumns: {len(M[0]) = }\n')
# print(A)
# print(f'{len(A) = }')
# matrix = add(A, b)
# print(f'Adding A and b:', len(matrix))

# part 4)
# U = [1,2,3,4]
# V = [3,1,3,2]
# print(mean_square_error(U,V))

# part 5)
# print(argmax([6, 2, 10, 10, 5, 10]))

# part 6)
# print(categorical(3, 10))

# part 7)
# network = linear_load(file_mnist_weights)
# A, b = network
# image = read_images(file_images)[0]
# print(predict(network, image))

# part 8)
# num = 10
# images = read_images(file_images)[0:num]
# labels = read_labels(file_labels)[0:num]
network = mnist.linear_load('neural_network')
image_vectors = [mnist.image_to_vector(image) for image in images]

output = mnist.evaluate(network, images, labels)
print(output)
# predictions, cost, acc = output
# print(cost, acc)
# print(predictions)

# part 9)
# network = mnist.linear_load('neural_network')
# num = 10
# test_labels = mnist.read_labels(file_labels)[0:num]
# test_images = mnist.read_images(file_images)[0:num]
# predictions,_,_ = mnist.evaluate(network,test_images, test_labels)
# mnist.plot_weights(network)

# part 10) 
# network = mnist.linear_load(file_mnist_weights)
# mnist.plot_weights(network)

### Group 3)

# part 1)
# values = list(range(3))
# values = [values, [4,5,6], [2,1,2], [3,5,3]]
# batch_size = 2
# batches = create_batches(values, batch_size)
# print(f'1st batch:\n{batches[0] = }\n\n1st picture in first batch:\n{batches[0][0] = }')


# part 2)
# batches[batchnr.][billed][row][column] = pixel
# images = read_images(file_images)[0:4]
# labels = read_labels(file_labels)[0:4]
# network = linear_load(file_mnist_weights)
# print(predict(network, images[0]))
# print(update(network, images, labels))

# part 3)
# num = 1000
# epochs = 2
# batch_size = 100
# labels = mnist.read_labels(file_train_labels)[0:num]
# images = mnist.read_images(file_train_images)[0:num]
# mnist.learn(images, labels, epochs, batch_size)

# print('Loading trained networks')
# network_a = linear_load('accuracy_network')
# network_c = linear_load('cost_network')

# acc_eval = evaluate(network_a, read_images(file_images), read_labels(file_labels))
# pred_a, cost_a, acc_a = acc_eval
# print(f'Cost: {cost_a}, Accuracy: {acc_a}')

# cost_eval = evaluate(network_c, read_images(file_images), read_labels(file_labels))
# pred_c, cost_c, acc_c = cost_eval
# print(f'Cost: {cost_c}, Accuracy: {acc_c}')

# print(pred_a[0:10])
# print(pred_c[0:10])