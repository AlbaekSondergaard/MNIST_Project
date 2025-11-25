if __name__ == "__main__":
    # Naming the necessary files
    file_labels = 't10k-labels-idx1-ubyte.gz'
    file_images = 't10k-images-idx3-ubyte.gz'
    file_train_images = 'train-images-idx3-ubyte.gz'
    file_train_labels = 'train-labels-idx1-ubyte.gz'
    file_mnist_weights = 'mnist_linear.weights'

    ### Group 1 ###
    # part 2)
    # labels: list[int] = read_labels(file_labels)[0]
    # print(labels)

    # part 3)
    # images = read_images(file_images)[0]
    # print(images)
    # print(f"First picture: {images[0]}\n14th row: {images[0][14]}\n19th column: {images[0][14][19]}")
    # print(read_images.__doc__)
    
    
    # part 4)
    # num = 11
    # test_labels = read_labels(file_labels)[0:num]
    # test_images = read_images(file_images)[0:num]
    # plot_images(test_images, test_labels)

    # 1. optional: (missing)

    ### Group 2 ###
    # part 1)
    # linear_load(file_mnist_weights)
    # network = ([22,22,21,1], [0,1,2])
    # file = 'New_Network'
    # linear_save(file, network)

    # part 2)
    # image = read_images(file_images)[0]
    # print(image_to_vector(image))
    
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
    # network = linear_load(file_mnist_weights)
    # image_vectors = [image_to_vector(image) for image in images]
    
    # output = evaluate(network, image_vectors, labels)
    # predictions, cost, acc = output
    # print(cost, acc)
    # print(predictions)
    
    # part 9)
    # predictions = [7, 2, 1, 0, 4, 1, 4, 9, 6, 9, 4 ,5]
    # num = 12
    # test_labels = read_labels(file_labels)[0:num]
    # test_images = read_images(file_images)[0:num]
    # plot_images_extended(test_images, test_labels, predictions)

    # part 10) 
    # network = linear_load(file_mnist_weights)
    # plot_weights(network)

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
    # epochs = 5
    # batch_size = 100
    # labels = read_labels(file_train_labels)
    # images = read_images(file_train_images)
    # learn(images, labels, epochs, batch_size)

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

    # num = 11
    # test_labels = read_labels(file_labels)[0:num]
    # test_images = read_images(file_images)[0:num]
    # plot_images_extended(test_images, test_labels, [7,7,7,7,7,7,7,7,7,7,7])
    # network_acc = linear_load('accuracy_network')
    # network_cost = linear_load('cost_network')
    # plot_weights(network_acc)
    # plot_weights(network_cost)
    # output1 = evaluate(network_acc, read_images(file_images), read_labels(file_labels))
    # output2 = evaluate(network_cost, read_images(file_images), read_labels(file_labels))
    # predictions1, cost1, acc1 = output1
    # predictions2, cost2, acc2 = output2
    # print(f"Network based on accuracy, {cost1 = }, {acc1 = }")
    # print(f"Network based on cost, {cost2 = }, {acc2 = }")

#%%
# from random import uniform
# row = [uniform(0, 1/784) for _ in range(10)]
# print(row)
# A = [[uniform(0, 1/784) for _ in range(10)] for _ in range(784)]
# print(A)
# print(len(A), len(A[0]))
#%%

### If directory doesn't work
# from os.path import dirname, join
# current_dir = dirname(__file__)
# print(current_dir)
# file = r'19a.csv'
# file_path = join(current_dir, file)
# with open(file_path) as file_a:

#%% til 3.2
# lst = [('A1','b1'), ('A2','b2'), ('A3','b3')]
# lst_eval = [(1,2,5),(2,4,9),(2,2,2)]

# network_eval_acc= max(lst_eval, key=lambda t: t[2])
# idx = lst_eval.index(network_eval_acc)
# network_acc = lst[idx]



# images: list[list[list[int]]] = [[[int.from_bytes(f.read(1)) for _ in range(num_columns)] for _ in range(num_rows)] for _ in range(num_images)]

#%% Plot_images automatic row plots?
# num_images = 14

# print((num_images // 5))
# rows = num_images // 5
# columns = num_images % 5 
# if columns == 0:
#     columns = 5
# else: pass
# print(rows, columns)



#%% Updated to look like 1.4 with some few changes.
# def plot_images_extended(images: list[list[list[int]]], labels: list[int], prediction: list[int]=None):
#     """
#     Returns a plot of a set of images and their corresponding predictions as titles.
#     If prediction is not the same as the image's labels, then title turns red and also prints the right answer as the title.
    
#     Parameters:
#         images: 3-dim list of integers
#         labels (list[int]): A list of corresponding labels to the images.
#         Optional:
#             predictions (list[int]): List of predicted pictures by the network.
    
#     Returns:
#         A plot of subplots in a 1 x 5 grid, with the images in a readable colormap and predictions as their titles.
#     """
#     # Variables:
#     # rows = 2
#     # columns = 5

#     # Creating the figure
#     # fig = plt.figure(figsize=(5.5,3.5), layout="constrained")
#     # spec = fig.add_gridspec(ncols=columns, nrows=rows)

#     # Figure specs
#     plt.suptitle("Handwritten numbers\n with titles based on neural networks answer", weight = 'bold')

#     # Generates correct  number of rows based on number of images
#     _flt = len(images) / 5
#     _int = len(images) // 5
#     rows = _int + 1 if _flt > _int else _int
#     columns = 5

#     # Generating subplots
#     for i in range(len(labels)):
#         plt.subplot(rows, columns, i+1)
#         plt.xticks([]) 
#         plt.yticks([]) 
#         plt.title(labels[i])
#         plt.imshow(images[i], cmap = 'Greys')
#         if prediction:
#             if prediction[i] == labels[i]:
#                 plt.title(prediction[i])
#             else:
#                 # If Prediction is wrong, change title and colormap to stand out.
#                 plt.title(f'{prediction[i]}, correct {labels[i]}', 
#                                 color='red')  
#                 plt.imshow(images[i], cmap = 'Reds')
#     plt.show()
#%%
# scalar = 2
# n = 3
# a = [[1,4,2],[2,5,7],[9,3,6]]
# y = [[3,4,5],[2,7,8],[9,9,6]]
# b = [1134,235,111]
# bd = [scalar_multiplication(scalar, sub(a[i],y[i])) for i in range(n)]

# for i in range(len(bd)):
#     b = sub(b,bd[i])
# print(bd)
# print(b)

# #%%
# L = [(1,2,3),(2,1,2),(1,4,78)]

# tup = min(L, key = lambda t: t[1])
# print(tup)

# #%%
# from random import randint
# images = [i for i in range(6)]
# labels = ['a','b','c','d','e','f']
# pairs = [(images[i],labels[i]) for i in range(6)]
# batches = create_batches(pairs,3)
# print(batches)
# for batch in batches:
#     images = [a for a,_ in batch]
#     labels = [b for _,b in batch]
#     print(images, labels)

#%%
# images = [i for i in range(9)]
# labels = ['a','b','c','d','e','f','g','h','i']
#     # # Saving each network during the learning process. A network is saved after each epoch
# pairs = [(images[i], labels[i]) for i in range(len(labels))]
# print('pairs: ',pairs)
# for j in range(3):
#     batches = create_batches(pairs[:], 3)   # Run batches on copies of pairs
#     print(f'Batches in epoch {j}',batches)
#     for batch in batches:
#         images = [a for a,_ in batch]
#         labels = [b for _,b in batch]
#         print(images, labels)
          
#%%

# epoch = 2

# batches = 2

# bar = '-' * 23

# print(bar)
# for i in range(epoch):
#     epoch_string = f'Commencing Epoch {i+1} of {epoch}'
#     print(epoch_string)
#     print(bar)

#     for j in range(batches):
#         batch_string = f'Batch: {j+1} / {batches}\n'
#         print(batch_string)

#     done_string = f'Epoch {i+1} of {epoch} completed'
#     print(done_string)
#     print(bar)
# print(f'Network trained')

#%%

# def update(network: tuple, images, labels) -> tuple:
#     """doc"""
#     assert len(images) == len(labels), "Number of labels and images must be equal."
    
#     # Setting up variables
#     n: int = len(images)
#     step_size: float = 0.1
#     scalar: float = step_size / (5 * n)
    
#     # Unpacking the network
#     A, b = network

#     # Getting the vectors
#     x = [image_to_vector(images[i]) for i in range(n)] 
#     y = [categorical(labels[i]) for i in range(n)]
#     a = [predict(network, images[i]) for i in range(n)] # culprit
    
#     # Calculating the updated bias-vector
#     bd = [scalar_multiplication(scalar, sub(a[i],y[i])) for i in range(n)]

#     for i in range(len(bd)):
#         b_update = sub(b,bd[i])
    
#     # Calculating the matrix A of size 784 x 10 with row_i = x_i(a-y).
#     Ad: list[list[list[float]]] = [[scalar_multiplication(scalar * x[j][i],sub(a[j],y[j])) for i in range(784)] for j in range(n)]
    
#     A_update = []
#     for row in range(784):                          # Batch_size
#         for i in range(n):
#             row_update = sub(A[row], Ad[i][row])
#         A_update.append(row_update)

#     network_update = (A_update, b_update)
#     return network_update
#%%
