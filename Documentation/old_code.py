# Getting the pixel value for a picture
images: list[list[list[int]]] = []                      # Contains all images 
for _ in range(num_images):
    image: list[list[int]] = []                         # Contains all values for a single image
    for _ in range(num_rows):
        row: list[int] = []                    # Contains all values for a single row
        for _ in range(num_columns):
            pixel: int = int.from_bytes(f.read(1))
            row.append(pixel)
        image.append(row)
    images.append(image)

### Learn:
# Finding the best network in terms of accuracy for all epochs
eval_max_acc = max(evaluated_networks, key = lambda t: t[2])   # For best acc
idx_a = evaluated_networks.index(eval_max_acc)
network_acc = networks[idx_a]

# Saving the accuracy network
file_acc = 'accuracy_network'
linear_save(file_acc, network_acc)

acc_string = f'Accuracy_Network saved as {file_acc}'
print(acc_string)