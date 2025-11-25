"""
Disclaimer! The image_guesser is quite sensitive for image inputs, since the contrast on the photo needs to be high, so not too many shadows on the image.
Also the preprocessing works best if you're using a pen with black ink on white paper.

I tried at first to trivialise the way you took a picture, such that it offsets the center of mass to the center of the image.
It didn't work at the start, so I needed to lower my standards for this exercise.
I then eliminated the margin of errors by takin inputs of pictures, which have an aspect ratio of 1:1,
with the number at the center. 

Idea for improvement. Move the com to the center, and reshape the image to a square, then the rest of the code should manage to fix it.
Added the time module, to give suspence to the printouts.

"""
import MNIST_Neural_Network_with_numpy as mnist
from PIL import Image, ImageOps, ImageChops
import numpy as np
from os.path import dirname, join
import time

def preprocess_digit_image(img_path, verbose):
    """Preproccesses a given picture into MNIST format, such that the neural network can guess the number."""
    img = Image.open(img_path).convert("L")
    img = ImageOps.exif_transpose(img)
    img = ImageOps.invert(img)
    # img.show()
    img_r = img.resize((28,28), resample = Image.BILINEAR)

    # img_r.show()
    arr = np.array(img_r)
    # print(arr)
    binary = np.where(arr > 124, 255, 0).astype(np.uint8)
    # print(binary)
    # Find rows and columns with any non-zero (255) values
    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)

    # Crop to content
    cropped = binary[np.ix_(rows, cols)]
    cropped_img = Image.fromarray(cropped).resize((20, 20), Image.BILINEAR) 

    final_img = Image.new("L", (28, 28), 0)
    final_img.paste(cropped_img, ((28 - 20) // 2, (28 - 20) // 2))
    result = np.array(final_img)
    if verbose == True:
        print(result)
    return result
    

if __name__ == "__main__":
    # File path
    current_dir = dirname(__file__)
    folder_path = join(current_dir, "handwritten_digits")
    file_path = join(folder_path, str(input("Filename goes here: ")))
    
    # Network training data
    data_path = join(current_dir, "data")
    file_labels = join(data_path,'t10k-labels-idx1-ubyte.gz')
    file_images = join(data_path,'t10k-images-idx3-ubyte.gz')
    images = mnist.read_images(file_images)
    labels = mnist.read_labels(file_labels)
    
    # Preprocessing the image
    image = preprocess_digit_image(file_path, verbose=False)
    print("Preprocessing your image...")
    time.sleep(0.5)

    # Loading in the network
    network = mnist.linear_load(join(current_dir,'neural_network_numpy'))
    print("Recognizing your number...")
    time.sleep(1)
    _,_,acc = mnist.evaluate(network, images, labels)
    print(f'Based on a neural network trained with \nthe MNIST database of handwritten letters.\nwith an accuracy of {acc*100}%.\n')
    time.sleep(0.5)
    # Guessing the number
    pred,_,_ = mnist.evaluate(network, [image], [6])
    print(f"Your number is {pred[0]}.")