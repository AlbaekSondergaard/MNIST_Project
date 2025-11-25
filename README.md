MNIST Neural Network Project
============================

Authors: Sebastian Albæk Søndergaard & Oliver Rauff, Aarhus University

# Introduction
This project was made as a final project in the course *Introduction to Programming with Scientific Applications*, 
with only three months of coding experience.

Along this project we made a very simple neural network (linear classifier). 
We were given grayscale images of 28 x 28 showing handwritten digits based on the MNIST database, 
which constists of 60000 images to train on and 10000 to test the networks accuracy on.

The final network is saved in the main folder.

# FolderStructure
This project has a couple of subfolders.
* **Data:** Here all the MNIST data is stored, in which the files for the test- and train images and labels are found. 
  Along here is also a file storing the weights of a pretrained neural network, 
  which have been used to test our plots and some functions before we started to create our own.

* **Documentation:** For a lack of better name here is all the previous code, considerations and logs stored in for possible later use or debugging. 
  The Documentation folder was created in the middle of our process, so our earlier thoughts and code is not stored there.

* **animation_plots:** Here is all plots and animation stored. 
  There is also a subfile in there, which consists of the ealiest animations to track our progress with animating the network.

* **handwritten_digits:** Here is images for the **image_guesser.py** stored.

# Files
In the main folder a couple of files can be found, alongside our main code made in python we also have tests and some interactions with our network. 
Worth to mention is the *test-files* aren't in their own folder, since we haven't looked into importing **MNIST_Neural_Network.py** from a different directory. 
We also considered to make a copy of the file, but that'll lead to complications regarding eventually debugging or changes in the code in the future.
Lastly more information about the code is inside every file. This is only an overview of the files and their purpose.

### MNIST_Neural_Network.py
The main code of this project. Here is the code made up from scratch with modules like *gzip*, *json*, *matplotlib.pyplot*. More information in the file.
The code splits up in 3 Groups.

 * Group 1: Focuses on importing the MNIST dataset, where idx-files are opened and manipulated with, such that we can use the labels and images. 
 Lastly we implemented a plot function to see if everything is loaded in correctly.

 * Group 2: Here functions to load and save the linear classifier is created and functions with linear algebra operations is created. 
   In the final parts of this group some more compolicated functions are created to help evaluate each input to the network, such as *predict* and *evaluate*, 
   which is later used for our training algorithm in Group 3. Lastly a *plot_weights* function is being created, 
   such that the final weights for our classifier can be plotted.
 
 * Group 3: Group 3 consists of three functions. *create_batches*, *update* and *learn* 
   Here we batch our images and permutates them, such that the network can be updated in size of the batches. 
   Lastly the *learn* function generates a linear classifier of random uniform values in each entry of the weights-matrix of sizes between [0, 1 / 784]. 
   Then the network is training based on the train-dataset using backpropagation and gradient descent. the network is saved by each epoch, 
   and when the learning algorithm is done the best network is saved, which is evaluated based on the minimum cost.

### MNIST_Neural_Network_with_numpy.py
Almost the same as the latter with the only difference that the code is optimized by implementing numpy, 
such that the calculations and training is much faster

### network_animation.py
Here the learning algortihm and plot functions from the latter is modified, such that the network is saved in a dataset. 
Each entry in the dataset is from each batch, such that we can keep track of the learning process. 
The dataset is then being saved in the **data**-subfolder using *Pickle*, such that there is room for tweaking the animation on a single dataset. 
The animation is then rendered and an image of the last frame is being stored.

### image_guesser.py
The image_guesser preprocesses a given image, which is stored in the **handwritten_digits**-subfolder, and then based on our network guesses the digit on the image. 
The preprocessing is quite sensitive to light and contrast on the image, so here are some suggestions such that the processing works the best way. 

Heres how to use it:
* Use a pen with black ink on white paper.
* Take a picture in 1:1 aspect ratio, with the grid turned on your camera.
* Center your digit in the center square of the grid.
* Take a picture with blitz on and be sure there isn't much reflection on the camera.
* Make sure to draw the digit with broad strokes.
* store your picture in the **handwritten_digits folder**

For reference photos see the test-images in the folder.
When running the image guesser it prompts you for the name of the image and afters prints the guess and accuracy of the network.

### image_draw.py
The image_draw is a GUI and an upgrade of the image_guesser, which is made with tkinter. 
Here it's possible to draw an image on the canvas and press the "Guess" button, 
where the canvas is saved as array and uses the same preprocessing as the image_guesser.

Here it's worth to mention that the preprocessing is still sensitive, but not as much as the image_guesser.
For most optimal output you need to **draw large digits, draw all the way to the border and keep the digit centered.**

### Test-files
#### import_module_test.py
Testing to see if the **MNIST_Neural_Network.py** could be imported as a module.

#### data_saver_test.py
Testing our dataset in the **network_animation.py** to see if a dictionary could be saved and loaded correctly.

#### doctesting.py
A simple file, which runs doctests on our *read_images*, *read_labels* functions and also our functions regarding linear algebra operations.