import tkinter as tk
from PIL import Image, ImageOps, ImageDraw
import numpy as np
from os.path import dirname, join

import MNIST_Neural_Network_with_numpy as mnist

# Current directory
current_dir = dirname(__file__)

class DrawNumbers():

    def __init__(self):
        # Canvas width and height
        canvas_w = 100
        canvas_h = 100

        # Root and Title
        self.root = tk.Tk()
        self.root.title('MNIST Number Guesser')
        self.root.geometry('300x200')
        self.root.resizable(False, False)
        # Pillow image
        self.image = Image.new("L", (canvas_w, canvas_h), color=255)  # white background
        self.draw = ImageDraw.Draw(self.image)

        # # Quit Button
        # self.quit_button = tk.Button(self.root, text='Quit', command=self.do_quit)
        # self.quit_button.grid(row=0, column=0, sticky='EW')

        # # Clear Button
        # self.clear_button = tk.Button(self.root, text='Clear', command=self.clear_canvas)
        # self.clear_button.grid(row=0, column=1,sticky='EW')
        
        # # test
        # self.test_button = tk.Button(self.root, text='Guess', command=self.guess_the_image)
        # self.test_button.grid(row=1, column=1,sticky='EW')
        
        # self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        # Canvas
        self.canvas = tk.Canvas(self.root, width=canvas_w, height=canvas_h,   # Default is 100 x
                                     background='white')
        self.canvas.grid(row=2, column=0, sticky="")

        # label
        self.label = tk.Label(self.root, 
                            text=f'Let me guess the number', 
                            anchor="center",
                            font=('Helvetica', '16', 'bold italic'),
                            justify="center")
        self.label.grid(row=1, column=0, sticky="EW")
        # Drawing status
        self.drawing = False
        
        # Bindings
        self.canvas.bind('<ButtonPress-1>', self.start_drawing)
        self.canvas.bind('<ButtonRelease-1>', self.stop_drawing)
        self.canvas.bind('<B1-Motion>', self.draw_on_canvas)
        self.create_menu()

    def create_menu(self):

        menubar = tk.Menu(self.root)
        menubar.add_command(label='Quit!', command=self.do_quit)
        menubar.add_command(label="Clear Canvas", command=self.clear_canvas)
        menubar.add_command(label="Guess", command=self.guess_the_image)

        self.root.config(menu=menubar)  # Show menubar

    # Drawing functions
    def toggle_drawing(self, event):
        self.drawing_enabled = not self.drawing_enabled
        print("Drawing Enabled:", self.drawing_enabled)

    def start_drawing(self, event):
        self.drawing = True

    def stop_drawing(self, event):
        self.drawing = False

    def draw_on_canvas(self, event):
        RADIUS = 4
        if not self.drawing:
            return
        x = event.x
        y = event.y
        self.canvas.create_oval((x - RADIUS, y - RADIUS, x + RADIUS, y + RADIUS), fill="black")
        
        # draw on pillow image
        self.draw.ellipse((x - RADIUS, y - RADIUS, x + RADIUS, y + RADIUS), fill=0)  # 0 = black

    # Canvas functions
    def clear_canvas(self):
        self.canvas.delete("all")
        self.image.paste(255, [0, 0, self.image.size[0], self.image.size[1]])  # fill with white again
        self.label.config(text='Let me guess the number')

    def get_canvas_as_array(self):
        # Resize to 20x20
        img_resized = self.image.resize((20, 20), resample=Image.BILINEAR)
        img_invert = ImageOps.invert(img_resized)
        arr = np.array(img_invert)
        return arr
    
    def guess_the_image(self):

        arr = self.get_canvas_as_array()

        cropped_img = Image.fromarray(arr)
        final_img = Image.new("L", (28, 28), 0)
        final_img.paste(cropped_img, ((28 - 20) // 2, (28 - 20) // 2))
        np.set_printoptions(linewidth=np.inf)
        result = np.array(final_img)
        # print(result)
        network = mnist.linear_load(join(current_dir,'neural_network_numpy'))
        pred,_,_ = mnist.evaluate(network, [result],[6])

        label_string = f"Your number is {pred[0]}"
        self.label.config(text=label_string)

    def do_quit(self):
        self.root.quit()
        self.root.destroy()

    def run(self):
        self.root.mainloop()

gui = DrawNumbers()
gui.run()