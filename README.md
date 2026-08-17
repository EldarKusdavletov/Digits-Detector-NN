# Digits-Detector-NN

A handwritten digit recognizer written in plain Java. No TensorFlow, no PyTorch, no math library doing the heavy lifting. The forward pass, backpropagation, and weight updates are all implemented by hand with arrays and loops. Draw a digit with your mouse and watch it get recognized live, while you're still drawing.

This was built to actually understand how a neural network learns, by writing the whole thing from the ground up instead of calling a framework.

## Demo

Draw on a 28x28 grid and watch the network update its guess in real time, with a confidence bar for every digit from 0 to 9.

https://github.com/user-attachments/assets/d5f04890-8089-4695-89d0-6d98b080e6f0

(If the video doesn't play inline, [download it directly](./NN%20Digits.mov).)

## What's here

- **A fully-connected neural network built from scratch** (`NeuralNetwork.java`). Pure core Java, no dependencies, no matrix library. Layer sizes are fully configurable, so the same class powers both the digit recognizer and a much smaller demo network.
- **The real MNIST dataset.** 60,000 labeled 28x28 digit images, included right in the repo as individual PNGs under `data/train/`.
- **A live drawing canvas** (`FormDigits.java`). A Swing window where you draw a digit and the network classifies it frame by frame as you go. The brush uses a soft, inverse-square falloff around the cursor instead of a hard on/off pixel, so strokes look like actual pencil marks and match what the network was trained on.
- **A second, simpler demo** (`FormDots.java`). A 2D playground where you place points of two colors with your mouse and watch the network learn to separate them live, painting the background to show its decision boundary as it updates. A good way to see the network think before jumping into 784 dimensions of digit pixels.

No Maven, no Gradle, no external dependencies. Just `.java` files and a JDK.

## How the network works

### Architecture

```
Input       Hidden 1     Hidden 2     Hidden 3     Output
 784    ->    512     ->   128     ->   32      ->    10
(pixels)    (sigmoid)    (sigmoid)   (sigmoid)   (digit 0-9)
```

Each 28x28 training image gets flattened into a 784-value vector, with every pixel normalized to a 0 to 1 range. The three hidden layers all use sigmoid activation. The output layer has 10 neurons, one per digit, and whichever one fires highest is the prediction. Weights and biases start out randomly initialized between -1 and 1.

Layer count and size aren't hardcoded anywhere. `NeuralNetwork`'s constructor takes a variable-length list of sizes, so the exact same class also drives the small 2 to 5 to 5 to 2 network behind the `FormDots` demo.

### Training

`Main.java` handles training, step by step:

1. Loads all 60,000 MNIST images from `data/train/`, reading each label straight out of the filename (`000000-num5.png` maps to label `5`).
2. Runs 1,000 epochs, each made of a mini-batch of 100 randomly sampled images.
3. For every sample: feeds it forward, compares the output against a one-hot target vector, tracks squared error, and runs backpropagation to update every weight.
4. Prints accuracy and error to the console every epoch, so you can watch the network improve as it trains.
5. Once training finishes, opens the `FormDigits` canvas with the freshly trained network ready to go.

### Backpropagation

`NeuralNetwork.backpropagation()` computes the output error against the target vector, then works backward through every layer: computing gradients scaled by the learning rate, computing weight deltas, and propagating error back through the transposed weight matrix. Standard backprop, written out in nested loops instead of matrix operations.

## Project structure

```
Digits-Detector-NN/
├── src/
│   ├── Main.java              # Loads MNIST, trains the network, opens the GUI
│   ├── NeuralNetwork.java     # Feedforward and backpropagation
│   ├── Layer.java             # A layer's neurons, biases, and weights
│   ├── FormDigits.java        # Drawing canvas with live predictions
│   ├── FormDots.java          # 2D point classification demo
│   └── Point.java             # (x, y, class) struct used by FormDots
├── data/
│   └── train/                 # 60,000 labeled MNIST images (28x28 PNGs)
├── NN Digits.mov              # Demo video
└── README.md
```

## Running it

No build system needed, just a JDK.

```bash
cd src
javac *.java
java Main
```

By default this trains on the full MNIST set for 1,000 epochs before opening the drawing canvas, so expect a short wait before the window shows up. If you want to skip straight to the simpler demo, open `Main.java` and swap `digits();` for `dots();` inside `main()`. No training data or wait required for that one.

### Drawing canvas controls

| Input | Action |
|---|---|
| Left click + drag | Draw |
| Right click + drag | Erase |
| Space | Clear the canvas |

The bar chart on the right shows the network's confidence for every digit, with the current top guess highlighted in red.

### Dots playground controls

| Input | Action |
|---|---|
| Left click | Place a point of class A (green) |
| Right click | Place a point of class B (blue) |

The background keeps repainting to show the network's current decision boundary as you add more points.

## About the dataset

`data/train/` holds the full MNIST training set: 60,000 grayscale 28x28 PNGs. There's no separate label file. Each filename carries its own label:

```
NNNNNN-numX.png
       label is X (0 to 9)
```

That keeps the whole project self-contained. No IDX file parsing, no label file to keep in sync with the images, everything needed is right there in the filenames.

## Future work

There is an idea to implement live inference during drawing.
