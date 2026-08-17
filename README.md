# Digits-Detector-NN

A handwritten digit recognizer written in plain Java, with no ML libraries involved. The network — forward pass, backpropagation, weight updates — is all implemented by hand with arrays and loops. You draw a digit with your mouse and it guesses what it is, live, while you're still drawing.

It started as an exercise in understanding how neural networks work by building one without a framework doing the math for you.

## Demo

A recording of the digit recognizer running: you draw on a 28x28 grid and the network updates its guess in real time, with a confidence bar for each digit 0-9.

<video src="https://github.com/EldarKusdavletov/Digits-Detector-NN/raw/main/NN%20Digits.mov" controls width="700">
  <a href="./NN%20Digits.mov">Download NN Digits.mov</a>
</video>

(If the video doesn't play inline, [download it directly](./NN%20Digits.mov).)

## What's here

- **A fully-connected neural network from scratch** (`NeuralNetwork.java`), written with core Java only — no dependencies, no matrix library. Layer sizes are configurable, so the same class runs both the digit network and a smaller demo network.
- **The actual MNIST dataset** — 60,000 labeled 28x28 digit images, included as individual PNGs under `data/train/`.
- **A drawing canvas** (`FormDigits.java`) — a Swing window where you draw a digit and watch the network classify it frame by frame as you go. The brush uses a soft, inverse-square falloff around the cursor rather than a hard on/off pixel, so strokes look closer to what the network was trained on.
- **A second, simpler demo** (`FormDots.java`) — a 2D playground where you place points of two colors and the network learns to separate them live, painting the background to show its decision boundary. Useful for building intuition before jumping into 784-dimensional digit images.

No Maven, no Gradle, no external dependencies — just `.java` files and a JDK.

## How the network works

### Architecture

```
Input       Hidden 1     Hidden 2     Hidden 3     Output
 784    →     512     →    128     →    32      →    10
(pixels)    (sigmoid)    (sigmoid)   (sigmoid)   (digit 0-9)
```

Each 28x28 training image is flattened into a 784-value vector, with pixel values normalized to 0-1. The three hidden layers use sigmoid activation. The output layer has 10 neurons, one per digit — whichever fires highest is the prediction. Weights and biases start out randomly initialized between -1 and 1.

The number of layers and their sizes aren't hardcoded — `NeuralNetwork`'s constructor takes a variable-length list of sizes, which is why the same class also runs the small 2-5-5-2 network in the `FormDots` demo.

### Training

`Main.java` does the training:

1. Loads all 60,000 MNIST images from `data/train/`, reading each image's label out of its filename (`000000-num5.png` → label `5`).
2. Runs 1,000 epochs, each made up of a mini-batch of 100 randomly sampled images.
3. For each sample, feeds it forward, compares the output against a one-hot target vector, tracks squared error, and runs backpropagation to update the weights.
4. Prints accuracy and error per epoch to the console.
5. Once training is done, opens the `FormDigits` canvas with the trained network.

### Backpropagation

`NeuralNetwork.backpropagation()` computes the output error against the target, then works backward through each layer computing gradients (scaled by the learning rate), weight deltas, and propagating error back using the transposed weight matrix — standard backprop, written out in nested loops instead of matrix operations.

## Project structure

```
Digits-Detector-NN/
├── src/
│   ├── Main.java              # Loads MNIST, trains the network, opens the GUI
│   ├── NeuralNetwork.java     # Feedforward + backpropagation
│   ├── Layer.java             # A layer's neurons, biases, and weights
│   ├── FormDigits.java        # Drawing canvas with live predictions
│   ├── FormDots.java          # 2D point-classification demo
│   └── Point.java             # (x, y, class) struct used by FormDots
├── data/
│   └── train/                 # 60,000 labeled MNIST images (28x28 PNGs)
├── NN Digits.mov              # Demo video
└── README.md
```

## Running it

No build system — just a JDK.

```bash
cd src
javac *.java
java Main
```

By default this trains on the full MNIST set (1,000 epochs) and then opens the drawing canvas, so expect a wait before the window appears. If you'd rather skip straight to the simpler demo, open `Main.java` and swap `digits();` for `dots();` in `main()` — no training data or wait required.

### Drawing canvas controls

| Input | Action |
|---|---|
| Left click + drag | Draw |
| Right click + drag | Erase |
| Space | Clear the canvas |

The bar chart on the right shows the network's confidence per digit; the current top guess is highlighted in red.

### Dots playground controls

| Input | Action |
|---|---|
| Left click | Place a point of class A (green) |
| Right click | Place a point of class B (blue) |

The background continuously repaints to show the network's current decision boundary.

## About the dataset

`data/train/` holds the full MNIST training set — 60,000 grayscale 28x28 PNGs. There's no separate label file; each filename encodes its own label:

```
NNNNNN-numX.png
       └─ digit label (0-9)
```

This keeps things self-contained: no IDX file parsing, no label file to keep in sync with the images.
