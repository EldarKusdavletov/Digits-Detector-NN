# Digits Detector NN

A lightweight Java implementation of a feedforward neural network intended for handwritten digit classification (0-9) using 28×28 grayscale images.

This repository currently contains:

- A core neural network implementation (`NeuralNetwork`, `Layer`)
- Dataset assets in `data/train` (60,000 PNG images)
- An application entry point scaffold (`Main`) prepared for end-to-end training/inference integration

## Showcase Video

> Quick visual overview of the dataset and the intended model pipeline used by this project.

<video src="assets/digits-detector-showcase.mp4" controls width="960"></video>

If your markdown viewer does not render the embedded player, open the file directly:  
[`assets/digits-detector-showcase.mp4`](assets/digits-detector-showcase.mp4)

## Project Goals

- Build a neural network from scratch in Java without ML frameworks
- Train the model to classify handwritten digits
- Keep the codebase educational, transparent, and easy to extend

## Repository Structure

```text
Digits-Detector-NN/
├── data/
│   └── train/                  # 60,000 labeled PNG images
├── src/
│   ├── Main.java               # Entry point and run-mode scaffolding
│   ├── Layer.java              # Layer data structure (neurons, weights, biases, gradients)
│   └── NeuralNetwork.java      # Forward/backward propagation implementation
└── README.md
```

## Dataset Summary

Training images are named in the format:

`{index}-num{digit}.png`

Example: `000023-num1.png` means the image label is digit `1`.

Key properties:

- Total images: **60,000**
- Image size: **28×28**
- Color format: **8-bit grayscale PNG**
- Number of classes: **10** (digits `0` to `9`)

Class distribution:

| Digit | Count |
|------:|------:|
| 0 | 5,923 |
| 1 | 6,742 |
| 2 | 5,958 |
| 3 | 6,131 |
| 4 | 5,842 |
| 5 | 5,421 |
| 6 | 5,918 |
| 7 | 6,265 |
| 8 | 5,851 |
| 9 | 5,949 |

## Architecture Overview

### `Layer`

Each layer stores:

- `neurons[]` – activations
- `biases[]` – per-neuron bias values
- `weights[][]` – connections to the next layer
- `gradient[]` – backpropagated gradient values

### `NeuralNetwork`

Implements:

- Random initialization of weights and biases in `[-1, 1]`
- Forward propagation with sigmoid activation
- Backward propagation with gradient computation and parameter updates

The current code is designed to support configurable dense-layer topologies through:

```java
new NeuralNetwork(learningRate, layerSize1, layerSize2, ..., outputSize);
```

## How the Model Pipeline Works

At a high level, the intended flow is:

1. Load labeled 28×28 training images from `data/train`
2. Convert each image to an input vector of length 784
3. Build a one-hot target vector for labels 0-9
4. Run forward propagation to obtain output activations
5. Run backward propagation to update weights and biases
6. Repeat over multiple epochs
7. Use final output neuron activations to predict the digit class

## Current Implementation Status

Implemented:

- ✅ Core network data structures
- ✅ Forward propagation
- ✅ Backward propagation

Not implemented yet (scaffold/TODO):

- ⚠️ `Main.digitsRun()` training loop
- ⚠️ `NeuralNetwork.train(...)` orchestration method
- ⚠️ Data loader + normalization pipeline in Java
- ⚠️ Model evaluation metrics and reporting

This means the repository currently provides the neural-network core mechanics and project skeleton, but not a complete runnable training/inference application.

## Build and Run

This project is plain Java source without Maven/Gradle configuration.

Compile:

```bash
javac src/*.java
```

Run:

```bash
java -cp src Main
```

At the moment, execution succeeds but does not train/evaluate because `digitsRun()` is still empty.

## Suggested Next Steps

- Implement image loading and pixel normalization (0-1)
- Implement one-hot label encoding from file names
- Complete `train(...)` and `digitsRun()` loops
- Add train/validation split and accuracy tracking
- Persist/load model weights for reuse

## Why This Project Is Useful

This repository is a strong educational base for understanding how dense neural networks work internally, especially:

- matrix-like weight operations without hidden framework abstractions
- propagation/gradient flow through layers
- practical constraints of building ML pipelines from scratch in Java

It is ideal for learning and iterative extension toward a complete handwritten-digit detector.
