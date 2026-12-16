C++ Neural Network Inference Engine

A custom C++ neural network inference engine designed to explore CPU-level optimisation techniques for deep learning workloads, including cache-blocked matrix multiplication, parallel execution, and INT8 quantisation.

The project uses PyTorch for model training and a custom-built C++ engine for inference. The objective is to understand how low-level CPU optimisations can improve neural network inference performance while maintaining numerical accuracy.

⸻

Project Overview

Deep learning frameworks such as PyTorch provide high-level abstractions for training and deploying neural networks. However, their underlying computation involves operations such as matrix multiplication, memory access, and activation functions.

This project implements a lightweight neural network inference engine in C++ to investigate these operations at a lower level.

A neural network is first trained using PyTorch. Its learned weights and biases are exported and loaded into the custom C++ engine, which independently performs forward propagation.

Different matrix multiplication strategies will subsequently be benchmarked to evaluate their computational efficiency.

Architecture

The project uses a fully connected Multilayer Perceptron (MLP) trained on the MNIST handwritten digit dataset.

Layer	Input Features	Output Features	Activation
Input	784	784	-
Linear Layer 1	784	128	ReLU
Linear Layer 2	128	64	ReLU
Linear Layer 3	64	10	None

The network accepts flattened 28 × 28 grayscale images and produces 10 output logits corresponding to digits 0–9.

Technology Stack

Languages

* C++
* Python

Libraries and Tools

* PyTorch
* NumPy
* pybind11
* CMake
* Clang / LLVM
* OpenMP (planned)

Development Environment

* macOS
* Apple Silicon (M2)

Project Structure

nn-engine/
│
├── cpp/
│   ├── bindings/
│   │   └── bindings.cpp
│   │
│   ├── engine/
│   │   ├── matrix.h
│   │   ├── matrix.cpp
│   │   ├── neural_network.h
│   │   ├── neural_network.cpp
│   │   ├── test_matrix.cpp
│   │   ├── test_operations.cpp
│   │   ├── test_engine.cpp
│   │   └── test_batch_inference.cpp
│   │
│   ├── benchmarks/
│   │   └── matmul_bench.cpp
│   │
│   └── mnist_loader.cpp
│
├── python/
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── export_weights.py
│   ├── test_loader.py
│   ├── export_test_sample.py
│   ├── export_test_batch.py
│   └── compare_outputs.py
│
├── data/
│   └── MNIST/
│       └── raw/
│
├── models/
│   └── trained_weights/
│       ├── mnist_model.pth
│       ├── network.0.weight.txt
│       ├── network.0.bias.txt
│       ├── network.2.weight.txt
│       ├── network.2.bias.txt
│       ├── network.4.weight.txt
│       └── network.4.bias.txt
│
├── build/
├── CMakeLists.txt
└── README.md

1. Dataset Loading — C++

The MNIST dataset is loaded using a custom C++ implementation that reads the IDX binary file format.

The loader:

* Reads image and label files.
* Validates IDX magic numbers.
* Extracts image dimensions and dataset size.
* Converts pixel values into floating-point representations.
* Normalises pixel intensities to the range [0, 1].
* Supports shuffling and mini-batch generation.

The C++ loader is exposed to Python using pybind11, allowing the PyTorch training pipeline to use the same dataset-loading implementation.

Dataset dimensions:

* Training images: 60,000
* Testing images: 10,000
* Image dimensions: 28 × 28
* Features per image: 784

2. Model Training — PyTorch

The neural network is trained using PyTorch.

Training configuration:

Parameter	Value
Dataset	MNIST
Architecture	784 → 128 → 64 → 10
Optimiser	Adam
Learning Rate	0.001
Loss Function	Cross Entropy
Batch Size	64
Epochs	5

Training Results:

Epoch	Training Loss	Training Accuracy
1	0.3411	90.38%
2	0.1436	95.76%
3	0.0961	97.09%
4	0.0718	97.73%
5	0.0549	98.25%

Test Performance:

Metric	Result
Test Loss	0.0806
Test Accuracy	97.56%

The trained model is saved as a PyTorch state dictionary.

3. Weight Export and Transfer

The trained weights and biases are exported from PyTorch using NumPy.

The exported parameters are:

* First layer: 128 × 784 weights and 128 biases.
* Second layer: 64 × 128 weights and 64 biases.
* Third layer: 10 × 64 weights and 10 biases.

An important implementation detail is the difference in matrix orientation.

PyTorch stores linear layer weights in the shape:

[out_features, in_features]

The C++ engine uses matrices arranged as:

[in_features, out_features]

Therefore, the weights are transposed during loading into the C++ engine.

This ensures that the custom implementation performs the same mathematical operations as the original PyTorch model.

4. Custom C++ Matrix Engine

A Matrix class has been implemented using a row-major contiguous std::vector<float> representation.

The matrix module currently supports:

* Matrix construction and initialisation.
* Element access.
* Naive matrix multiplication.
* Cache-blocked matrix multiplication.
* Bias addition.
* ReLU activation.

Matrix Multiplication Strategies

Naive Matrix Multiplication

Implements conventional matrix multiplication using nested loops.

Cache-Blocked Matrix Multiplication

Divides matrix operations into smaller blocks to improve data locality and encourage better CPU cache utilisation.

The current blocked implementation uses a configurable block size, with 32 used by the neural network’s forward pass.

These implementations will serve as the foundation for subsequent performance experiments.

5. Custom Neural Network Inference — C++

The NeuralNetwork class reconstructs the trained MLP using the exported parameters.

It implements:

* Weight loading.
* Forward propagation.
* Bias addition.
* ReLU activation.
* Digit prediction using argmax.

The forward pass performs:

Input
  |
  v
784 → 128
  |
 ReLU
  |
  v
128 → 64
  |
 ReLU
  |
  v
64 → 10
  |
  v
Output Logits
  |
  v
Argmax Prediction

The implementation uses custom C++ matrix multiplication rather than PyTorch operations.

6. Numerical Validation

To verify the correctness of the custom C++ inference engine, identical MNIST inputs are passed through both the original PyTorch model and the C++ implementation.

Their output logits are compared numerically.

Validation Results — 100 Images

Metric	Result
Images Tested	100
Mean Absolute Error (MAE)	5.706999 × 10⁻⁷
Maximum Absolute Error	2.9 × 10⁻⁶
Prediction Agreement	100%

Mean Absolute Error:

MAE = (1/N) × Σ |PyTorch Output − C++ Output|

Maximum Absolute Error:

Maximum Absolute Error = max |PyTorch Output − C++ Output|

All 100 images produced identical predicted classes across both implementations.

The extremely small numerical differences demonstrate strong agreement between the two implementations on the tested batch.

⸻

Current Development Status

Component	Status
MNIST IDX dataset loader in C++	Completed
Python-C++ integration using pybind11	Completed
MLP architecture in PyTorch	Completed
Model training and evaluation	Completed
Trained weight export	Completed
C++ Matrix implementation	Completed
Naive matrix multiplication	Completed
Cache-blocked matrix multiplication	Implemented
Bias addition and ReLU	Completed
C++ neural network inference	Completed
Single-image numerical validation	Completed
100-image numerical validation	Completed
Full 10,000-image validation	Upcoming
Kernel performance benchmarking	Upcoming
OpenMP parallelisation	Upcoming
INT8 quantisation	Upcoming

Roadmap

Phase 1 — Foundation

* Implement MNIST loader in C++.
* Integrate C++ loader with Python using pybind11.
* Train an MLP using PyTorch.
* Export trained weights.

Phase 2 — C++ Inference Engine

* Implement custom Matrix class.
* Implement naive matrix multiplication.
* Implement cache-blocked matrix multiplication.
* Implement bias addition and ReLU.
* Implement neural network forward propagation.
* Implement prediction.
* Validate C++ output against PyTorch on 100 images.

Phase 3 — Performance Optimisation

* Validate numerical correctness across all 10,000 test images.
* Benchmark naive matrix multiplication.
* Benchmark loop-reordered multiplication.
* Benchmark cache-blocked multiplication.
* Experiment with different block sizes.
* Implement OpenMP parallelisation.
* Compare single-threaded and multithreaded performance.

Phase 4 — Quantisation

* Implement INT8 weight quantisation.
* Implement activation quantisation.
* Introduce INT32 accumulation.
* Implement requantisation.
* Measure accuracy degradation.
* Benchmark INT8 against FP32 inference.

Phase 5 — Final Evaluation

* Compare latency and throughput.
* Analyse memory consumption.
* Evaluate speedup across kernel implementations.
* Document experimental findings.
* Prepare performance visualisations.

⸻

Project Objective

The ultimate goal is to build a lightweight C++ neural network inference engine and investigate how memory locality, CPU parallelism, and numerical quantisation affect inference performance.

Rather than relying entirely on high-level deep learning frameworks, this project explores the underlying computational operations and their optimisation at the CPU level.