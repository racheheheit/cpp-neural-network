
C++ Neural Network Inference Engine

A custom C++ neural network inference engine designed to explore CPU-level optimization techniques for deep learning workloads, including cache-blocked matrix multiplication, loop reordering, OpenMP parallelization, and INT8 quantization.

The project uses PyTorch for model training and a custom-built C++ engine for inference. It investigates how low-level CPU optimizations, memory locality, parallel execution, and numerical quantization affect neural network inference performance.

⸻

Project Overview:

Deep learning frameworks such as PyTorch provide high-level abstractions for training and deploying neural networks. However, their underlying computations rely on operations such as matrix multiplication, memory access, and activation functions.

This project implements a lightweight neural network inference engine in C++ to investigate these operations at a lower level.

A neural network is first trained using PyTorch. Its learned weights and biases are exported and loaded into the custom C++ engine, which independently performs forward propagation.

Multiple matrix multiplication strategies are implemented and benchmarked to evaluate their computational efficiency. The project also explores INT8 quantization to investigate the trade-off between model accuracy, memory consumption, and inference latency.

Architecture

The project uses a fully connected Multilayer Perceptron (MLP) trained on the MNIST handwritten digit dataset.

Layer	Input Features	Output Features	Activation
Input	784	784	-
Linear Layer 1	784	128	ReLU
Linear Layer 2	128	64	ReLU
Linear Layer 3	64	10	None

The network accepts flattened 28 × 28 grayscale images and produces 10 output logits corresponding to digits 0–9.

Total trainable parameters: 109,386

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
* OpenMP
* Git

Development Environment

* macOS
* Apple Silicon (M2)

⸻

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
│   │   ├── quantized_matrix.h
│   │   ├── quantized_matrix.cpp
│   │   ├── test_matrix.cpp
│   │   ├── test_operations.cpp
│   │   ├── test_engine.cpp
│   │   ├── test_batch_inference.cpp
│   │   └── test_int8.cpp
│   │
│   ├── benchmark/
│   │   ├── matmul_bench.cpp
│   │   ├── layer_bench.cpp
│   │   ├── engine_bench.cpp
│   │   ├── full_network_bench.cpp
│   │   └── quantization_bench.cpp
│   │
│   └── mnist_loader.cpp
│
├── python/
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── export_weights.py
│   ├── test_loader.py
│   ├── export_test_samples.py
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
├── CMakeLists.txt
└── README.md

⸻

1. Dataset Loading — C++

The MNIST dataset is loaded using a custom C++ implementation that reads the IDX binary file format.

The loader:

* Reads image and label files.
* Validates IDX magic numbers.
* Extracts image dimensions and dataset size.
* Converts pixel values into floating-point representations.
* Normalizes pixel intensities to the range [0, 1].
* Supports shuffling and mini-batch generation.

The C++ loader is exposed to Python using pybind11, allowing the PyTorch training pipeline to use the same dataset-loading implementation.

Dataset Dimensions

Parameter	Value
Training Images	60,000
Testing Images	10,000
Image Dimensions	28 × 28
Features per Image	784
Output Classes	10

2. Model Training — PyTorch

The neural network is trained using PyTorch.

Training Configuration

Parameter	Value
Dataset	MNIST
Architecture	784 → 128 → 64 → 10
Optimizer	Adam
Learning Rate	0.001
Loss Function	Cross Entropy
Batch Size	64
Epochs	5

Training Results

Epoch	Training Loss	Training Accuracy
1	0.3411	90.38%
2	0.1436	95.76%
3	0.0961	97.09%
4	0.0718	97.73%
5	0.0549	98.25%

Test Performance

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

The matrix module supports:

* Matrix construction and initialization.
* Element access.
* Naive matrix multiplication.
* Loop-reordered matrix multiplication.
* Cache-blocked matrix multiplication.
* OpenMP-parallelized cache-blocked multiplication.
* Bias addition.
* ReLU activation.

Matrix Multiplication Strategies

Naive Matrix Multiplication

Implements conventional matrix multiplication using nested loops.

Loop-Reordered Matrix Multiplication

Changes the loop ordering to improve memory access patterns and cache locality.

Cache-Blocked Matrix Multiplication

Divides matrix operations into smaller blocks to improve data locality and encourage better CPU cache utilization.

OpenMP-Parallelized Matrix Multiplication

Parallelizes the outer block iteration using OpenMP, allowing multiple CPU threads to process independent output regions.

Different block sizes and execution strategies were benchmarked to investigate their impact on performance.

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

Validation Results — 10,000 Images

Metric	Result
Images Tested	10,000
Mean Absolute Error	6.01 × 10⁻⁷
Maximum Absolute Error	Approximately 7.7 × 10⁻⁶
Prediction Agreement	100%

The extremely small numerical differences demonstrate strong agreement between the original PyTorch model and the custom FP32 C++ implementation.

7. INT8 Quantization

The project implements a custom INT8 quantization pipeline to investigate the impact of reduced numerical precision on neural network inference.

The objective is to reduce weight storage while maintaining classification accuracy.

Quantization Strategy

The implementation includes:

* Per-output-channel weight quantization.
* Dynamic activation quantization.
* INT8 weight and activation representation.
* INT8 × INT8 multiplication.
* INT32 accumulation.
* FP32 dequantization between layers.
* FP32 bias addition and ReLU activation.

Weights are quantized using scaling factors calculated independently for each output channel.

The resulting INT8 weights are stored using signed 8-bit integers.

The current implementation uses a hybrid quantized inference pipeline: matrix multiplication is performed using INT8 operands and INT32 accumulation, while layer outputs are dequantized back to FP32 before subsequent operations.

INT8 Validation Results — 10,000 Images

Metric	FP32	INT8
Test Accuracy	97.56%	97.54%
Prediction Agreement	-	99.92%

Additional numerical results:

Metric	Result
Mean Absolute Error	0.0567253
Maximum Absolute Error	0.347451
Accuracy Difference	0.02 percentage points

The INT8 implementation maintains nearly identical classification accuracy, with 99.92% prediction agreement against the FP32 implementation.

Weight Memory Comparison

Metric	FP32	INT8
Weight Memory	426.5 KB	107.414 KB

Weight memory reduction: 74.815%

The INT8 representation reduces weight storage by approximately 75%, including the storage required for per-output-channel scaling factors.

8. Performance Benchmarking

The engine includes benchmarks for evaluating matrix multiplication, individual network layers, and complete neural network inference.

The FP32 implementation uses cache-blocked matrix multiplication with OpenMP parallelization.

The INT8 implementation currently uses scalar integer matrix multiplication.

FP32 vs INT8 Inference Benchmark

Benchmark configuration:

* Dataset: MNIST
* Test images: 10,000
* Measured iterations: 5
* OpenMP threads: 4 for FP32
* FP32 block sizes: 256, 64, 16
* One warm-up iteration

Results

Metric	FP32 + OpenMP	INT8
Average Latency	114.767 ms	740.650 ms
Median Latency	114.947 ms	735.342 ms
Throughput	86,996.9 images/sec	13,599.1 images/sec
Weight Memory	426.5 KB	107.414 KB

Performance Analysis

The current scalar INT8 implementation is approximately 6.4× slower than the optimized FP32 implementation.

This is primarily attributable to differences in the implementations:

* FP32 benefits from cache-blocked matrix multiplication.
* FP32 uses OpenMP parallel execution.
* INT8 currently uses scalar matrix multiplication.
* Dynamic activation quantization introduces additional processing overhead.
* Each layer requires dequantization before the next layer.

The results demonstrate that reducing numerical precision and memory consumption does not automatically guarantee faster inference.

Hardware-aware integer instructions, SIMD optimization, and parallelized quantized matrix multiplication are potential directions for further improvement.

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
Loop-reordered matrix multiplication	Completed
Cache-blocked matrix multiplication	Completed
OpenMP parallelization	Completed
Bias addition and ReLU	Completed
C++ neural network inference	Completed
PyTorch vs C++ numerical validation	Completed
Full 10,000-image FP32 validation	Completed
INT8 weight quantization	Completed
INT8 activation quantization	Completed
INT32 accumulation	Completed
Full 10,000-image INT8 validation	Completed
FP32 vs INT8 benchmarking	Completed
Memory reduction analysis	Completed

Future Improvements

Potential future directions include:

* SIMD-accelerated INT8 matrix multiplication.
* Parallelized quantized matrix multiplication.
* Hardware-aware integer computation.
* Improved activation quantization strategies.
* Fully integer-only inference.
* More extensive CPU performance profiling.
* Evaluation across different CPU architectures.

⸻

Project Objective

The ultimate goal is to build a lightweight C++ neural network inference engine and investigate how memory locality, CPU parallelism, and numerical quantization affect inference performance.

Rather than relying entirely on high-level deep learning frameworks, this project explores the underlying computational operations and their optimization at the CPU level.

The experimental results demonstrate that:

* Cache-aware computation and parallel execution can substantially improve FP32 inference performance.
* INT8 quantization can reduce weight storage by approximately 75% while preserving classification accuracy.
* Numerical precision, memory efficiency, and execution speed involve important engineering trade-offs.
* Hardware-aware optimization is essential to fully exploit reduced-precision computation.

Three things to check before pushing

1. Project structure: Your actual folder is cpp/benchmark/, not cpp/benchmarks/. I’ve used the singular directory.
2. CMake: Make sure quantized_matrix.cpp is included in your CMake target if you build through CMake.
3. Data files: Don’t commit the entire MNIST dataset or Python virtual environment unnecessarily. Include instructions for downloading the dataset.

