# C++ Neural Network Inference Engine

A from-scratch C++ inference engine for an MNIST MLP, built to explore CPU-level optimization: cache-aware matrix multiplication, OpenMP parallelism, and INT8 quantization. Models are trained in PyTorch and run by a custom C++ engine, validated against PyTorch on all 10,000 test images.

## Results at a Glance

| Area | Result |
|---|---|
| FP32 correctness vs PyTorch (10,000 images) | 100% prediction agreement, mean abs. error 6.01 × 10⁻⁷ |
| PyTorch test accuracy | 97.56% |
| INT8 test accuracy | 97.54% (0.02 pp drop), 99.92% agreement with FP32 |
| Weight memory | 426.5 KB (FP32) → 107.4 KB (INT8), **74.8% smaller** |
| FP32 + OpenMP inference (10,000 images, 4 threads) | 114.8 ms average, ~87,000 images/sec |
| Scalar INT8 inference (10,000 images) | 740.7 ms average, ~13,600 images/sec |

The INT8 path is **6.4× slower** than the optimized FP32 path because it is not yet vectorized or parallelized. See [Performance Analysis](#4-performance-benchmarking) for the reasons and the planned fixes.

**Environment:** macOS, Apple Silicon (M2), Apple Clang, OpenMP via Homebrew `libomp`.
<!-- Add here: core count (performance/efficiency) and L1/L2 cache sizes from `sysctl hw.ncpu hw.perflevel0.l1dcachesize hw.perflevel0.l2cachesize` -->

---

## Contents

1. [Architecture and Pipeline](#1-architecture-and-pipeline)
2. [Build and Run](#2-build-and-run)
3. [Numerical Validation](#3-numerical-validation)
4. [Performance Benchmarking](#4-performance-benchmarking)
5. [INT8 Quantization](#5-int8-quantization)
6. [Matrix Multiplication Kernels](#6-matrix-multiplication-kernels)
7. [Project Structure](#7-project-structure)
8. [Limitations and Future Work](#8-limitations-and-future-work)

---

## 1. Architecture and Pipeline

```
PyTorch training  ->  export weights (.txt)  ->  C++ engine (FP32 / INT8)  ->  validate vs PyTorch
```

**Model:** a fully connected MLP trained on MNIST (109,386 trainable parameters).

| Layer | Input | Output | Activation |
|---|---|---|---|
| Linear 1 | 784 | 128 | ReLU |
| Linear 2 | 128 | 64 | ReLU |
| Linear 3 | 64 | 10 | None (logits) |

**Training (PyTorch):** Adam, learning rate 0.001, cross-entropy loss, batch size 64, 5 epochs.

| Epoch | Train Loss | Train Accuracy |
|---|---|---|
| 1 | 0.3411 | 90.38% |
| 2 | 0.1436 | 95.76% |
| 3 | 0.0961 | 97.09% |
| 4 | 0.0718 | 97.73% |
| 5 | 0.0549 | 98.25% |

Test loss 0.0806, test accuracy **97.56%**.

**Dataset loading:** a custom C++ IDX reader validates magic numbers, reads image/label files, normalizes pixels to [0, 1], and supports shuffling and mini-batches. It is exposed to Python with pybind11, so the PyTorch training pipeline uses the same loader.

**Weight transfer:** PyTorch stores linear weights as `[out_features, in_features]`, while the C++ engine uses `[in_features, out_features]`, so weights are transposed when loaded.

**Inference (C++):** the `NeuralNetwork` class loads the exported weights and runs forward propagation (matmul, bias, ReLU) followed by argmax. No PyTorch code is used at inference time.

---

## 2. Build and Run

**Prerequisites (macOS):**

```bash
xcode-select --install
brew install cmake libomp
python3 -m venv venv && source venv/bin/activate
pip install torch torchvision numpy matplotlib
```

**1. Get MNIST** (raw IDX files into `data/MNIST/raw/`):

```bash
python3 -c "from torchvision import datasets; datasets.MNIST('data', download=True)"
```

**2. Train and export weights:**

```bash
python3 python/train.py
python3 python/export_weights.py
```

**3. Build the C++ code:**

```bash
cmake -S . -B build
cmake --build build
```

**4. Run validation and benchmarks:**

<!-- Replace the executable names below with your real CMake targets / output paths -->
```bash
./build/<validation_executable>      # FP32 vs PyTorch, 10,000 images
./build/<int8_validation_executable> # INT8 accuracy and agreement
./build/<full_network_bench>         # FP32+OpenMP vs INT8 latency
```

Compiler flags used for OpenMP on Apple Clang:
`-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib -lomp`

The `ld` warning that libomp was built for a newer macOS version is harmless.

---

## 3. Numerical Validation

Identical MNIST inputs are passed through the PyTorch model and the C++ FP32 engine, and the output logits are compared.

| Metric | Result |
|---|---|
| Images tested | 10,000 |
| Mean absolute error | 6.01 × 10⁻⁷ |
| Maximum absolute error | ~7.7 × 10⁻⁶ |
| Prediction agreement | 100% |

---

## 4. Performance Benchmarking

### FP32 + OpenMP vs INT8 (full network)

Configuration: 10,000 MNIST test images, 5 measured iterations after 1 warm-up, 4 OpenMP threads for FP32, FP32 block sizes 256, 64 and 16.

| Metric | FP32 + OpenMP | INT8 (scalar) |
|---|---|---|
| Average latency | 114.767 ms | 740.650 ms |
| Median latency | 114.947 ms | 735.342 ms |
| Throughput | 86,996.9 images/sec | 13,599.1 images/sec |
| Weight memory | 426.5 KB | 107.414 KB |

### Performance Analysis

The current INT8 implementation is about **6.4× slower** than FP32. This is a property of the implementation, not of INT8 itself:

- FP32 uses cache blocking and OpenMP; INT8 uses a scalar, single-threaded matmul.
- Activations are quantized dynamically on every layer, which adds overhead.
- Each layer's INT32 output is dequantized to FP32 before the next layer.

Lower precision saves memory but does not make inference faster on its own. It needs hardware-aware kernels (SIMD/NEON integer instructions, parallelism) to pay off.

### Standalone matmul benchmark (double precision)

A separate benchmark (`cpp/benchmark/matmul_bench.cpp`) compares four strategies on square matrices. Times are in milliseconds from a single run on the M2; numbers vary noticeably between runs.

**N = 1024, block size 64**

| Strategy | Time (ms) | Speedup vs naive |
|---|---|---|
| Naive (i-j-k) | 2095.7 | 1× |
| Loop-reordered (i-k-j) | 269.6 | 7.8× |
| Cache-blocked | 384.2 | 5.5× |
| Blocked + OpenMP | 64.6 | 32.4× |

**N = 2048**

| Block size | Naive | Reordered | Blocked | Blocked + OpenMP |
|---|---|---|---|---|
| 32 | 50,903 | 2,748 | 3,450 | 1,196 |
| 64 | 51,017 | 3,442 | 4,990 | 1,504 |
| 128 | 52,246 | 2,248 | 2,797 | 1,415 |

**Findings:**

- Loop reordering is the largest single-thread win (roughly 8x at N=1024 and 15-23x at N=2048), because it makes memory access sequential.
- Cache blocking did **not** beat simple loop reordering on this machine for any block size tested (32-128). A plausible explanation is the M2's large caches and strong hardware prefetcher, which already handle sequential access well; this was not confirmed with a profiler.
- OpenMP gave the best absolute times, but scaling flattened at N=2048, which is consistent with a memory-bandwidth limit.
- Run-to-run variance was significant (the reordered kernel at N=2048 ranged from about 2.2 s to 3.4 s), so treat these as indicative rather than precise.

---

## 5. INT8 Quantization

**Scheme:**

- Per-output-channel symmetric weight quantization to signed 8-bit integers.
- Dynamic activation quantization.
- INT8 x INT8 multiplication with INT32 accumulation.
- Dequantization to FP32 after each layer, then FP32 bias add and ReLU (a hybrid pipeline, not fully integer-only).

**Accuracy and size (10,000 test images):**

| Metric | FP32 | INT8 |
|---|---|---|
| Test accuracy | 97.56% | 97.54% |
| Prediction agreement with FP32 | - | 99.92% |
| Weight memory | 426.5 KB | 107.414 KB (includes per-channel scales) |

Additional INT8 error vs FP32 logits: mean absolute error 0.0567, maximum absolute error 0.347. Accuracy difference: 0.02 percentage points. Weight memory reduction: **74.8%**.

---

## 6. Matrix Multiplication Kernels

The `Matrix` class stores data as a row-major contiguous `std::vector<float>`.

| Kernel | Idea |
|---|---|
| Naive | Textbook triple loop; walks B column-wise, which is cache-unfriendly |
| Loop-reordered | i-k-j order so inner-loop accesses are sequential |
| Cache-blocked | Processes small tiles intended to fit in cache; configurable block size |
| Blocked + OpenMP | Parallelizes the outer block loop across threads |

Also implemented: bias addition and ReLU.

---

## 7. Project Structure

```
cpp-neural-network/
├── cpp/
│   ├── bindings/            # pybind11 bindings for the MNIST loader
│   ├── engine/              # Matrix, NeuralNetwork, QuantizedMatrix + unit tests
│   ├── benchmark/           # matmul, layer, engine, full-network, quantization benchmarks
│   └── mnist_loader.cpp
├── python/                  # model, train, evaluate, export weights, compare outputs
├── models/trained_weights/  # exported weights (.txt) and PyTorch checkpoint
├── data/                    # MNIST (not committed; see Build and Run)
├── CMakeLists.txt
└── README.md
```

---

## 8. Limitations and Future Work

- INT8 matmul is scalar and single-threaded; SIMD (NEON) and OpenMP would be the first fixes.
- Dequantizing between layers adds overhead; fully integer-only inference would remove it.
- Benchmarks were run on one machine (Apple M2); results on other CPUs, especially x86 with AVX2, may differ. The cache-blocking result in particular is likely hardware-dependent.
- No hardware-counter profiling yet (cache misses, IPC); Instruments on macOS or `perf` on Linux would confirm the explanations above.
- Model is a small MLP on MNIST; convolutional layers and larger models are not covered.