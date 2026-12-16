#include "../engine/matrix.h"

#include <iostream>
#include <random>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <vector>
#include <string>

using namespace std;
using namespace chrono;

// Benchmark function: warm-up + median of 3 iterations
template <typename Function>
double benchmark(Function fn, int iterations = 5) {

    // Warm-up run
    Matrix warmup = fn();

    vector<double> times;

    for (int i = 0; i < iterations; i++) {

        auto start = high_resolution_clock::now();

        Matrix result = fn();

        auto end = high_resolution_clock::now();

        times.push_back(
            duration<double, milli>(end - start).count()
        );
    }

    sort(times.begin(), times.end());

    return times[times.size() / 2];
}

void runBenchmark(size_t M, size_t K, size_t N) {

    Matrix A(M, K);
    Matrix B(K, N);

    // Generate reproducible random matrices
    mt19937 generator(42);
    uniform_real_distribution<float> distribution(0.0f, 1.0f);

    for (auto& x : A.data)
        x = distribution(generator);

    for (auto& x : B.data)
        x = distribution(generator);

    double operations = 2.0 * M * K * N;

    cout << "\n---------------------------------------------\n";
    cout << "Dimensions: " << M << " x " << K
         << " * " << K << " x " << N << "\n";
    cout << "---------------------------------------------\n";

    // Benchmark naive multiplication first
    double naive = benchmark(
        [&]() { return multiplyNaive(A, B); }
    );

    // Reporting function
    auto report = [&](string name, double ms) {

        double gflops = operations / (ms * 1e6);
        double speedup = naive / ms;

        cout << left << setw(15) << name
             << right << setw(12) << ms << " ms | "
             << setw(10) << gflops << " GFLOP/s | "
             << setw(8) << speedup << "x speedup\n";
    };

    // Reordered multiplication
    double reordered = benchmark(
        [&]() { return multiplyReordered(A, B); }
    );

    report("Naive", naive);
    report("Reordered", reordered);

    // Blocked multiplication with different block sizes
    for (size_t blockSize : {16, 32, 64, 128,256}) {

        double blocked = benchmark(
            [&]() {
                return multiplyBlocked(A, B, blockSize);
            }
        );

        report("Blocked " + to_string(blockSize), blocked);
    }

    cout << "\nReordered speedup: "
         << naive / reordered << "x\n";
}

int main() {

    cout << fixed << setprecision(4);

    // Batch size: 256
    cout << "\n========== NEURAL NETWORK LAYER BENCHMARKS ==========\n";

    // Layer 1: 784 -> 128
    runBenchmark(256, 784, 128);

    // Layer 2: 128 -> 64
    runBenchmark(256, 128, 64);

    // Layer 3: 64 -> 10
    runBenchmark(256, 64, 10);

    return 0;
}