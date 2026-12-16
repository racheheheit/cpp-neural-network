#include "../engine/matrix.h"

#include <iostream>
#include <random>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <vector>

using namespace std;
using namespace chrono;

template <typename Function>
double benchmark(Function fn, int iterations = 5) {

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

    mt19937 generator(42);
    uniform_real_distribution<float> distribution(0.0f, 1.0f);

    for (auto& x : A.data)
        x = distribution(generator);

    for (auto& x : B.data)
        x = distribution(generator);

    double operations = 2.0 * M * K * N;

    cout << "\n----------------------------------\n";
    cout << "Dimensions: " << M << " x " << K
         << " * " << K << " x " << N << "\n";
    cout << "----------------------------------\n";

    auto report = [&](string name, double ms) {

        double gflops = operations / (ms * 1e6);

        cout << name << ": "
             << ms << " ms | "
             << gflops << " GFLOP/s\n";
    };

    double naive = benchmark(
        [&]() { return multiplyNaive(A, B); }
    );

    double reordered = benchmark(
        [&]() { return multiplyReordered(A, B); }
    );

    report("Naive", naive);
    report("Reordered", reordered);

    for (size_t blockSize : {16, 32, 64, 128}) {

        double blocked = benchmark(
            [&]() {
                return multiplyBlocked(A, B, blockSize);
            }
        );

        report("Blocked " + to_string(blockSize), blocked);
    }

    cout << "\nSpeedup of reordered: "
         << naive / reordered << "x\n";
}

int main() {

    cout << fixed << setprecision(4);

    runBenchmark(10000, 784, 128);
    runBenchmark(10000, 128, 64);
    runBenchmark(10000, 64, 10);

    return 0;
}