#include "../engine/matrix.h"

#include <iostream>
#include <random>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <iomanip>

using namespace std;
using namespace chrono;

double maxDifference(const Matrix& A, const Matrix& B) {

    double difference = 0.0;

    for (size_t i = 0; i < A.data.size(); i++) {
        difference = max(
            difference,
            abs(static_cast<double>(A.data[i] - B.data[i]))
        );
    }

    return difference;
}

template <typename Function>
double benchmark(Function function, int iterations = 3) {

    vector<double> times;

    for (int i = 0; i < iterations; i++) {

        auto start = high_resolution_clock::now();

        Matrix result = function();

        auto end = high_resolution_clock::now();

        times.push_back(
            duration<double, milli>(end - start).count()
        );
    }

    sort(times.begin(), times.end());

    return times[times.size() / 2];
}

int main() {

    const size_t N = 512;
    const size_t BLOCK_SIZE = 128;

    Matrix A(N, N);
    Matrix B(N, N);

    mt19937 generator(42);
    uniform_real_distribution<float> distribution(0.0f, 1.0f);

    for (auto& value : A.data)
        value = distribution(generator);

    for (auto& value : B.data)
        value = distribution(generator);

    cout << fixed << setprecision(4);
    cout << "Matrix Multiplication Benchmark\n";
    cout << "Matrix size: " << N << " x " << N << "\n\n";

    Matrix reference = multiplyNaive(A, B);

    double operations = 2.0 * N * N * N;

    auto report = [&](string name, double time) {

        double gflops = operations / (time * 1e6);

        cout << name << "\n";
        cout << "Time: " << time << " ms\n";
        cout << "Performance: " << gflops << " GFLOP/s\n\n";
    };

    double naiveTime = benchmark(
        [&]() { return multiplyNaive(A, B); }
    );

    report("Naive", naiveTime);

    double reorderedTime = benchmark(
        [&]() { return multiplyReordered(A, B); }
    );

    Matrix reordered = multiplyReordered(A, B);

    report("Reordered", reorderedTime);

    cout << "Maximum error: "
         << maxDifference(reference, reordered) << "\n\n";

    double blockedTime = benchmark(
        [&]() { return multiplyBlocked(A, B, BLOCK_SIZE); }
    );

    Matrix blocked = multiplyBlocked(A, B, BLOCK_SIZE);

    report("Cache Blocked", blockedTime);

    cout << "Maximum error: "
         << maxDifference(reference, blocked) << "\n";

    cout << "\nSpeedup over naive:\n";
    cout << "Reordered: " << naiveTime / reorderedTime << "x\n";
    cout << "Blocked: " << naiveTime / blockedTime << "x\n";

    return 0;
}