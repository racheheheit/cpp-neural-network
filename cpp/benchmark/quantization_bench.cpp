#include "neural_network.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <stdexcept>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <omp.h>

using Clock = std::chrono::high_resolution_clock;

std::vector<float> loadImages(
    const std::string& path,
    size_t count
) {
    std::ifstream file(path);

    if (!file)
        throw std::runtime_error("Cannot open " + path);

    std::vector<float> values(count);

    for (float& value : values) {
        if (!(file >> value))
            throw std::runtime_error("Invalid image data");
    }

    return values;
}

double median(std::vector<double> values) {

    std::sort(values.begin(), values.end());

    size_t n = values.size();

    if (n % 2 == 0)
        return (values[n / 2 - 1] + values[n / 2]) / 2.0;

    return values[n / 2];
}

template <typename Function>
std::vector<double> benchmark(
    Function function,
    int iterations
) {
    std::vector<double> times;

    // Warm-up
    function();

    for (int i = 0; i < iterations; i++) {

        auto start = Clock::now();

        function();

        auto end = Clock::now();

        double elapsed =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        times.push_back(elapsed);
    }

    return times;
}

void printResults(
    const std::string& name,
    const std::vector<double>& times,
    size_t images
) {
    double average =
        std::accumulate(times.begin(), times.end(), 0.0)
        / times.size();

    double med = median(times);

    double throughput = images / (med / 1000.0);

    std::cout << "\n" << name << "\n";

    std::cout << "Average Latency: "
              << average << " ms\n";

    std::cout << "Median Latency: "
              << med << " ms\n";

    std::cout << "Throughput: "
              << throughput << " images/sec\n";
}

int main() {

    const size_t NUM_IMAGES = 10000;
    const int ITERATIONS = 5;

    omp_set_dynamic(0);
    omp_set_num_threads(4);

    NeuralNetwork network;

    network.loadWeights("models/trained_weights");

    std::vector<float> images = loadImages(
        "test_input_batch.txt",
        NUM_IMAGES * 784
    );

    Matrix input(NUM_IMAGES, 784);
    input.data = std::move(images);

    std::cout << "\n========== QUANTIZATION BENCHMARK ==========\n";

    std::cout << "Images: " << NUM_IMAGES << "\n";
    std::cout << "Iterations: " << ITERATIONS << "\n";
    std::cout << "OpenMP Threads: 4\n";

    volatile float checksum = 0.0f;

    // FP32 benchmark
    auto fp32Times = benchmark([&]() {

        Matrix output = network.forward(
            input,
            MatmulStrategy::OptimizedOMP,
            {256, 64, 16}
        );

        checksum = output(0, 0);

    }, ITERATIONS);


    // INT8 benchmark
    auto int8Times = benchmark([&]() {

        Matrix output = network.forwardINT8(input);

        checksum = output(0, 0);

    }, ITERATIONS);


    printResults(
        "FP32 Optimized + OpenMP",
        fp32Times,
        NUM_IMAGES
    );

    printResults(
        "INT8 Quantized",
        int8Times,
        NUM_IMAGES
    );


    double fp32Median = median(fp32Times);
    double int8Median = median(int8Times);

    std::cout << "\n========== COMPARISON ==========\n";

    std::cout << "FP32 / INT8 Speed Ratio: "
              << fp32Median / int8Median << "x\n";

    if (int8Median < fp32Median) {

        std::cout << "INT8 is faster by "
                  << (fp32Median - int8Median)
                     / fp32Median * 100
                  << "%\n";

    } else {

        std::cout << "INT8 is slower by "
                  << (int8Median - fp32Median)
                     / fp32Median * 100
                  << "%\n";
    }

    std::cout << "\nChecksum: " << checksum << "\n";

    return 0;
}