#include "../engine/neural_network.h"

#include <iostream>
#include <fstream>
#include <stdexcept>
#include <iomanip>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cmath>
#include <string>
#include <array>
#include <omp.h>

using namespace std;
using namespace chrono;


// Calculate maximum absolute difference
double maxDifference(const Matrix& A, const Matrix& B)
{
    if (A.rows != B.rows || A.cols != B.cols)
    {
        throw runtime_error("Matrix dimensions do not match");
    }

    double difference = 0.0;

    for (size_t i = 0; i < A.data.size(); i++)
    {
        difference = max(
            difference,
            abs(
                static_cast<double>(A.data[i]) -
                static_cast<double>(B.data[i])
            )
        );
    }

    return difference;
}


// Compare predicted classes using argmax
int predictionAgreement(
    const Matrix& reference,
    const Matrix& candidate
)
{
    if (reference.rows != candidate.rows ||
        reference.cols != candidate.cols)
    {
        throw runtime_error("Matrix dimensions do not match");
    }

    int matches = 0;

    for (size_t i = 0; i < reference.rows; i++)
    {
        size_t refClass = 0;
        size_t candidateClass = 0;

        for (size_t j = 1; j < reference.cols; j++)
        {
            if (reference(i, j) > reference(i, refClass))
                refClass = j;

            if (candidate(i, j) > candidate(i, candidateClass))
                candidateClass = j;
        }

        if (refClass == candidateClass)
            matches++;
    }

    return matches;
}


// Benchmark general multiplication strategy
double benchmark(
    NeuralNetwork& model,
    const Matrix& input,
    MatmulStrategy strategy,
    const array<size_t, 3>& blockSizes,
    int iterations = 9
)
{
    // Warm-up
    Matrix warmup = model.forward(
        input,
        strategy,
        blockSizes
    );

    vector<double> timings;

    for (int i = 0; i < iterations; i++)
    {
        auto start = high_resolution_clock::now();

        Matrix output = model.forward(
            input,
            strategy,
            blockSizes
        );

        auto end = high_resolution_clock::now();

        double elapsed =
            duration<double, milli>(end - start).count();

        timings.push_back(elapsed);
    }

    sort(timings.begin(), timings.end());

    return timings[timings.size() / 2];
}


// Benchmark OpenMP with configurable block sizes
double benchmarkOMP(
    NeuralNetwork& model,
    const Matrix& input,
    int numThreads,
    const array<size_t, 3>& blockSizes,
    int iterations = 5
)
{
    omp_set_num_threads(numThreads);

    // Warm-up
    Matrix warmup = model.forward(
        input,
        MatmulStrategy::OptimizedOMP,
        blockSizes
    );

    vector<double> timings;

    for (int i = 0; i < iterations; i++)
    {
        auto start = high_resolution_clock::now();

        Matrix output = model.forward(
            input,
            MatmulStrategy::OptimizedOMP,
            blockSizes
        );

        auto end = high_resolution_clock::now();

        double elapsed =
            duration<double, milli>(end - start).count();

        timings.push_back(elapsed);
    }

    sort(timings.begin(), timings.end());

    return timings[timings.size() / 2];
}


// Calculate throughput
double calculateThroughput(
    size_t batchSize,
    double executionTime
)
{
    return batchSize / (executionTime / 1000.0);
}


// Display benchmark results
void displayResults(
    const string& name,
    double executionTime,
    double baselineTime,
    size_t batchSize
)
{
    cout << name << "\n";

    cout << "Execution Time : "
         << executionTime << " ms\n";

    cout << "Speedup        : "
         << baselineTime / executionTime << "x\n";

    cout << "Throughput     : "
         << calculateThroughput(batchSize, executionTime)
         << " images/sec\n\n";
}


int main()
{
    try
    {
        const size_t batchSize = 10000;
        const size_t imageSize = 784;

        const int iterations = 9;
        const int numThreads = 4;

        // ---------------------------------------
        // 1. Load neural network
        // ---------------------------------------

        NeuralNetwork model;

        model.loadWeights("models/trained_weights");

        cout << "Weights loaded successfully!\n";


        // ---------------------------------------
        // 2. Load MNIST test images
        // ---------------------------------------

        ifstream file("test_input_batch.txt");

        if (!file.is_open())
        {
            throw runtime_error(
                "Could not open test_input_batch.txt"
            );
        }

        Matrix input(batchSize, imageSize);

        for (size_t i = 0; i < batchSize; i++)
        {
            for (size_t j = 0; j < imageSize; j++)
            {
                if (!(file >> input(i, j)))
                {
                    throw runtime_error(
                        "Invalid or incomplete input data"
                    );
                }
            }
        }

        file.close();

        cout << "Loaded " << batchSize
             << " MNIST test images.\n";


        // ---------------------------------------
        // 3. Define default block configuration
        // ---------------------------------------

        const array<size_t, 3> defaultBlocks = {
            128, 64, 16
        };


        // ---------------------------------------
        // 4. Generate reference output
        // ---------------------------------------

        cout << "\nGenerating reference output...\n";

        Matrix reference = model.forward(
            input,
            MatmulStrategy::Naive,
            defaultBlocks
        );


        // ---------------------------------------
        // 5. Benchmark existing strategies
        // ---------------------------------------

        cout << "\nRunning existing benchmarks...\n";

        double naiveTime = benchmark(
            model,
            input,
            MatmulStrategy::Naive,
            defaultBlocks,
            iterations
        );

        double reorderedTime = benchmark(
            model,
            input,
            MatmulStrategy::Reordered,
            defaultBlocks,
            iterations
        );

        double optimizedTime = benchmark(
            model,
            input,
            MatmulStrategy::Optimized,
            defaultBlocks,
            iterations
        );


        // ---------------------------------------
        // 6. Benchmark OpenMP block configurations
        // ---------------------------------------

        cout << "\n========================================\n";
        cout << "       BLOCK SIZE TUNING\n";
        cout << "========================================\n";

        cout << "OpenMP threads: " << numThreads << "\n";
        cout << "Iterations: " << iterations << "\n\n";


        struct BlockConfig
        {
            string name;
            array<size_t, 3> blocks;
        };


       vector<BlockConfig> configurations = {

    {"L1-16",  {16,  64, 16}},
    {"L1-32",  {32,  64, 16}},
    {"L1-64",  {64,  64, 16}},
    {"L1-128", {128, 64, 16}},
    {"L1-256", {256, 64, 16}}

};


        struct BenchmarkResult
        {
            string name;
            array<size_t, 3> blocks;

            double executionTime;
            double error;

            int matches;
        };


        vector<BenchmarkResult> results;


        for (const auto& config : configurations)
        {
            cout << "\n----------------------------------------\n";

            cout << "Testing: " << config.name << "\n";

            cout << "Block sizes: {"
                 << config.blocks[0] << ", "
                 << config.blocks[1] << ", "
                 << config.blocks[2] << "}\n";

            cout << "----------------------------------------\n";


            // Benchmark
            double executionTime = benchmarkOMP(
                model,
                input,
                numThreads,
                config.blocks,
                iterations
            );


            // Generate output for correctness validation
            Matrix output = model.forward(
                input,
                MatmulStrategy::OptimizedOMP,
                config.blocks
            );


            // Numerical correctness
            double error = maxDifference(
                reference,
                output
            );


            // Prediction agreement
            int matches = predictionAgreement(
                reference,
                output
            );


            results.push_back({
                config.name,
                config.blocks,
                executionTime,
                error,
                matches
            });


            cout << fixed << setprecision(4);

            cout << "Execution Time: "
                 << executionTime << " ms\n";

            cout << "Throughput: "
                 << calculateThroughput(
                     batchSize,
                     executionTime
                 )
                 << " images/sec\n";

            cout << scientific << setprecision(9);

            cout << "Maximum Error: "
                 << error << "\n";

            cout << fixed << setprecision(2);

            cout << "Prediction Agreement: "
                 << (100.0 * matches / batchSize)
                 << "%\n";
        }


        // ---------------------------------------
        // 7. Display original strategy results
        // ---------------------------------------

        cout << "\n========================================\n";
        cout << "       STRATEGY BENCHMARK RESULTS\n";
        cout << "========================================\n";

        cout << fixed << setprecision(4);

        displayResults(
            "NAIVE MULTIPLICATION",
            naiveTime,
            naiveTime,
            batchSize
        );

        displayResults(
            "REORDERED MULTIPLICATION",
            reorderedTime,
            naiveTime,
            batchSize
        );

        displayResults(
            "SEQUENTIAL CACHE-BLOCKED",
            optimizedTime,
            naiveTime,
            batchSize
        );


        // ---------------------------------------
        // 8. Display block tuning summary
        // ---------------------------------------

        cout << "\n========================================\n";
        cout << "       BLOCK SIZE COMPARISON\n";
        cout << "========================================\n\n";

        cout << fixed << setprecision(4);

        cout << left
             << setw(14) << "Config"
             << setw(20) << "Block Sizes"
             << setw(16) << "Time (ms)"
             << setw(18) << "Images/sec"
             << setw(12) << "Speedup"
             << "\n";

        cout << string(80, '-') << "\n";


        for (const auto& result : results)
        {
            cout << left
                 << setw(14) << result.name;

            string blockString =
                "{" +
                to_string(result.blocks[0]) + "," +
                to_string(result.blocks[1]) + "," +
                to_string(result.blocks[2]) + "}";

            cout << setw(20) << blockString;

            cout << setw(16) << result.executionTime;

            cout << setw(18)
                 << calculateThroughput(
                     batchSize,
                     result.executionTime
                 );

            cout << setw(12)
                 << optimizedTime / result.executionTime;

            cout << "\n";
        }


        // ---------------------------------------
        // 9. Accuracy summary
        // ---------------------------------------

        cout << "\n========================================\n";
        cout << "       CORRECTNESS VALIDATION\n";
        cout << "========================================\n\n";

        cout << scientific << setprecision(9);

        for (const auto& result : results)
        {
            cout << result.name
                 << " | Maximum Error: "
                 << result.error
                 << " | Prediction Agreement: ";

            cout << fixed << setprecision(2)
                 << (100.0 * result.matches / batchSize)
                 << "%\n";

            cout << scientific << setprecision(9);
        }


        // ---------------------------------------
        // 10. Identify fastest configuration
        // ---------------------------------------

        auto best = min_element(
            results.begin(),
            results.end(),
            [](const BenchmarkResult& a,
               const BenchmarkResult& b)
            {
                return a.executionTime < b.executionTime;
            }
        );


        cout << "\n========================================\n";
        cout << "       BEST CONFIGURATION\n";
        cout << "========================================\n";

        cout << "Configuration: "
             << best->name << "\n";

        cout << "Block sizes: {"
             << best->blocks[0] << ", "
             << best->blocks[1] << ", "
             << best->blocks[2] << "}\n";

        cout << "Execution time: "
             << fixed << setprecision(4)
             << best->executionTime << " ms\n";

        cout << "Speedup over sequential blocked: "
             << optimizedTime / best->executionTime
             << "x\n";

        cout << "\nBenchmark completed successfully!\n";

        cout << "========================================\n";
    }

    catch (const exception& e)
    {
        cerr << "\nERROR: " << e.what() << "\n";

        return 1;
    }

    return 0;
}