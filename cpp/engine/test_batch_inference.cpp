#include "neural_network.h"
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <iomanip>
int main() {
    NeuralNetwork model;
    model.loadWeights("models/trained_weights");

    std::cout << "Weights loaded successfully!\n";

    const size_t batchSize = 10000;
    const size_t imageSize = 784;

    std::ifstream file("test_input_batch.txt");

    if (!file.is_open()) {
        throw std::runtime_error("Could not open test_input_batch.txt");
    }

    Matrix input(batchSize, imageSize);

    for (size_t i = 0; i < batchSize; i++) {
        for (size_t j = 0; j < imageSize; j++) {
            if (!(file >> input(i, j))) {
                throw std::runtime_error("Invalid input data");
            }
        }
    }

    Matrix output = model.forward(input);

    std::ofstream outputFile("cpp_logits.txt");

    if (!outputFile.is_open()) {
        throw std::runtime_error("Could not create cpp_logits.txt");
    }

    outputFile << std::setprecision(9);
    for (size_t i = 0; i < batchSize; i++) {
        for (size_t j = 0; j < output.cols; j++) {
            outputFile << output(i, j) << " ";
        }
        outputFile << "\n";
    }

    std::cout << "Processed " << batchSize << " images.\n";
    std::cout << "C++ logits saved successfully!\n";

    return 0;
}