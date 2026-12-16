#include "neural_network.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <stdexcept>

int main() {
    NeuralNetwork model;

    model.loadWeights("models/trained_weights");

    std::cout << "Weights loaded successfully!\n";

    // Read the exact image exported by Python
    std::ifstream file("test_input.txt");

    if (!file.is_open()) {
        throw std::runtime_error("Could not open test_input.txt");
    }

    Matrix input(1, 784);

    for (size_t i = 0; i < 784; i++) {
        if (!(file >> input(0, i))) {
            throw std::runtime_error("Invalid input data");
        }
    }

    // Run C++ inference
    Matrix output = model.forward(input);

    std::cout << "\nC++ logits:\n";

    for (size_t i = 0; i < output.cols; i++) {
        std::cout << output(0, i) << " ";
    }

    std::vector<int> prediction = model.predict(input);

    std::cout << "\n\nC++ prediction: "
              << prediction[0] << "\n";

    return 0;
}