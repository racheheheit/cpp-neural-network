#include <iostream>
#include "matrix.h"

int main() {

    Matrix A(2, 3);

    float values[] = {
        -1, 2, -3,
         4, -5, 6
    };

    for (size_t i = 0; i < 6; i++) {
        A.data[i] = values[i];
    }

    std::vector<float> bias = {1, 2, 3};

    addBias(A, bias);

    std::cout << "After bias addition:\n";

    for (size_t i = 0; i < A.rows; i++) {
        for (size_t j = 0; j < A.cols; j++) {
            std::cout << A(i, j) << " ";
        }
        std::cout << '\n';
    }

    relu(A);

    std::cout << "\nAfter ReLU:\n";

    for (size_t i = 0; i < A.rows; i++) {
        for (size_t j = 0; j < A.cols; j++) {
            std::cout << A(i, j) << " ";
        }
        std::cout << '\n';
    }

    return 0;
}