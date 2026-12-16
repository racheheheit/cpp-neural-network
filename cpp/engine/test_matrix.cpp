#include <iostream>
#include "matrix.h"
#include <cmath>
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

        // Test sequential vs OpenMP matrix multiplication

    Matrix B(3, 2);

    float bValues[] = {
        1, 2,
        3, 4,
        5, 6
    };

    for (size_t i = 0; i < 6; i++) {
        B.data[i] = bValues[i];
    }

    Matrix C1 = multiplyBlocked(A, B, 2);
    Matrix C2 = multiplyBlockedOMP(A, B, 2);

    bool correct = true;

    for (size_t i = 0; i < C1.rows; i++) {
        for (size_t j = 0; j < C1.cols; j++) {

            if (std::abs(C1(i, j) - C2(i, j)) > 1e-6) {
                correct = false;
            }
        }
    }

    std::cout << "\nOpenMP multiplication: "
              << (correct ? "PASSED" : "FAILED")
              << '\n';

    return 0;
}