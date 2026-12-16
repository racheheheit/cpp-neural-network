#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

using Matrix = std::vector<double>;

void matmul_naive(const Matrix& A, const Matrix& B, Matrix& C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double sum = 0;
            for (int k = 0; k < n; k++) sum += A[i * n + k] * B[k * n + j];
            C[i * n + j] = sum;
        }
}

void matmul_reordered(const Matrix& A, const Matrix& B, Matrix& C, int n) {
    std::fill(C.begin(), C.end(), 0.0);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double a = A[i * n + k];
            for (int j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j];
        }
}

void matmul_blocked(const Matrix& A, const Matrix& B, Matrix& C, int n, int bs) {
    std::fill(C.begin(), C.end(), 0.0);
    for (int ii = 0; ii < n; ii += bs)
        for (int kk = 0; kk < n; kk += bs)
            for (int jj = 0; jj < n; jj += bs)
                for (int i = ii; i < std::min(ii + bs, n); i++)
                    for (int k = kk; k < std::min(kk + bs, n); k++) {
                        double a = A[i * n + k];
                        for (int j = jj; j < std::min(jj + bs, n); j++)
                            C[i * n + j] += a * B[k * n + j];
                    }
}

void matmul_blocked_omp(const Matrix& A, const Matrix& B, Matrix& C, int n, int bs) {
    std::fill(C.begin(), C.end(), 0.0);
    #pragma omp parallel for schedule(static)
    for (int ii = 0; ii < n; ii += bs)
        for (int kk = 0; kk < n; kk += bs)
            for (int jj = 0; jj < n; jj += bs)
                for (int i = ii; i < std::min(ii + bs, n); i++)
                    for (int k = kk; k < std::min(kk + bs, n); k++) {
                        double a = A[i * n + k];
                        for (int j = jj; j < std::min(jj + bs, n); j++)
                            C[i * n + j] += a * B[k * n + j];
                    }
}

double max_diff(const Matrix& X, const Matrix& Y) {
    double d = 0;
    for (size_t i = 0; i < X.size(); i++) d = std::max(d, std::fabs(X[i] - Y[i]));
    return d;
}

template <typename F>
double time_ms(F&& fn) {
    auto t0 = std::chrono::high_resolution_clock::now();
    fn();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 1024;
    int bs = argc > 2 ? std::atoi(argv[2]) : 64;

    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    Matrix A(n * n), B(n * n), C(n * n), ref(n * n);
    for (auto& x : A) x = dist(gen);
    for (auto& x : B) x = dist(gen);

    double flops = 2.0 * n * n * n;
    auto report = [&](const char* name, double ms) {
        std::cout << name << ": " << ms << " ms, " << flops / (ms * 1e6) << " GFLOP/s\n";
    };

    std::cout << "N=" << n << " block=" << bs << "\n";
    double t = time_ms([&] { matmul_naive(A, B, ref, n); });
    report("naive       ", t);

    t = time_ms([&] { matmul_reordered(A, B, C, n); });
    report("reordered   ", t);
    std::cout << "  max diff vs naive: " << max_diff(ref, C) << "\n";

    t = time_ms([&] { matmul_blocked(A, B, C, n, bs); });
    report("blocked     ", t);
    std::cout << "  max diff vs naive: " << max_diff(ref, C) << "\n";

    t = time_ms([&] { matmul_blocked_omp(A, B, C, n, bs); });
    report("blocked+OMP ", t);
    std::cout << "  max diff vs naive: " << max_diff(ref, C) << "\n";
    return 0;
}
