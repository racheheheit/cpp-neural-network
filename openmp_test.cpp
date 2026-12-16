#include <iostream>
#include <omp.h>

int main() {

    #pragma omp parallel
    {
        int threadID = omp_get_thread_num();
        int totalThreads = omp_get_num_threads();

        #pragma omp critical
        {
            std::cout << "Hello from thread "
                      << threadID
                      << " of "
                      << totalThreads
                      << std::endl;
        }
    }

    return 0;
}