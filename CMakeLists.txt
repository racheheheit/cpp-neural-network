cmake_minimum_required(VERSION 3.15)

project(nn_engine)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(
    mnist_cpp
    cpp/bindings/bindings.cpp
    cpp/mnist_loader.cpp
)

target_include_directories(mnist_cpp PRIVATE cpp)