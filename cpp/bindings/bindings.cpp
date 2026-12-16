#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "mnist_loader.h"
#include <pybind11/stl/filesystem.h>

namespace py = pybind11;

PYBIND11_MODULE(mnist_cpp, m) {

    m.doc() = "C++ MNIST data loader bindings";

    py::class_<Batch>(m, "Batch")
        .def_readonly("images", &Batch::images)
        .def_readonly("labels", &Batch::labels)
        .def_readonly("size", &Batch::size);

    py::class_<MNISTDataset>(m, "MNISTDataset")
        .def(py::init<>())
        .def("load_images", &MNISTDataset::loadImages)
        .def("load_labels", &MNISTDataset::loadLabels)
        .def("get_image", &MNISTDataset::getImage)
        .def("get_label", &MNISTDataset::getLabel)
        .def("shuffle_data", &MNISTDataset::shuffleData)
        .def("create_batch", &MNISTDataset::createBatch)
        .def_readonly("num_images", &MNISTDataset::numImages)
        .def_readonly("num_labels", &MNISTDataset::numLabels)
        .def_readonly("rows", &MNISTDataset::rows)
        .def_readonly("cols", &MNISTDataset::cols);
}