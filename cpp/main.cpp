#include <iostream>
#include "mnist_loader.h"

using namespace std;

int main() {

    MNISTDataset dataset;

    dataset.loadImages(
        "data/MNIST/raw/train-images-idx3-ubyte"
    );

    dataset.loadLabels(
        "data/MNIST/raw/train-labels-idx1-ubyte"
    );

    cout << "Images: " << dataset.numImages << endl;
    cout << "Labels: " << dataset.numLabels << endl;

    auto image = dataset.getImage(0);

    cout << "Image size: " << image.size() << endl;

    cout << "Label: "
         << static_cast<int>(dataset.getLabel(0)) << endl;

    auto indices = dataset.shuffleData();

    Batch batch = dataset.createBatch(indices, 0, 64);

    cout << "Batch size: " << batch.size << endl;
    cout << "Total pixels: " << batch.images.size() << endl;

    cout << "First batch label: "
         << static_cast<int>(batch.labels[0]) << endl;

    return 0;
}