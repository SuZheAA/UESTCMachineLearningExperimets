# Experiment 02 · Neural Networks

[All experiments](../README.md)

Implement and check backpropagation in NumPy, then use PyTorch to train a convolutional network for smile detection and clothing classification.

## Handwritten digit classification with NumPy

The multilayer perceptron takes 784 pixels, uses one hidden layer of 50 sigmoid units, and predicts one of ten digits. The training loop applies backpropagation and mini-batch gradient descent. A seeded stratified split reserves 55,000 images for training, 5,000 for validation, and 10,000 for testing.

After 50 epochs, test accuracy reached **94.80%** and test mean squared error was **0.009039**. A central-difference check across all four parameter groups found a maximum absolute gradient error of **1.21 × 10⁻¹¹**.

![Training mean squared error and training and validation accuracy on MNIST](assets/mnist-history.png)

[Forward and backward passes](neuralnet.py) · [Training and evaluation](test_neural_network.py)

## Smile classification with PyTorch

The CNN uses four convolutional blocks, global average pooling, and a sigmoid output. Training images are randomly cropped and flipped before resizing to 64 × 64. Validation and test images use a center crop. The experiments use 16,000 training images, 1,000 validation images, and the full CelebA test split of 19,962 images.

| CelebA configuration | Epochs | Batch size | Test accuracy |
| --- | ---: | ---: | ---: |
| Baseline with dropout after the first two pooling layers | 32 | 32 | **89.90%** |
| Same training run, extended to 40 epochs | 40 | 32 | **90.27%** |
| Larger batch | 32 | 64 | **90.57%** |
| One dropout layer after global average pooling | 32 | 32 | **89.62%** |
| Early stopping with best validation weights restored | 34 | 32 | **90.80%** |

Early stopping monitored validation loss with a patience of four epochs and a minimum improvement of 0.001. It stopped at epoch 34 and restored the epoch-30 weights.

![Training and validation loss and accuracy on CelebA through epoch 32](assets/celeba-history.png)

[CNN training, validation, and testing](CNN.py) · [Image augmentation demo](img_processing.py)

## Fashion-MNIST and device timing

The same CNN backbone with a ten-class output reached **80.95%** test accuracy after five epochs on Fashion-MNIST. This run used 16,000 training images, 1,000 validation images, and 10,000 test images.

![Training and validation loss and accuracy on Fashion-MNIST](assets/fashion-history.png)

The device benchmark used the same 2,048 training images and 256 validation images with batch size 32. After one warm-up epoch, two timed epochs took **9.43 seconds** on an Intel Core i9-13900HX and **2.96 seconds** on an RTX 4060 Laptop GPU, a **3.19×** speedup for this workload.

## Run the experiment

Start from the repository root. The following PowerShell commands use a dedicated Python 3.11 environment. Use the CPU wheel for a CPU-only setup or select the CUDA wheel for your device. The measured CUDA runs used PyTorch 2.7.1 and torchvision 0.22.1 with CUDA 11.8. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/#v271)

```powershell
Set-Location 02-neural-networks
py -3.11 -m venv .venv
$python = (Resolve-Path '.venv/Scripts/python.exe').Path
& $python -m pip install numpy pandas matplotlib
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

### Dataset setup

- Save the ARFF file for OpenML dataset 554 as `52667` in this directory. [OpenML MNIST dataset](https://www.openml.org/search?id=554&type=data)
- Place the aligned JPEGs in `celeba/img_align_celeba/`. In `celeba/`, also place `list_attr_celeba.txt`, `identity_CelebA.txt`, `list_bbox_celeba.txt`, `list_landmarks_align_celeba.txt`, and `list_eval_partition.txt`. [CelebA downloads](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) · [torchvision CelebA loader](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CelebA.html)
- Fashion-MNIST downloads on its first run. [torchvision Fashion-MNIST loader](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html)

### Training and evaluation

The CelebA command with `--record-at 32` saves test results at both epoch 32 and epoch 40. The CNN selects CUDA when available and uses the CPU otherwise. Each output directory contains the epoch metrics, test accuracy, and plots.

```powershell
& $python test_neural_network.py --output-dir results
& $python img_processing.py --output-dir results
& $python CNN.py --epochs 40 --record-at 32 --workers 4 --output-dir results/celeba_40
& $python CNN.py --batch-size 64 --workers 4 --output-dir results/celeba_batch64
& $python CNN.py --dropout-position late --workers 4 --output-dir results/celeba_dropout4
& $python CNN.py --epochs 60 --patience 4 --min-delta 0.001 --workers 4 --output-dir results/celeba_early_stop
& $python CNN.py --dataset fashion --device cpu --epochs 5 --batch-size 64 --cpu-threads 8 --output-dir results/fashion
```

### CPU and GPU timing

Run the benchmark once on CPU and once on CUDA, using the same data subset. The first epoch warms up the device. Add the times printed for epochs 2 and 3 to reproduce the comparison.

```powershell
& $python CNN.py --device cpu --epochs 3 --train-size 2048 --valid-size 256 --test-size 1024 --output-dir results/benchmark_cpu
& $python CNN.py --device cuda --epochs 3 --train-size 2048 --valid-size 256 --test-size 1024 --output-dir results/benchmark_cuda
```
