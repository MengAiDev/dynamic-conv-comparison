# Dynamic Convolution vs Traditional Convolution Comparison

This project compares traditional convolution and dynamic convolution in deep learning models. It includes implementations of both convolution types, training scripts, and benchmarking tools.

## Table of Contents

- [Introduction](#introduction)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Benchmark](#benchmark)
- [Results](#results)
- [License](#license)

## Introduction

Convolutional Neural Networks (CNNs) have been the backbone of many computer vision tasks. Traditional convolution uses fixed kernels, while dynamic convolution adapts the kernels based on the input, potentially leading to better performance with adaptive feature extraction.

This project implements both types of convolution and compares their performance on CIFAR-10 and CIFAR-100 datasets.

## Features

- Implementation of traditional convolution (`TraditionalConv2d`)
- Implementation of dynamic convolution with attention mechanism (`DynamicConv2d`)
- Training scripts for CIFAR-10 and CIFAR-100 datasets
- Benchmarking tools for inference time and memory usage
- Support for GPU acceleration (CUDA)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/MengAiDev/dynamic-conv-comparison/
   cd dynamic-conv-comparison
   ```

2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training Models

To train a model with traditional convolution on CIFAR-10:
```bash
python src/train.py --conv_type traditional --dataset cifar10 --epochs 50
```

To train a model with dynamic convolution on CIFAR-10:
```bash
python src/train.py --conv_type dynamic --dataset cifar10 --epochs 50
```

To train on CIFAR-100:
```bash
python src/train.py --conv_type [traditional|dynamic] --dataset cifar100 --epochs 50
```

Additional training parameters:
- `--lr`: Learning rate (default: 0.001)
- `--batch_size`: Batch size (default: 64)
- `--save_dir`: Directory to save results (default: '../results')

### Running Benchmark

To run the comprehensive benchmark comparison (training and evaluation):
```bash
python src/benchmark.py
```

Note: The benchmark script will automatically download the CIFAR-10 dataset if not already present and train both models for 5 epochs on a subset of the data before comparing their performance.

## Benchmark

The benchmark script now provides a comprehensive comparison of both convolution types including:

- Training and evaluation on a subset of the CIFAR-10 dataset
- Test accuracy comparison between the two models
- Inference time comparison (in milliseconds)
- GPU memory usage comparison (if CUDA is available, in MB)

The benchmark trains both models for 5 epochs on a subset of 5000 training samples from CIFAR-10 and evaluates their performance on the full test set.

## Results

```
Using device: cpu
Loading dataset...
Files already downloaded and verified
Files already downloaded and verified
Creating models...

============================================================
TRAINING TRADITIONAL CONVOLUTION MODEL
============================================================
Epoch 1 - Loss: 2.113 | Acc: 21.34%                                                                                                   
Epoch 2 - Loss: 1.879 | Acc: 29.00%                                                                                                   
Epoch 3 - Loss: 1.750 | Acc: 35.04%                                                                                                   
Epoch 4 - Loss: 1.650 | Acc: 37.76%                                                                                                   
Epoch 5 - Loss: 1.577 | Acc: 41.78%                                                                                                   

Evaluating traditional model...
Traditional Model - Test Loss: 1.507 | Test Acc: 43.43%                                                                               
Benchmarking traditional model inference time...

============================================================
TRAINING DYNAMIC CONVOLUTION MODEL
============================================================
Epoch 1 - Loss: 2.037 | Acc: 25.16%                                                                                                   
Epoch 2 - Loss: 1.814 | Acc: 33.54%                                                                                                   
Epoch 3 - Loss: 1.737 | Acc: 36.54%                                                                                                   
Epoch 4 - Loss: 1.663 | Acc: 37.78%                                                                                                   
Epoch 5 - Loss: 1.619 | Acc: 40.38%                                                                                                   

Evaluating dynamic model...
Dynamic Model - Test Loss: 1.494 | Test Acc: 44.68%                                                                                   
Benchmarking dynamic model inference time...

============================================================
FINAL COMPARISON RESULTS
============================================================
Metric                    Traditional     Dynamic         Difference     
------------------------------------------------------------
Test Accuracy (%)         43.43           44.68           1.25           
Inference Time (ms)       0.77            1.96            1.19           
Memory Usage (MB)         0.00            0.00            0.00           
============================================================
```

SUMMARY:
- Dynamic convolution achieved 1.25% higher accuracy
- Traditional convolution is 1.19ms faster in inference

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.