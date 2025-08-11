# Dynamic Convolution vs Traditional Convolution Comparison

This project compares traditional convolution and dynamic convolution in deep learning models across different datasets. It includes implementations of both convolution types, training scripts, and benchmarking tools.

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

This project implements both types of convolution and compares their performance on various datasets.

## Features

- Implementation of traditional convolution
- Implementation of dynamic convolution with attention mechanism
- Training scripts for CIFAR-10 and CIFAR-100 datasets
- Benchmarking tools for inference time and memory usage
- Comprehensive results and comparison

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/MengAiDev/dynamic-conv-comparison
   cd dynamic_conv_comparison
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

To train a model with dynamic convolution on CIFAR-100:
```bash
python src/train.py --conv_type dynamic --dataset cifar100 --epochs 50
```

### Running Benchmark

To run the benchmark comparison:
```bash
python src/benchmark.py
```

## Benchmark

The benchmark script compares the inference time and memory usage of both convolution types. It measures:

- Average inference time per sample
- GPU memory usage (if CUDA is available)

## Results

Results will be saved in the `results/` directory, including:

- Trained model checkpoints
- Training logs
- Benchmark results

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
