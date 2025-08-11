# 动态卷积与传统卷积对比

本项目比较了深度学习模型中传统卷积和动态卷积在不同数据集上的表现。项目包含了两种卷积类型的实现、训练脚本和基准测试工具。

## 目录

- [简介](#简介)
- [特性](#特性)
- [安装](#安装)
- [使用方法](#使用方法)
- [基准测试](#基准测试)
- [结果](#结果)
- [许可证](#许可证)

## 简介

卷积神经网络(CNN)是许多计算机视觉任务的骨干。传统卷积使用固定的卷积核，而动态卷积根据输入自适应地调整卷积核，可能通过自适应特征提取实现更好的性能。

本项目实现了这两种卷积类型，并比较了它们在各种数据集上的性能。

## 特性

- 传统卷积的实现
- 带注意力机制的动态卷积实现
- CIFAR-10和CIFAR-100数据集的训练脚本
- 推理时间和内存使用量的基准测试工具
- 全面的结果和比较

## 安装

1. 克隆仓库：
   ```bash
   git clone <repository-url>
   cd dynamic_conv_comparison
   ```

2. 安装所需包：
   ```bash
   pip install -r requirements.txt
   ```

## 使用方法

### 训练模型

使用传统卷积在CIFAR-10上训练模型：
```bash
python src/train.py --conv_type traditional --dataset cifar10 --epochs 50
```

使用动态卷积在CIFAR-100上训练模型：
```bash
python src/train.py --conv_type dynamic --dataset cifar100 --epochs 50
```

### 运行基准测试

运行基准测试比较：
```bash
python src/benchmark.py
```

## 基准测试

基准测试脚本比较了两种卷积类型的推理时间和内存使用量。它测量：

- 平均推理时间
- GPU内存使用量（如果支持CUDA）

## 结果

结果将保存在`results/`目录中，包括：

- 训练好的模型检查点
- 训练日志
- 基准测试结果

## 许可证

本项目采用MIT许可证 - 详情请见[LICENSE](LICENSE)文件。
