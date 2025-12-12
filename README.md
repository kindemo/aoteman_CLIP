# aoteman_CLIP
# CLIP微调图像分类项目

本项目基于OpenAI的CLIP模型进行微调，实现高效的图像分类任务。通过创新的文本特征对齐方法，在小型数据集上取得了优异的分类性能。

## 核心特性

• 先进架构: 基于CLIP ViT-B/32模型，利用视觉-语言预训练优势

• 文本特征对齐: 使用可学习的投影头将图像特征映射到文本特征空间

• 智能训练策略: 包含数据增强、类别平衡处理、标签平滑等技术

• 早停机制: 在验证集达到100%准确率时自动停止训练，节省计算资源

## 技术亮点

• 差异化提示工程: 为每个类别设计独特的文本描述，增强特征区分度

• 多层级优化: 分离投影头和温度参数的训练速率

• 损失函数优化: 采用加权交叉熵处理类别不平衡问题

## 性能表现

在40张奥特曼测试图像上达到97.5%的准确率，证明了该方法在小样本学习场景下的有效性。


## 文件结构


├── clip_finetune_train.py    # 模型训练脚本 <br>
├── clip_model.py             # 模型定义文件 <br>
├── test_clip_model.py        # 模型测试文件 <br>
└── README.md                 # 项目说明文档


## 快速开始

1. 准备数据集并按指定结构组织
2. 安装依赖：torch, transformers, torchvision等
3. 运行训练脚本：python clip_finetune_train.py
4. 模型将自动保存最佳权重

***

# CLIP Fine-tuning for Image Classification

This project fine-tunes OpenAI's CLIP model for efficient image classification tasks. Using an innovative text-feature alignment approach, it achieves outstanding classification performance on small datasets.

## Key Features

• Advanced Architecture: Based on CLIP ViT-B/32 model, leveraging vision-language pretraining advantages

• Text Feature Alignment: Uses learnable projection heads to map image features to text feature space

• Smart Training Strategy: Includes data augmentation, class balancing, label smoothing, etc.

• Early Stopping: Automatically stops training when validation accuracy reaches 100%, saving computational resources

## Technical Highlights

• Differentiated Prompt Engineering: Unique text descriptions for each class to enhance feature discrimination

• Multi-level Optimization: Separate learning rates for projection heads and temperature parameters

• Loss Function Optimization: Weighted cross-entropy to handle class imbalance

## Performance

Achieves 97.5% accuracy on a test set of 40 images, demonstrating the effectiveness of this approach in few-shot learning scenarios.

## File Structure


├── clip_finetune_train.py    # Model training script <br>
├── clip_model.py            	# Model definition file <br>
├── test_clip_model.py        # Model test file <br>
└── README.md               	# Project documentation


## Quick Start

1. Prepare dataset and organize according to specified structure
2. Install dependencies: torch, transformers, torchvision, etc.
3. Run training script: python clip_finetune_train.py
4. Model weights will be automatically saved
