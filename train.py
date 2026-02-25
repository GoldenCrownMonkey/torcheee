# train.py
import torch
from mobile_netV3 import (
    YourDataset,
    MobileUNetV3_Small_CPU,
    CPUTrainer
)
from torch.utils.data import DataLoader
import os
import argparse


def main():
    # ==================== 配置参数 ====================
    #
    TRAIN_IMAGE_DIR = os.path.join('dataset', 'train-img')
    TRAIN_LABEL_DIR = os.path.join('dataset', 'train-label')
    VAL_IMAGE_DIR = os.path.join('dataset', 'val-img')
    VAL_LABEL_DIR = os.path.join('dataset', 'val-label')

    # 训练参数
    BATCH_SIZE = 4  # CPU上batch size不宜太大
    IMG_SIZE = (384, 384)  # 输入图像大小，可以根据您的显存调整
    EPOCHS = 50
    LEARNING_RATE = 5e-4
    SAVE_PATH = 'weights/mobileunet_cpu_best.pth'

    # ==================== 创建数据集 ====================
    print("=" * 50)
    print("MobileU-Net-V3 CPU 训练")
    print("=" * 50)

    print("\n[1/5] 加载训练集...")
    train_dataset = YourDataset(
        image_dir=TRAIN_IMAGE_DIR,
        label_dir=TRAIN_LABEL_DIR,
        img_size=IMG_SIZE,
        transform=True  # 训练集使用数据增强
    )

    print("\n[2/5] 加载验证集...")
    val_dataset = YourDataset(
        image_dir=VAL_IMAGE_DIR,
        label_dir=VAL_LABEL_DIR,
        img_size=IMG_SIZE,
        transform=False  # 验证集不使用数据增强
    )

    print(f"\n训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")

    # ==================== 创建数据加载器 ====================
    print("\n[3/5] 创建数据加载器...")
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # CPU设为0
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    # ==================== 创建模型 ====================
    print("\n[4/5] 创建模型...")
    model = MobileUNetV3_Small_CPU(num_classes=1)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params / 1e6:.2f}M")

    # ==================== 开始训练 ====================
    print("\n[5/5] 开始训练...")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Image Size: {IMG_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"保存路径: {SAVE_PATH}")

    # 创建权重目录
    os.makedirs('weights', exist_ok=True)

    # 创建训练器
    trainer = CPUTrainer(model, learning_rate=LEARNING_RATE)

    # 训练
    best_iou = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        save_path=SAVE_PATH
    )

    print(f"\n训练完成! 最佳验证IoU: {best_iou:.4f}")


if __name__ == '__main__':
    main()