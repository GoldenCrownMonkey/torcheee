# evaluate.py
import torch
from mobile_netV3 import (
    YourDataset,
    MobileUNetV3_Small_CPU
)
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm


def evaluate(model_path, val_image_dir, val_label_dir):
    """
    评估模型在验证集上的性能
    """
    device = torch.device('cpu')

    # 加载模型
    model = MobileUNetV3_Small_CPU(num_classes=1)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"模型加载成功! 训练时的最佳IoU: {checkpoint.get('best_iou', 'N/A')}")

    # 创建验证集
    val_dataset = YourDataset(
        image_dir=val_image_dir,
        label_dir=val_label_dir,
        img_size=(384, 384),
        transform=False
    )

    # ========== 添加调试信息 ==========
    print(f"\n验证集图像文件夹: {val_image_dir}")
    print(f"验证集标注文件夹: {val_label_dir}")
    print(f"验证集大小: {len(val_dataset)}")

    if len(val_dataset) == 0:
        print("错误: 验证集为空！请检查文件夹路径和文件")
        return None

    # 检查第一个样本
    sample_img, sample_mask = val_dataset[0]
    print(f"样本图像尺寸: {sample_img.shape}")
    print(f"样本掩码尺寸: {sample_mask.shape}")
    print(f"掩码唯一值: {torch.unique(sample_mask)}")
    # =================================

    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    print(f"DataLoader batch 数量: {len(val_loader)}")

    # 评估指标
    iou_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []

    print("\n正在评估验证集...")
    with torch.no_grad():
        for images, masks in tqdm(val_loader):
            images = images.to(device)
            masks = masks.to(device)

            # 添加调试：检查输入尺寸
            if images.shape[0] == 0:
                print("警告: 空 batch，跳过")
                continue

            outputs = model(images)

            # 添加调试：检查输出尺寸
            if outputs.shape != masks.shape:
                print(f"尺寸不匹配! 输出: {outputs.shape}, 掩码: {masks.shape}")

            pred = torch.sigmoid(outputs) > 0.5

            # 转为numpy
            pred_np = pred.cpu().numpy()
            mask_np = masks.cpu().numpy()

            for i in range(len(pred_np)):
                p = pred_np[i, 0].flatten()
                m = mask_np[i, 0].flatten()

                # IoU
                intersection = np.logical_and(p, m).sum()
                union = np.logical_or(p, m).sum()
                iou = intersection / (union + 1e-6)
                iou_scores.append(iou)

                # Precision, Recall, F1
                tp = np.logical_and(p == 1, m == 1).sum()
                fp = np.logical_and(p == 1, m == 0).sum()
                fn = np.logical_and(p == 0, m == 1).sum()

                precision = tp / (tp + fp + 1e-6)
                recall = tp / (tp + fn + 1e-6)
                f1 = 2 * precision * recall / (precision + recall + 1e-6)

                precision_scores.append(precision)
                recall_scores.append(recall)
                f1_scores.append(f1)

    # 检查是否有数据
    if len(iou_scores) == 0:
        print("错误: 没有有效样本进行评估！")
        return None

    # 输出结果
    print("\n" + "=" * 50)
    print("验证集评估结果")
    print("=" * 50)
    print(f"样本数量: {len(iou_scores)}")
    print(f"平均 IoU: {np.mean(iou_scores):.4f}")
    print(f"平均 Precision: {np.mean(precision_scores):.4f}")
    print(f"平均 Recall: {np.mean(recall_scores):.4f}")
    print(f"平均 F1-Score: {np.mean(f1_scores):.4f}")
    print("=" * 50)

    return {
        'iou': np.mean(iou_scores),
        'precision': np.mean(precision_scores),
        'recall': np.mean(recall_scores),
        'f1': np.mean(f1_scores)
    }


if __name__ == '__main__':
    #
    results = evaluate(
        model_path='weights/mobileunet_cpu_best.pth',
        val_image_dir='dataset/val-img',
        val_label_dir='dataset/val-label',
    )