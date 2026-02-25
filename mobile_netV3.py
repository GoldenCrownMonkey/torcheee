# models/water_segmentation_simple.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
import os
import glob
from tqdm import tqdm


# ==================== MobileNetV3 Small Backbone  ====================

def _make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class SqueezeExcitation(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(SqueezeExcitation, self).__init__()
        reduced_channels = _make_divisible(in_channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, reduced_channels),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, in_channels),
            h_sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride,
                expand_ratio, use_se, use_hs):
        super(InvertedResidual, self).__init__()
        assert stride in [1, 2]

        hidden_channels = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_channels),
                h_swish() if use_hs else nn.ReLU(inplace=True)
            ])

        layers.extend([
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size, stride,
                    kernel_size // 2, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            h_swish() if use_hs else nn.ReLU(inplace=True)
        ])

        if use_se:
            layers.append(SqueezeExcitation(hidden_channels))

        layers.extend([
            nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV3_Small_Encoder(nn.Module):
    def __init__(self):
        super(MobileNetV3_Small_Encoder, self).__init__()

        self.cfgs = [
            [1, 24, True, False, 2],
            [4.5, 24, False, False, 2],
            [3.67, 24, False, False, 1],
            [4, 40, True, False, 2],
            [6, 40, True, False, 1],
            [6, 40, True, False, 1],
            [3, 48, True, False, 1],
            [3, 48, True, False, 1],
            [6, 96, True, True, 2],
            [6, 96, True, True, 1],
            [6, 96, True, True, 1]
        ]

        self.first_conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            h_swish()
        )

        self.blocks = nn.ModuleList()
        in_channels = 16
        for expand_ratio, out_channels, use_se, use_hs, stride in self.cfgs:
            block = InvertedResidual(
                in_channels, out_channels, 3, stride,
                expand_ratio, use_se, use_hs
            )
            self.blocks.append(block)
            in_channels = out_channels

        self.last_conv = nn.Sequential(
            nn.Conv2d(in_channels, 576, 1, 1, 0, bias=False),
            nn.BatchNorm2d(576),
            h_swish()
        )

        self.downsample_indices = [0, 1, 3, 8]

    def forward(self, x):
        skip_features = []

        # 第一层
        x = self.first_conv(x)
        skip_features.append(x)

        # 通过blocks
        for i, block in enumerate(self.blocks):
            x = block(x)  # 这里调用的是 InvertedResidual 的 forward，不是 use_res_connect
            if i in self.downsample_indices:
                skip_features.append(x)

        # 最后一层
        x = self.last_conv(x)

        return x, skip_features


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super(DecoderBlock, self).__init__()

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, 1, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = self.up(x)

        # 只比较空间尺寸 (H, W)，忽略通道数差异
        if x.shape[2:] != skip.shape[2:]:
            diff_h = x.size(2) - skip.size(2)
            diff_w = x.size(3) - skip.size(3)

            # 如果 x 比 skip 大，裁剪 x
            if diff_h > 0 or diff_w > 0:
                top = diff_h // 2
                bottom = diff_h - top
                left = diff_w // 2
                right = diff_w - left
                x = x[:, :, top:x.size(2) - bottom, left:x.size(3) - right]

            # 如果 x 比 skip 小，填充 x
            elif diff_h < 0 or diff_w < 0:
                pad_h = -diff_h
                pad_w = -diff_w
                x = F.pad(x, [pad_w // 2, pad_w - pad_w // 2,
                            pad_h // 2, pad_h - pad_h // 2])

        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class MobileUNetV3_Small_CPU(nn.Module):
    def __init__(self, num_classes=1):
        super(MobileUNetV3_Small_CPU, self).__init__()

        self.encoder = MobileNetV3_Small_Encoder()

        # 解码器
        self.decoder1 = DecoderBlock(576, 96, 64)
        self.decoder2 = DecoderBlock(64, 40, 32)
        self.decoder3 = DecoderBlock(32, 24, 24)
        self.decoder4 = DecoderBlock(24, 24, 16)
        self.decoder5 = DecoderBlock(16, 16, 16)

        self.final_conv = nn.Conv2d(16, num_classes, 1)

        # 添加最终上采样层：192x192 -> 384x384
        self.final_upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x):
        # 保存输入尺寸
        input_size = x.shape[2:]

        encoded, skip_features = self.encoder(x)

        d1 = self.decoder1(encoded, skip_features[4])
        d2 = self.decoder2(d1, skip_features[3])
        d3 = self.decoder3(d2, skip_features[2])
        d4 = self.decoder4(d3, skip_features[1])
        d5 = self.decoder5(d4, skip_features[0])

        out = self.final_conv(d5)

        # 最终上采样到 384x384
        out = self.final_upsample(out)

        # 双重保险：如果尺寸仍不匹配，强制插值
        if out.shape[2:] != input_size:
            out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)

        return out




class YourDataset(Dataset):

    def __init__(self, image_dir, label_dir, img_size=(384, 384), transform=True):
        """
        参数:
            image_dir: 图像文件夹路径 (如: 'train/image/' 或 'val/image/')
            label_dir: 标注文件夹路径 (如: 'train/label/' 或 'val/label/')
            img_size: 输入图像大小
            transform: 是否进行数据增强
        """
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.img_size = img_size
        self.transform = transform

        # 获取所有图像文件
        self.images = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.PNG']:
            self.images.extend(glob.glob(os.path.join(image_dir, ext)))

        self.images = sorted(list(set(self.images)))

        print(f"找到 {len(self.images)} 张图像")

        # 验证标注文件是否存在
        missing = 0
        for img_path in self.images[:10]:  # 只检查前10张
            if not self._find_label(img_path):
                missing += 1

        if missing > 0:
            print(f"警告: 有图像找不到对应的标注文件")

    def _find_label(self, img_path):
        """根据图像路径查找对应的标注文件"""
        img_name = os.path.basename(img_path)
        base_name = os.path.splitext(img_name)[0]

        # 尝试常见的标注文件扩展名
        for ext in ['.png', '.PNG', '.jpg', '.JPG', '.tif', '.TIF']:
            label_path = os.path.join(self.label_dir, base_name + ext)
            if os.path.exists(label_path):
                return label_path

        # 尝试使用相同的文件名
        label_path = os.path.join(self.label_dir, img_name)
        if os.path.exists(label_path):
            return label_path

        return None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 加载图像
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')

        # 加载标注
        label_path = self._find_label(img_path)
        if label_path is None:
            mask = Image.new('L', image.size, 0)
            print(f"警告: {img_path} 找不到标注文件")
        else:
            # 重要：保持彩色模式读取
            mask_color = Image.open(label_path).convert('RGB')
            mask_np = np.array(mask_color)

            # === 调试代码：打印前10张图的红色通道信息 ===
            if idx < 10:  # 只调试前10张图
                print(f"\n=== 调试图片 {idx}: {os.path.basename(img_path)} ===")
                print(f"标注图片形状: {mask_np.shape}")
                print(f"标注图片数据类型: {mask_np.dtype}")

                # 统计各通道的值
                r_channel = mask_np[:, :, 0]
                g_channel = mask_np[:, :, 1]
                b_channel = mask_np[:, :, 2]

                # print(f"R通道 - 最小值: {r_channel.min()}, 最大值: {r_channel.max()}, 均值: {r_channel.mean():.2f}")
                # print(f"G通道 - 最小值: {g_channel.min()}, 最大值: {g_channel.max()}, 均值: {g_channel.mean():.2f}")
                # print(f"B通道 - 最小值: {b_channel.min()}, 最大值: {b_channel.max()}, 均值: {b_channel.mean():.2f}")

                # 看看哪些像素被认为是红色
                r_condition = r_channel > 100
                g_condition = g_channel == 0
                b_condition = b_channel == 0
                is_water = r_condition & g_condition & b_condition

                print(f"R>100 的像素数: {r_condition.sum()}")
                print(f"G<50 的像素数: {g_condition.sum()}")
                print(f"B<50 的像素数: {b_condition.sum()}")
                print(f"同时满足三个条件的像素数 (被认为是水体的): {is_water.sum()}")
                print(f"图片总像素数: {r_channel.size}")

                # 显示一个小区域的值
                # print("\n左上角5x5区域的RGB值:")
                # for i in range(min(5, mask_np.shape[0])):
                #     for j in range(min(5, mask_np.shape[1])):
                #         print(f"({mask_np[i, j, 0]:3d},{mask_np[i, j, 1]:3d},{mask_np[i, j, 2]:3d})", end=" ")
                #     print()
            # === 结束调试 ===

            # 检测红色（水体）
            r_channel = mask_np[:, :, 0]
            g_channel = mask_np[:, :, 1]
            b_channel = mask_np[:, :, 2]


            is_water = (r_channel > 100) & (g_channel == 0) & (b_channel == 0)

            # 转换为二值mask (1表示水体，0表示陆地)
            mask = is_water.astype(np.float32)

            # 转回PIL Image以便resize
            mask = Image.fromarray((mask * 255).astype(np.uint8))

        # 确保图像和掩码尺寸一致
        if image.size != mask.size:
            mask = mask.resize(image.size, Image.NEAREST)

        # 调整到目标尺寸
        image = image.resize(self.img_size, Image.BILINEAR)
        mask = mask.resize(self.img_size, Image.NEAREST)

        # 转换为numpy数组
        image = np.array(image).astype(np.float32) / 255.0
        mask = np.array(mask).astype(np.float32) / 255.0  # 现在已经是正确的二值图

        # 数据增强（只在训练时使用）
        if self.transform:
            image, mask = self._augment(image, mask)

        # 转换为tensor (C, H, W)
        image = torch.from_numpy(image.transpose(2, 0, 1))
        mask = torch.from_numpy(mask).unsqueeze(0)  # (1, H, W)

        return image, mask

    def _augment(self, image, mask):
        """简单的数据增强"""
        import random

        # 随机水平翻转
        if random.random() > 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()

        # 随机垂直翻转
        if random.random() > 0.5:
            image = np.flipud(image).copy()
            mask = np.flipud(mask).copy()

        return image, mask


# ==================== 损失函数 ====================

class CombinedLoss(nn.Module):
    def __init__(self, dice_weight=0.5, bce_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss()

    def dice_loss(self, pred, target, smooth=1e-6):
        """
        更稳定的 Dice Loss 实现
        pred: logits (未经过 sigmoid)
        target: 二值标签 (0或1)
        """
        # 对 pred 做 sigmoid 得到概率
        pred = torch.sigmoid(pred)

        # 将 pred 和 target 展平
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)

        # 计算交集和并集
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()

        # Dice coefficient
        dice = (2. * intersection + smooth) / (union + smooth)

        return 1 - dice

    def forward(self, pred, target):
        bce = self.bce(pred, target)
        dice = self.dice_loss(pred, target)

        # 可以打印出来看看两个 loss 的比例
        print(f'BCE: {bce.item():.4f}, Dice: {dice.item():.4f}')

        return self.bce_weight * bce + self.dice_weight * dice

# ==================== CPU训练器 ====================

class CPUTrainer:
    def __init__(self, model, learning_rate=5e-4):
        self.model = model
        self.device = torch.device('cpu')
        self.model = self.model.to(self.device)

        self.criterion = CombinedLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-5
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=20, gamma=0.5
        )

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0

        pbar = tqdm(train_loader, desc='Training')
        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            loss.backward()

            # === 添加梯度检查 ===
            if batch_idx == 0:  # 只在第一个batch检查
                total_norm = 0
                for p in self.model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                print(f'Gradient norm: {total_norm:.6f}')

                # 如果梯度太小，发出警告
                if total_norm < 1e-6:
                    print('⚠️ 警告：梯度几乎为零，可能存在梯度消失！')
            # === 结束梯度检查 ===

            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        return total_loss / len(train_loader)

    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        iou_scores = []

        # 新增：统计水体像素
        total_water_pixels = 0
        total_pixels = 0
        all_zeros_count = 0
        all_ones_count = 0

        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc='Validating'):
                images = images.to(self.device)
                masks = masks.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                total_loss += loss.item()

                # 计算IoU
                pred = torch.sigmoid(outputs) > 0.5
                pred_np = pred.cpu().numpy()
                masks_np = masks.cpu().numpy()

                # === 新增：统计信息 ===
                batch_water = masks_np.sum()
                batch_pixels = masks_np.size
                total_water_pixels += batch_water
                total_pixels += batch_pixels

                # 检查预测是否全0或全1
                for i in range(pred_np.shape[0]):
                    if pred_np[i].sum() == 0:
                        all_zeros_count += 1
                    elif pred_np[i].sum() == pred_np[i].size:
                        all_ones_count += 1
                # === 结束统计 ===

                intersection = (pred & masks.bool()).sum().float()
                union = (pred | masks.bool()).sum().float()
                iou = (intersection + 1e-6) / (union + 1e-6)
                iou_scores.append(iou.item())

        avg_loss = total_loss / len(val_loader)
        avg_iou = np.mean(iou_scores) if iou_scores else 0

        # === 打印统计信息 ===
        water_percentage = (total_water_pixels / total_pixels) * 100
        print(f"\n[验证集统计] 水体占比: {water_percentage:.2f}%")
        print(f"[验证集统计] 全0预测: {all_zeros_count}张, 全1预测: {all_ones_count}张")
        print(f"[验证集统计] 总验证图片: {len(val_loader.dataset)}张")
        # === 结束打印 ===

        return avg_loss, avg_iou

    def train(self, train_loader, val_loader, epochs=50, save_path='best_model.pth'):
        best_iou = 0

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print(f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            train_loss = self.train_epoch(train_loader)
            val_loss, val_iou = self.validate(val_loader)

            self.scheduler.step()

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

            # 保存最佳模型
            if val_iou > best_iou:
                best_iou = val_iou
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_iou': best_iou,
                    'train_loss': train_loss,
                    'val_loss': val_loss
                }, save_path)
                print(f"✓ 模型已保存 (IoU: {best_iou:.4f})")

        print(f"\n训练完成! 最佳IoU: {best_iou:.4f}")
        return best_iou


# ==================== 推理类 ====================

class CPUInference:
    def __init__(self, model_path):
        self.device = torch.device('cpu')
        self.model = MobileUNetV3_Small_CPU(num_classes=1)

        checkpoint = torch.load(model_path, map_location=self.device,weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"模型加载成功! 最佳IoU: {checkpoint.get('best_iou', 'N/A')}")

    def predict(self, image, threshold=0.5):
        """
        预测水体掩码
        """
        # 预处理
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        # 关键：确保是 RGB 模式
        if image.mode != 'RGB':
            image = image.convert('RGB')

        original_size = image.size
        image = image.resize((384, 384), Image.BILINEAR)

        # 转换为tensor
        image_np = np.array(image).astype(np.float32) / 255.0

        # 检查维度，确保是 (H, W, 3)
        if len(image_np.shape) != 3 or image_np.shape[2] != 3:
            raise ValueError(f"图像必须是 RGB 格式，当前形状: {image_np.shape}")

        image_tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        # 推理
        with torch.no_grad():
            output = self.model(image_tensor)
            prob = torch.sigmoid(output).cpu().numpy()[0, 0]

        # 后处理
        mask = (prob > threshold).astype(np.uint8) * 255
        mask_pil = Image.fromarray(mask)
        mask_pil = mask_pil.resize(original_size, Image.NEAREST)

        # 统计
        water_pixels = np.sum(mask > 0)
        total_pixels = mask.size
        water_percentage = (water_pixels / total_pixels) * 100

        return mask_pil, water_pixels, water_percentage