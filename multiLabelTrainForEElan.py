import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
from datetime import datetime
import json
from tqdm import tqdm
import time
from tabulate import tabulate
import logging
import sys

# 数据增强transforms
train_transform = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class E_ELAN_Block(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride=1):
        super().__init__()

        # 第一组分支
        self.branch1_1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, stride),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(),
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU()
        )

        self.branch1_2 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, stride),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(),
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU()
        )

        self.branch1_3 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, stride),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(),
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU()
        )

        # 第一次融合
        self.fusion1 = nn.Sequential(
            nn.Conv2d(mid_channels * 3, mid_channels * 2, 1),
            nn.BatchNorm2d(mid_channels * 2),
            nn.SiLU()
        )

        # 第二组分支
        self.branch2_1 = nn.Sequential(
            nn.Conv2d(mid_channels * 2, mid_channels, 3, 1, 1),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(),
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU()
        )

        self.branch2_2 = nn.Sequential(
            nn.Conv2d(mid_channels * 2, mid_channels, 3, 1, 1),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(),
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU()
        )

        # 最终融合
        self.fusion2 = nn.Sequential(
            nn.Conv2d(mid_channels * 4, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )

        # 残差连接
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride),
            nn.BatchNorm2d(out_channels)
        ) if stride != 1 or in_channels != out_channels else nn.Identity()

    def forward(self, x):
        # 第一组分支处理
        feat1 = self.branch1_1(x)
        feat2 = self.branch1_2(x)
        feat3 = self.branch1_3(x)

        # 第一次特征融合
        fusion1 = self.fusion1(torch.cat([feat1, feat2, feat3], dim=1))

        # 第二组分支处理
        feat4 = self.branch2_1(fusion1)
        feat5 = self.branch2_2(fusion1)

        # 最终特征融合
        out = self.fusion2(torch.cat([fusion1, feat4, feat5], dim=1))

        # 添加残差连接
        return out + self.shortcut(x)


class E_ELAN_Stage(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, num_blocks, stride=2):
        super().__init__()

        blocks = []
        blocks.append(E_ELAN_Block(in_channels, mid_channels, out_channels, stride))

        for _ in range(1, num_blocks):
            blocks.append(E_ELAN_Block(out_channels, mid_channels, out_channels))

        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)


class ImprovedMultiLabelNet(nn.Module):
    def __init__(self):
        super().__init__()

        # 初始卷积
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(3, stride=2, padding=1)
        )

        # E-ELAN stages
        self.stage1 = E_ELAN_Stage(64, 64, 256, num_blocks=3)
        self.stage2 = E_ELAN_Stage(256, 128, 512, num_blocks=4)
        self.stage3 = E_ELAN_Stage(512, 256, 1024, num_blocks=6)
        self.stage4 = E_ELAN_Stage(1024, 512, 2048, num_blocks=3)

        # 全局池化
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # 分类头
        self.fc_object = nn.Linear(2048, 3)  # 目标类别
        self.fc_feature = nn.Linear(2048, 3)  # 特征明显度
        self.fc_material = nn.Linear(2048, 3)  # 材质特性
        self.fc_color = nn.Linear(2048, 4)  # 颜色特性
        self.fc_marker = nn.Linear(2048, 2)  # 标记点

        # 权重初始化
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 特征提取
        x = self.conv1(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        # 全局池化
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)

        # 多头输出
        out_object = torch.softmax(self.fc_object(x), dim=1)
        out_feature = torch.softmax(self.fc_feature(x), dim=1)
        out_material = torch.softmax(self.fc_material(x), dim=1)
        out_color = torch.softmax(self.fc_color(x), dim=1)
        out_marker = torch.softmax(self.fc_marker(x), dim=1)

        return torch.cat((out_object, out_feature, out_material, out_color, out_marker), dim=1)


class MultiLabelDataset(Dataset):
    def __init__(self, img_dir, label_file, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.data = []

        with open(label_file, 'r') as f:
            for line in f:
                img_name, *labels = line.strip().split()
                labels = [int(x) for x in labels]
                self.data.append((img_name, labels))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name, labels = self.data[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        # 将标签转换为5个one-hot向量
        target = torch.tensor(labels, dtype=torch.float32)
        return image, target


# 自定义多标签分类网络
class MultiLabelNet(nn.Module):
    def __init__(self):
        super(MultiLabelNet, self).__init__()
        # 使用预训练的ResNet152作为backbone
        self.backbone = torch.hub.load('pytorch/vision:v0.10.0', 'resnet152', pretrained=True)
        in_features = self.backbone.fc.in_features  # ResNet152的in_features是2048，而ResNet50是2048

        # 移除最后的全连接层
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

        # 为每个类别组添加单独的分类头
        self.fc_object = nn.Linear(in_features, 3)  # 目标类别
        self.fc_feature = nn.Linear(in_features, 3)  # 特征明显度
        self.fc_material = nn.Linear(in_features, 3)  # 材质特性
        self.fc_color = nn.Linear(in_features, 4)  # 颜色特性
        self.fc_marker = nn.Linear(in_features, 2)  # 标记点

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)

        out_object = torch.softmax(self.fc_object(x), dim=1)
        out_feature = torch.softmax(self.fc_feature(x), dim=1)
        out_material = torch.softmax(self.fc_material(x), dim=1)
        out_color = torch.softmax(self.fc_color(x), dim=1)
        out_marker = torch.softmax(self.fc_marker(x), dim=1)

        return torch.cat((out_object, out_feature, out_material, out_color, out_marker), dim=1)


class DynamicWeightedLoss(nn.Module):
    def __init__(self, num_classes_per_group=[3, 3, 3, 4, 2]):
        super(DynamicWeightedLoss, self).__init__()
        self.num_classes_per_group = num_classes_per_group
        self.group_weights = nn.Parameter(torch.ones(len(num_classes_per_group)))
        total_classes = sum(num_classes_per_group)
        # 为每个类别初始化正样本权重
        self.pos_weights = torch.ones(total_classes)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pos_weights = self.pos_weights.to(self.device)

    def update_weights(self, dataset):
        """更新每个类别的正负样本权重"""
        # 收集所有标签
        all_labels = []
        for _, labels in dataset:
            all_labels.append(labels.cpu().numpy())
        all_labels = np.vstack(all_labels)

        # 计算每个类别的正负样本比例
        total_samples = len(all_labels)
        pos_counts = np.sum(all_labels, axis=0)  # 每个类别的正样本数
        neg_counts = total_samples - pos_counts  # 每个类别的负样本数

        # 计算权重：负样本数/正样本数，平衡正负样本的重要性
        pos_weights = neg_counts / (pos_counts + 1e-5)
        self.pos_weights = torch.FloatTensor(pos_weights).to(self.device)

        print("Positive sample weights:")
        start_idx = 0
        for i, num_classes in enumerate(self.num_classes_per_group):
            group_weights = self.pos_weights[start_idx:start_idx + num_classes]
            if i == 0:
                print(f"Object category weights: {group_weights}")
            elif i == 1:
                print(f"Feature prominence weights: {group_weights}")
            elif i == 2:
                print(f"Material property weights: {group_weights}")
            elif i == 3:
                print(f"Color property weights: {group_weights}")
            elif i == 4:
                print(f"Marker weights: {group_weights}")
            start_idx += num_classes

    def forward(self, outputs, targets):
        """
        outputs: 模型预测输出 [batch_size, total_classes]
        targets: 真实标签 [batch_size, total_classes]
        """
        total_loss = 0
        start_idx = 0

        # 对每个分组分别计算损失
        for i, num_classes in enumerate(self.num_classes_per_group):
            group_outputs = outputs[:, start_idx:start_idx + num_classes]
            group_targets = targets[:, start_idx:start_idx + num_classes]
            group_weights = self.pos_weights[start_idx:start_idx + num_classes]

            # 计算加权二元交叉熵损失
            # 对正样本(target=1)和负样本(target=0)分别计算损失
            pos_loss = -group_targets * torch.log(group_outputs + 1e-5) * group_weights.unsqueeze(0)
            neg_loss = -(1 - group_targets) * torch.log(1 - group_outputs + 1e-5)

            # 合并正负样本损失
            group_loss = (pos_loss + neg_loss).mean(dim=1).mean()

            # 应用组权重
            total_loss += self.group_weights[i] * group_loss
            start_idx += num_classes

        return total_loss

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0, checkpoint_path='checkpoint.pt'):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.checkpoint_path = checkpoint_path

    def __call__(self, val_loss, model, optimizer, epoch, metrics):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model, optimizer, val_loss, epoch, metrics)
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(model, optimizer, val_loss, epoch, metrics)
            self.counter = 0

    def save_checkpoint(self, model, optimizer, val_loss, epoch, metrics):
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'val_loss': val_loss,
            'metrics': metrics
        }, self.checkpoint_path)


def load_checkpoint(model, optimizer, checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['val_loss'], checkpoint['metrics']


def calculate_metrics(outputs, labels):
    # 将输出转换为类别预测
    predictions = []
    true_labels = labels.cpu().numpy()
    outputs = outputs.cpu().detach().numpy()

    # 分别处理每个类别组
    start_indices = [0, 3, 6, 9, 13]
    end_indices = [3, 6, 9, 13, 15]

    for i in range(len(start_indices)):
        start = start_indices[i]
        end = end_indices[i]
        group_preds = outputs[:, start:end]
        predictions.append(np.argmax(group_preds, axis=1))

    predictions = np.concatenate([pred.reshape(-1, 1) for pred in predictions], axis=1)

    # 计算每个类别组的指标
    metrics = {}
    category_names = ['object', 'feature', 'material', 'color', 'marker']

    for i, name in enumerate(category_names):
        true = true_labels[:, start_indices[i]:end_indices[i]]
        pred = predictions[:, i:i + 1]

        metrics[f'{name}_precision'] = precision_score(true.argmax(axis=1), pred, average='weighted')
        metrics[f'{name}_recall'] = recall_score(true.argmax(axis=1), pred, average='weighted')
        metrics[f'{name}_f1'] = f1_score(true.argmax(axis=1), pred, average='weighted')

    # 计算整体指标
    metrics['overall_precision'] = np.mean([metrics[f'{name}_precision'] for name in category_names])
    metrics['overall_recall'] = np.mean([metrics[f'{name}_recall'] for name in category_names])
    metrics['overall_f1'] = np.mean([metrics[f'{name}_f1'] for name in category_names])

    return metrics


def validate_model(model, val_loader, criterion, device, logger=None):
    model.eval()
    val_loss = 0.0
    all_outputs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            all_outputs.append(outputs)
            all_labels.append(labels)

    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels)
    metrics = calculate_metrics(all_outputs, all_labels)

    if logger:
        logger.info(f"Validation - Loss: {val_loss/len(val_loader):.4f}")
        logger.info(f"Validation - Overall F1: {metrics['overall_f1']:.4f}")

    return val_loss / len(val_loader), metrics


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, num_epochs, checkpoint_dir):
    os.makedirs(checkpoint_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    checkpoint_path = os.path.join(checkpoint_dir, f'model_{timestamp}.pt')
    metrics_path = os.path.join(checkpoint_dir, f'metrics_{timestamp}.json')
    log_file = os.path.join(checkpoint_dir, f'training_{timestamp}.log')

    # 设置日志
    logger = setup_logger(log_file)
    logger.info(f"Starting training at {timestamp}")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"Training on device: {device}")

    early_stopping = EarlyStopping(patience=50, checkpoint_path=checkpoint_path)
    history = {'train_loss': [], 'val_loss': [], 'metrics': [], 'lr': []}
    best_metrics = None
    best_epoch = 0

    # 性能指标记录器
    train_loss_meter = AverageMeter('Train Loss', ':.4f')
    val_loss_meter = AverageMeter('Val Loss', ':.4f')
    batch_time_meter = AverageMeter('Batch Time', ':6.3f')
    data_time_meter = AverageMeter('Data Time', ':6.3f')

    # 记录开始时间
    total_start_time = time.time()

    # 创建epoch进度条
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        model.train()
        train_loss_meter.reset()
        batch_time_meter.reset()
        data_time_meter.reset()

        # 训练阶段
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            train_loss_meter.update(loss.item(), images.size(0))

        # 验证阶段
        val_loss, metrics = validate_model(model, val_loader, criterion, device)
        val_loss_meter.update(val_loss)

        # 更新历史记录
        history['train_loss'].append(train_loss_meter.avg)
        history['val_loss'].append(val_loss)
        history['metrics'].append(metrics)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        # 更新最佳指标
        if best_metrics is None or metrics['overall_f1'] > best_metrics['overall_f1']:
            best_metrics = metrics.copy()
            best_epoch = epoch + 1

        # 计算epoch耗时
        epoch_time = time.time() - epoch_start_time

        # 打印epoch总结
        logger.info(f'\nEpoch [{epoch + 1}/{num_epochs}] Summary:')
        logger.info(f'Time taken: {epoch_time:.2f}s')
        logger.info(f'Training Loss: {train_loss_meter.avg:.4f}')
        logger.info(f'Validation Loss: {val_loss:.4f}')
        logger.info(f'Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')

        # 使用表格打印详细指标
        metrics_table = []
        headers = ['Category', 'Precision', 'Recall', 'F1-Score']
        categories = ['object', 'feature', 'material', 'color', 'marker']

        for category in categories:
            metrics_table.append([
                category,
                f"{metrics[f'{category}_precision']:.4f}",
                f"{metrics[f'{category}_recall']:.4f}",
                f"{metrics[f'{category}_f1']:.4f}"
            ])

        metrics_table.append([
            'Average',
            f"{metrics['overall_precision']:.4f}",
            f"{metrics['overall_recall']:.4f}",
            f"{metrics['overall_f1']:.4f}"
        ])

        logger.info('\nValidation Metrics:')
        logger.info('\n' + tabulate(metrics_table, headers=headers, tablefmt='grid'))

        # GPU使用情况
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.max_memory_allocated() / 1024 ** 2
            logger.info(f'GPU Memory Used: {gpu_memory:.1f} MB')

        # 早停检查
        early_stopping(val_loss, model, optimizer, epoch, metrics)
        if early_stopping.early_stop:
            logger.info("Early stopping triggered")
            break

        # 保存阶段性检查点
        if (epoch + 1) % 20 == 0:
            checkpoint_file = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch + 1}_{timestamp}.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'train_loss': train_loss_meter.avg,
                'val_loss': val_loss,
                'metrics': metrics,
                'history': history
            }, checkpoint_file)
            logger.info(f'Saved checkpoint: {checkpoint_file}')

        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 打印简单的进度信息到控制台
        print(f'Epoch [{epoch + 1}/{num_epochs}] - '
              f'Train Loss: {train_loss_meter.avg:.4f}, '
              f'Val Loss: {val_loss:.4f}, '
              f'F1: {metrics["overall_f1"]:.4f}')

    # 训练结束统计
    total_time = time.time() - total_start_time
    logger.info(f"\nTraining completed in {total_time / 3600:.2f} hours")
    logger.info(f"Best epoch: {best_epoch} with F1 score: {best_metrics['overall_f1']:.4f}")
    logger.info(f"Best metrics: {json.dumps(best_metrics, indent=2)}")

    # 保存训练历史
    with open(metrics_path, 'w') as f:
        json.dump({
            'history': history,
            'best_metrics': best_metrics,
            'best_epoch': best_epoch,
            'total_time': total_time
        }, f, indent=4)

    return history, best_metrics

# 日志设置
def setup_logger(log_file):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger()

# 性能指标跟踪器
class AverageMeter:
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 创建数据加载器
    train_dataset = MultiLabelDataset(
        img_dir='D:/work/yolov5/data/objectMaterial/train/train-1',
        label_file='D:/work/jupyterNotebook/多标签数据处理/train_list.txt',
        transform=train_transform
    )

    val_dataset = MultiLabelDataset(
        img_dir='D:/work/yolov5/data/objectMaterial/train/val-1',
        label_file='D:/work/jupyterNotebook/多标签数据处理/val_list.txt',
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    # 使用改进的模型
    model = ImprovedMultiLabelNet().to(device)
    criterion = DynamicWeightedLoss().to(device)
    # 使用带有warmup的学习率调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.001,
        epochs=500,
        steps_per_epoch=len(train_loader),
        pct_start=0.1
    )

    # 在训练开始前更新权重
    # criterion.update_weights(train_dataset)

    # 训练模型
    checkpoint_dir = 'checkpoints'
    # 训练模型
    history, best_metrics = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=500,
        checkpoint_dir=checkpoint_dir
    )

    print("\nTraining Complete!")
    print("\nBest Model Performance:")
    print(json.dumps(best_metrics, indent=2))

    # 加载最佳模型进行预测
    best_model = MultiLabelNet().to(device)
    best_optimizer = torch.optim.AdamW(best_model.parameters(), lr=0.001)
    epoch, best_val_loss, best_metrics = load_checkpoint(
        best_model,
        best_optimizer,
        os.path.join(checkpoint_dir, sorted(os.listdir(checkpoint_dir))[-1])
    )

    print("\nBest Model Performance:")
    print(f"Best Epoch: {epoch}")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print("Best Metrics:", json.dumps(best_metrics, indent=2))


if __name__ == '__main__':
    main()