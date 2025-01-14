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
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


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

# 2. 自定义损失函数
# class DynamicWeightedLoss(nn.Module):
#     def __init__(self, num_classes_per_group=[3, 3, 3, 4, 2]):
#         super(DynamicWeightedLoss, self).__init__()
#         self.num_classes_per_group = num_classes_per_group
#         self.group_weights = nn.Parameter(torch.ones(len(num_classes_per_group)))
#         # 初始化class_weights为均匀权重
#         total_classes = sum(num_classes_per_group)
#         self.class_weights = torch.ones(total_classes) / total_classes
#         self.smoothing = 0.1
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.class_weights = self.class_weights.to(self.device)
#
#     def forward(self, outputs, targets):
#         loss = 0
#         start_idx = 0
#
#         for i, num_classes in enumerate(self.num_classes_per_group):
#             group_outputs = outputs[:, start_idx:start_idx + num_classes]
#             group_targets = targets[:, start_idx:start_idx + num_classes]
#
#             # 标签平滑
#             smoothed_targets = (1.0 - self.smoothing) * group_targets + \
#                              self.smoothing / num_classes
#
#             # 获取当前组的权重
#             current_weights = self.class_weights[start_idx:start_idx + num_classes]
#
#             # 计算每个组的损失
#             group_loss = -(smoothed_targets * torch.log(group_outputs + 1e-5) * \
#                           current_weights.unsqueeze(0)).sum(dim=1).mean()
#
#             # 应用动态组权重
#             loss += self.group_weights[i] * group_loss
#             start_idx += num_classes
#
#         return loss
#
#     def update_class_weights(self, dataset):
#         """根据数据集分布更新类别权重"""
#         all_labels = []
#         for _, labels in dataset:
#             all_labels.append(labels.cpu().numpy())
#         all_labels = np.vstack(all_labels)
#
#         weights = []
#         start_idx = 0
#         for num_classes in self.num_classes_per_group:
#             group_labels = all_labels[:, start_idx:start_idx + num_classes]
#             class_counts = group_labels.sum(axis=0)
#             class_weights = 1.0 / (class_counts + 1e-5)
#             class_weights = class_weights / class_weights.sum()
#             weights.extend(class_weights)
#             start_idx += num_classes
#
#         self.class_weights = torch.FloatTensor(weights).to(self.device)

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


# 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs, checkpoint_dir):
    os.makedirs(checkpoint_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    checkpoint_path = os.path.join(checkpoint_dir, f'model_{timestamp}.pt')
    metrics_path = os.path.join(checkpoint_dir, f'metrics_{timestamp}.json')
    log_file = os.path.join(checkpoint_dir, f'training_{timestamp}.log')

    logger = setup_logger(log_file)
    early_stopping = EarlyStopping(patience=50, checkpoint_path=checkpoint_path)
    history = {'train_loss': [], 'val_loss': [], 'metrics': []}

    # 记录总参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Starting training with {total_params:,} total parameters, {trainable_params:,} trainable parameters")

    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_loss = AverageMeter('Loss', ':.4f')
        batch_time = AverageMeter('Time', ':6.3f')
        data_time = AverageMeter('Data', ':6.3f')

        progress = tqdm(enumerate(train_loader), total=len(train_loader),
                       desc=f'Epoch [{epoch + 1}/{num_epochs}]')
        end = time.time()

        for i, (images, labels) in progress:
            data_time.update(time.time() - end)

            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 更新指标
            train_loss.update(loss.item(), images.size(0))
            batch_time.update(time.time() - end)
            end = time.time()

            # 计算当前批次的预测准确率
            batch_metrics = calculate_metrics(outputs, labels)

            # 更新进度条信息
            progress.set_postfix({
                'loss': f'{train_loss.avg:.4f}',
                'batch_time': f'{batch_time.avg:.3f}s',
                'data_time': f'{data_time.avg:.3f}s',
                'lr': f'{optimizer.param_groups[0]["lr"]:.6f}',
                'obj_f1': f'{batch_metrics["object_f1"]:.3f}',
                'feat_f1': f'{batch_metrics["feature_f1"]:.3f}',
                'mat_f1': f'{batch_metrics["material_f1"]:.3f}'
            })

            # 每N个批次记录详细信息
            if i % 20 == 0:
                logger.info(
                    f'Epoch: [{epoch + 1}/{num_epochs}][{i}/{len(train_loader)}] '
                    f'Loss: {train_loss.avg:.4f} '
                    f'Batch Time: {batch_time.avg:.3f}s '
                    f'Data Time: {data_time.avg:.3f}s '
                    f'LR: {optimizer.param_groups[0]["lr"]:.6f} '
                    f'Object F1: {batch_metrics["object_f1"]:.3f} '
                    f'Feature F1: {batch_metrics["feature_f1"]:.3f} '
                    f'Material F1: {batch_metrics["material_f1"]:.3f}'
                )

        # 验证阶段
        val_loss, metrics = validate_model(model, val_loader, criterion, device)

        # 打印详细的验证结果
        logger.info(f'\nEpoch {epoch + 1} Summary:')
        logger.info(f'Training Loss: {train_loss.avg:.4f}')
        logger.info(f'Validation Loss: {val_loss:.4f}')

        # 使用表格形式打印每个类别的指标
        metrics_table = []
        headers = ['Category', 'Precision', 'Recall', 'F1-Score']
        for category in ['object', 'feature', 'material', 'color', 'marker']:
            metrics_table.append([
                category,
                f"{metrics[f'{category}_precision']:.4f}",
                f"{metrics[f'{category}_recall']:.4f}",
                f"{metrics[f'{category}_f1']:.4f}"
            ])

        # 添加平均值行
        metrics_table.append([
            'Average',
            f"{metrics['overall_precision']:.4f}",
            f"{metrics['overall_recall']:.4f}",
            f"{metrics['overall_f1']:.4f}"
        ])

        logger.info('\nValidation Metrics:')
        logger.info('\n' + tabulate(metrics_table, headers=headers, tablefmt='grid'))

        # 记录历史
        history['train_loss'].append(train_loss.avg)
        history['val_loss'].append(val_loss)
        history['metrics'].append(metrics)

        # GPU 使用信息
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.max_memory_allocated() / 1024**2
            logger.info(f'GPU Memory Used: {gpu_memory:.1f} MB')

        # 早停检查
        early_stopping(val_loss, model, optimizer, epoch, metrics)
        if early_stopping.early_stop:
            logger.info("Early stopping triggered")
            break

        # 保存阶段性检查点
        if (epoch + 1) % 5 == 0:
            checkpoint_file = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch + 1}_{timestamp}.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss.avg,
                'val_loss': val_loss,
                'metrics': metrics
            }, checkpoint_file)
            logger.info(f'Saved checkpoint: {checkpoint_file}')

        # 清理 GPU 缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 保存训练历史
    with open(metrics_path, 'w') as f:
        json.dump(history, f, indent=4)

    logger.info(f"\nTraining completed. Best validation loss: {early_stopping.best_loss:.4f}")
    return history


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


def validate_model(model, val_loader, criterion, device):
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

    return val_loss / len(val_loader), metrics


def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs, checkpoint_dir):
    os.makedirs(checkpoint_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    checkpoint_path = os.path.join(checkpoint_dir, f'model_{timestamp}.pt')
    metrics_path = os.path.join(checkpoint_dir, f'metrics_{timestamp}.json')

    early_stopping = EarlyStopping(patience=50, checkpoint_path=checkpoint_path)
    history = {'train_loss': [], 'val_loss': [], 'metrics': []}

    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss = train_loss / len(train_loader)

        # 验证阶段
        val_loss, metrics = validate_model(model, val_loader, criterion, device)

        # 记录历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['metrics'].append(metrics)

        print(f'Epoch [{epoch + 1}/{num_epochs}]')
        print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        print('Metrics:', json.dumps(metrics, indent=2))

        # 早停检查
        early_stopping(val_loss, model, optimizer, epoch, metrics)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    # 保存训练历史
    with open(metrics_path, 'w') as f:
        json.dump(history, f, indent=4)

    return history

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
        batch_size=32,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    model = MultiLabelNet().to(device)
    criterion = DynamicWeightedLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

    # 在训练开始前更新权重
    criterion.update_weights(train_dataset)

    # 训练模型
    checkpoint_dir = 'checkpoints'
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_epochs=500,
        checkpoint_dir=checkpoint_dir
    )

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