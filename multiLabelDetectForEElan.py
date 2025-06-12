import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont
import os
from tqdm import tqdm
import time
import numpy as np
import json
from pathlib import Path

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

# 使用你的ImprovedMultiLabelNet模型
class MaterialDetector:
    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # 加载模型
        self.model = ImprovedMultiLabelNet().to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print("Model loaded successfully")

        # 计算模型信息
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model parameters: {total_params:,}")

        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((448, 448)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])

        # 类别映射
        self.object_classes = ['人脸', '人体', '普通物体']
        self.feature_classes = ['无特征', '有歧义', '特征明显']
        self.material_classes = ['反光', '漫反射', '透明']
        self.color_classes = ['深黑', '浅色', '暖色', '深灰']
        self.marker_classes = ['无标记点', '有标记点']

        # 加载字体
        try:
            self.font = ImageFont.truetype("simhei.ttf", 15)
            print("Font loaded successfully")
        except:
            print("Warning: Chinese font not found, using default font")
            self.font = ImageFont.load_default()

    def detect_folder(self, input_folder, output_folder):
        """处理整个文件夹的图片"""
        os.makedirs(output_folder, exist_ok=True)
        results_folder = os.path.join(output_folder, 'results')
        os.makedirs(results_folder, exist_ok=True)

        image_files = [f for f in os.listdir(input_folder)
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

        all_results = {}
        print(f"\nProcessing {len(image_files)} images...")
        start_time = time.time()

        for image_file in tqdm(image_files, desc="Processing"):
            try:
                input_path = os.path.join(input_folder, image_file)
                output_path = os.path.join(results_folder, f'result_{image_file}')
                results = self.process_single_image(input_path, output_path)
                all_results[image_file] = results
            except Exception as e:
                print(f"\nError processing {image_file}: {str(e)}")
                all_results[image_file] = {"error": str(e)}

        total_time = time.time() - start_time
        results_json = os.path.join(output_folder, 'detection_results.json')
        with open(results_json, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=4)

        print(f"\nProcessing completed:")
        print(f"Total images processed: {len(image_files)}")
        print(f"Total time: {total_time:.2f} seconds")
        print(f"Results saved to: {results_json}")

        return all_results

    def process_single_image(self, input_path, output_path):
        # 类别判断
        """处理单张图片"""
        # 读取图片
        original_image = Image.open(input_path).convert('RGB')

        # 预处理图片
        image = self.transform(original_image).unsqueeze(0).to(self.device)

        # 进行预测
        with torch.no_grad():
            outputs = self.model(image)

        # 处理输出
        outputs = outputs[0].cpu().numpy()

        # class_threshold = 0.5  # 设定阈值为0.7
        # hunman_threshold = 0.8
        # face_threshold = 0.9
        # reflect_threshold = 0.8
        class_threshold = 0.7  # 设定阈值为0.7
        hunman_threshold = 0.7
        face_threshold = 0.7
        reflect_threshold = 0.7

        # 解析预测结果
        def get_object_class_and_conf(probs):
            face_prob = probs[0]  # 人脸概率
            body_prob = probs[1]  # 人体概率
            if face_prob > face_threshold or body_prob > hunman_threshold:
                return ('人脸', face_prob) if face_prob > body_prob else ('人体', body_prob)
            return ('普通物体', probs[2])

        def get_feature_class_and_conf(probs):
            no_feature_prob = probs[0]  # 无特征概率
            ambiguous_prob = probs[1]  # 有歧义概率
            if no_feature_prob > class_threshold or ambiguous_prob > class_threshold:
                return ('无特征', no_feature_prob) if no_feature_prob > ambiguous_prob else ('有歧义', ambiguous_prob)
            return ('特征明显', probs[2])

        def get_material_class_and_conf(probs):
            reflective_prob = probs[0]  # 反光概率
            transparent_prob = probs[2]  # 透明概率
            if reflective_prob > reflect_threshold or transparent_prob > class_threshold:
                return ('反光', reflective_prob) if reflective_prob > transparent_prob else ('透明', transparent_prob)
            return ('漫反射', probs[1])

        def get_marker_class_and_conf(probs):
            has_marker_prob = probs[1]  # 有标记点概率
            no_marker_prob = probs[0]  # 无标记点概率
            return ('有标记点', has_marker_prob) if has_marker_prob > hunman_threshold else ('无标记点', no_marker_prob)

        # 获取结果和对应的置信度
        object_result, object_conf = get_object_class_and_conf(outputs[0:3])
        feature_result, feature_conf = get_feature_class_and_conf(outputs[3:6])
        material_result, material_conf = get_material_class_and_conf(outputs[6:9])
        color_idx = outputs[9:13].argmax()
        color_result = self.color_classes[color_idx]
        color_conf = float(outputs[9:13][color_idx])
        marker_result, marker_conf = get_marker_class_and_conf(outputs[13:15])

        results = {
            '物品': object_result,
            '特征': feature_result,
            '材质': material_result,
            '颜色': color_result,
            '标记': marker_result
        }

        confidences = {
            '物品': float(object_conf),
            '特征': float(feature_conf),
            '材质': float(material_conf),
            '颜色': float(color_conf),
            '标记': float(marker_conf)
        }

        # 在图片上绘制结果
        self.draw_results(original_image, results, confidences)

        # 保存结果图片
        original_image.save(output_path)

        # 返回包含置信度的结果
        return {
            'predictions': results,
            'confidences': confidences
        }

    def draw_results(self, image, results, confidences):
        """在图片上绘制结果"""
        draw = ImageDraw.Draw(image)

        # 绘制半透明背景
        bg_height = 100
        overlay = Image.new('RGBA', (400, bg_height), (255, 255, 255, 100))
        image.paste(overlay, (0, 0), overlay)

        # 在左上角绘制结果
        y_position = 5
        for key, value in results.items():
            confidence = confidences[key]
            text = f"{key}: {value} ({confidence:.2f})"
            draw.text((5, y_position), text,
                      fill=(255, 0, 0), font=self.font)
            y_position += 15

def main():
    # 设置路径
    model_path = 'checkpoints/checkpoint_epoch_80_20250116_093315.pt'  # 替换为你的模型路径
    input_folder = 'D:/work/yolov5/data/06 - 1231测试集'  # 替换为测试图片文件夹路径
    output_folder = 'runs/detect/multiLabelDetectForEElan'  # 替换为输出结果文件夹路径

    # 初始化检测器
    detector = MaterialDetector(model_path)

    # 处理文件夹
    results = detector.detect_folder(input_folder, output_folder)

if __name__ == '__main__':
    main()