import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont
import os
from tqdm import tqdm
import time
import json
from pathlib import Path


# 定义模型结构
class MultiLabelNet(nn.Module):
    def __init__(self):
        super(MultiLabelNet, self).__init__()
        # 使用预训练的ResNet50作为backbone
        self.backbone = torch.hub.load('pytorch/vision:v0.10.0', 'resnet152', pretrained=True)
        in_features = self.backbone.fc.in_features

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


class MaterialDetector:
    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # 加载模型
        self.model = MultiLabelNet().to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print("Model loaded successfully")

        # 计算模型信息
        try:
            from thop import profile
            input = torch.randn(1, 3, 224, 224).to(self.device)
            flops, _ = profile(self.model, inputs=(input,))
            gflops = flops / 1e9
        except ImportError:
            print("thop not installed. Install with: pip install thop")
            gflops = 0

        total_layers = len(list(self.model.modules()))
        total_params = sum(p.numel() for p in self.model.parameters())
        total_gradients = 58174543  # ResNet152的固定梯度数

        print(f"Model summary: {total_layers} layers, {total_params:,} parameters, "
              f"{total_gradients:,} gradients, {gflops:.1f} GFLOPs")

        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # 类别映射（根据你的实际类别修改）
        self.object_classes = ['人脸', '人体', '普通物体']
        self.feature_classes = ['无特征', '有歧义', '特征明显']
        self.material_classes = ['反光', '漫反射', '透明']
        self.color_classes = ['深黑', '浅色', '暖色', '深灰']
        self.marker_classes = ['无标记点', '有标记点']

        # 加载字体
        try:
            self.font = ImageFont.truetype("simhei.ttf", 30)
            print("Font loaded successfully")
        except:
            print("Warning: Chinese font not found, using default font")
            self.font = ImageFont.load_default()

    def detect_folder(self, input_folder, output_folder):
        """处理整个文件夹的图片"""
        # 创建输出文件夹
        os.makedirs(output_folder, exist_ok=True)

        # 创建结果保存文件夹
        results_folder = os.path.join(output_folder, 'results')
        os.makedirs(results_folder, exist_ok=True)

        # 获取所有图片文件
        image_files = [f for f in os.listdir(input_folder)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

        # 初始化结果字典
        all_results = {}

        # 使用tqdm创建进度条
        print(f"\nProcessing {len(image_files)} images...")
        start_time = time.time()

        for image_file in tqdm(image_files, desc="Processing"):
            try:
                # 构建完整路径
                input_path = os.path.join(input_folder, image_file)
                output_path = os.path.join(results_folder, f'result_{image_file}')

                # 处理单张图片
                results = self.process_single_image(input_path, output_path)

                # 保存结果
                all_results[image_file] = results

            except Exception as e:
                print(f"\nError processing {image_file}: {str(e)}")
                all_results[image_file] = {"error": str(e)}

        # 计算处理时间
        total_time = time.time() - start_time
        # avg_time = total_time / len(image_files)

        # 保存所有结果到JSON文件
        results_json = os.path.join(output_folder, 'detection_results.json')
        with open(results_json, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=4)

        # 打印统计信息
        print(f"\nProcessing completed:")
        print(f"Total images processed: {len(image_files)}")
        print(f"Total time: {total_time:.2f} seconds")
        # print(f"Average time per image: {avg_time:.2f} seconds")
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

        class_threshold = 0.5  # 设定阈值为0.7
        hunman_threshold = 0.8
        face_threshold = 0.9
        reflect_threshold = 0.8

        # 解析预测结果
        def get_object_class(probs):
            face_prob = probs[0]  # 人脸概率
            body_prob = probs[1]  # 人体概率
            if face_prob > face_threshold or body_prob > hunman_threshold:
                return '人脸' if face_prob > body_prob else '人体'
            return '普通物体'

        def get_feature_class(probs):
            no_feature_prob = probs[0]  # 无特征概率
            ambiguous_prob = probs[1]  # 有歧义概率
            if no_feature_prob > class_threshold or ambiguous_prob > class_threshold:
                return '无特征' if no_feature_prob > ambiguous_prob else '有歧义'
            return '特征明显'

        def get_material_class(probs):
            reflective_prob = probs[0]  # 反光概率
            transparent_prob = probs[2]  # 透明概率
            if reflective_prob > reflect_threshold or transparent_prob > class_threshold:
                return '反光' if reflective_prob > transparent_prob else '透明'
            return '漫反射'

        def get_marker_class(probs):
            has_marker_prob = probs[1]  # 有标记点概率
            return '有标记点' if has_marker_prob > hunman_threshold else '无标记点'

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

    # # 直接输出每个类别中概率最高的结果
    #     """处理单张图片"""
    #     # 读取图片
    #     original_image = Image.open(input_path).convert('RGB')
    #
    #     # 预处理图片
    #     image = self.transform(original_image).unsqueeze(0).to(self.device)
    #
    #     # 进行预测
    #     with torch.no_grad():
    #         outputs = self.model(image)
    #
    #     # 处理输出
    #     outputs = outputs[0].cpu().numpy()
    #
    #     # 定义各个类别的标签
    #     object_classes = ['人脸', '人体', '普通物体']
    #     feature_classes = ['无特征', '有歧义', '特征明显']
    #     material_classes = ['反光', '漫反射', '透明']
    #     marker_classes = ['无标记点', '有标记点']
    #
    #     # 获取每个类别中概率最高的结果
    #     object_idx = outputs[0:3].argmax()
    #     feature_idx = outputs[3:6].argmax()
    #     material_idx = outputs[6:9].argmax()
    #     color_idx = outputs[9:13].argmax()
    #     marker_idx = outputs[13:15].argmax()
    #
    #     results = {
    #         '物品': object_classes[object_idx],
    #         '特征': feature_classes[feature_idx],
    #         '材质': material_classes[material_idx],
    #         '颜色': self.color_classes[color_idx],
    #         '标记': marker_classes[marker_idx]
    #     }
    #
    #     confidences = {
    #         '物品': float(outputs[0:3][object_idx]),
    #         '特征': float(outputs[3:6][feature_idx]),
    #         '材质': float(outputs[6:9][material_idx]),
    #         '颜色': float(outputs[9:13][color_idx]),
    #         '标记': float(outputs[13:15][marker_idx])
    #     }
    #
    #     # 在图片上绘制结果
    #     self.draw_results(original_image, results, confidences)
    #
    #     # 保存结果图片
    #     original_image.save(output_path)
    #
    #     # 返回包含置信度的结果
    #     return {
    #         'predictions': results,
    #         'confidences': confidences
    #     }

    def draw_results(self, image, results, confidences):
        """在图片上绘制结果"""
        draw = ImageDraw.Draw(image)

        # 绘制半透明背景
        bg_height = 200
        overlay = Image.new('RGBA', (400, bg_height), (255, 255, 255, 180))
        image.paste(overlay, (0, 0), overlay)

        # 在左上角绘制结果
        y_position = 10
        for key, value in results.items():
            confidence = confidences[key]
            text = f"{key}: {value} ({confidence:.2f})"
            draw.text((10, y_position), text,
                      fill=(255, 0, 0), font=self.font)
            y_position += 35


def main():
    # 设置路径
    model_path = 'checkpoints/model_resnet152_224x224_20241231.pt'  # 替换为你的模型路径
    # input_folder = 'data/objectMaterial(182)/train/images'  # 替换为输入图片文件夹路径
    input_folder = 'D:/work/yolov5/data/06 - 1231测试集'  # 替换为输入图片文件夹路径
    output_folder = 'runs/detect/multiLabelDetect'  # 替换为输出结果文件夹路径

    # 初始化检测器
    detector = MaterialDetector(model_path)

    # 处理文件夹
    results = detector.detect_folder(input_folder, output_folder)


if __name__ == '__main__':
    main()