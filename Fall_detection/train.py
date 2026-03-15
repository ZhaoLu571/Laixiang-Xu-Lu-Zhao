#!/usr/bin/env python

import torch
import torch.nn as nn
import os
import sys
import json
import pandas as pd
from ultralytics import YOLO
import shutil
from pathlib import Path


# ==================== 定义WConv和CRA模块 ====================
class FinalUltimateWConv(nn.Module):
    """最终版本的UltimateWConv模块"""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True, d=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False, dilation=d)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act else nn.Identity()
        self._final_module = True
        self._module_type = "FinalUltimateWConv"

        self.in_channels = c1
        self.out_channels = c2
        self.kernel_size = (k, k) if isinstance(k, int) else k
        self.stride = (s, s) if isinstance(s, int) else s
        self.padding = (p, p) if isinstance(p, int) else p
        self.groups = g
        self.dilation = (d, d) if isinstance(d, int) else d
        self.weight = self.conv.weight

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class FinalUltimateCRA(nn.Module):
    """最终版本的UltimateCRA模块"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channels = channels
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        reduced_channels = max(channels // reduction, 1)

        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        self.gamma = nn.Parameter(torch.zeros(1))
        self._final_module = True
        self._module_type = "FinalUltimateCRA"

        self.in_channels = channels
        self.out_channels = channels
        self.kernel_size = (1, 1)
        self.stride = (1, 1)
        self.padding = (0, 0)
        self.groups = 1
        self.dilation = (1, 1)

    def forward(self, x):
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        channel_att = self.sigmoid(avg_out + max_out)
        return x + self.gamma * x * channel_att


# ==================== 注册模块到全局命名空间 ====================
def register_custom_modules():
    """注册自定义模块到全局命名空间"""
    print("🔧 注册自定义模块...")
    import __main__
    __main__.FinalUltimateWConv = FinalUltimateWConv
    __main__.FinalUltimateCRA = FinalUltimateCRA

    import ultralytics.nn.tasks as tasks_module
    tasks_module.FinalUltimateWConv = FinalUltimateWConv
    tasks_module.FinalUltimateCRA = FinalUltimateCRA
    print("✅ 自定义模块已全局注册")


# ==================== 修改模型以集成WConv和CRA ====================
def modify_model_with_wconv_cra(model):
    """在模型中加入WConv和CRA模块"""
    print("\n🔄 在模型中集成WConv和CRA模块...")
    detection_model = model.model
    modified_layers = 0

    def replace_layers(module, name_prefix=""):
        nonlocal modified_layers
        for name, child in list(module.named_children()):
            full_name = f"{name_prefix}.{name}" if name_prefix else name

            if isinstance(child, nn.Conv2d) and child.kernel_size[0] == child.kernel_size[1]:
                # 获取Conv参数
                in_channels = child.in_channels
                out_channels = child.out_channels
                kernel_size = child.kernel_size[0]
                stride = child.stride[0] if isinstance(child.stride, tuple) else child.stride
                padding = child.padding[0] if isinstance(child.padding, tuple) else child.padding
                groups = child.groups
                dilation = child.dilation[0] if isinstance(child.dilation, tuple) else child.dilation

                # 创建WConv
                new_layer = FinalUltimateWConv(
                    c1=in_channels,
                    c2=out_channels,
                    k=kernel_size,
                    s=stride,
                    p=padding,
                    g=groups,
                    act=True,
                    d=dilation
                )
                # 复制权重
                new_layer.conv.weight.data = child.weight.data.clone()
                if hasattr(child, 'bias') and child.bias is not None:
                    new_layer.conv.bias = nn.Parameter(child.bias.data.clone())

                setattr(module, name, new_layer)
                modified_layers += 1

                # 在特定位置后添加CRA
                if "cv2" in full_name or "conv2" in full_name:
                    cra_layer = FinalUltimateCRA(channels=out_channels)

                    class SequentialWithAttrs(nn.Sequential):
                        def __init__(self, *args):
                            super().__init__(*args)
                            if len(args) > 0:
                                first = args[0]
                                self.in_channels = getattr(first, 'in_channels', None)
                                self.out_channels = getattr(first, 'out_channels', None)
                                self.kernel_size = getattr(first, 'kernel_size', None)
                                self.stride = getattr(first, 'stride', None)
                                self.padding = getattr(first, 'padding', None)
                                self.groups = getattr(first, 'groups', None)
                                self.dilation = getattr(first, 'dilation', None)

                    seq = SequentialWithAttrs(new_layer, cra_layer)
                    setattr(module, name, seq)
                    modified_layers += 1
            else:
                replace_layers(child, full_name)

    replace_layers(detection_model)
    print(f"✅ 共修改了 {modified_layers} 个层")
    return model


# ==================== 检查自定义模块是否集成成功 ====================
def check_custom_modules_in_model(model):
    """检查模型中是否集成了自定义模块"""
    wconv_count = 0
    cra_count = 0
    for name, module in model.model.named_modules():
        if hasattr(module, '_final_module'):
            mtype = getattr(module, '_module_type', 'Unknown')
            if mtype == "FinalUltimateWConv":
                wconv_count += 1
            elif mtype == "FinalUltimateCRA":
                cra_count += 1
    print(f"\n📊 自定义模块统计:")
    print(f"  FinalUltimateWConv 数量: {wconv_count}")
    print(f"  FinalUltimateCRA 数量: {cra_count}")
    return wconv_count > 0


# ==================== 主函数 ====================
def main():
    print("=" * 80)
    print("🎯 YOLOv12n + WConv + CRA 模型训练脚本")
    print("📦 基础模型: yolov12n.pt")
    print("➕ 添加模块: WConv + CRA")
    print("⚙️  学习率: 0.001 | 优化器: SGD | 等效Batch Size: 32 (实际16 + 梯度累积)")
    print("📂 数据集: fall_detection (1: fall, 0: standing)")
    print("🕒 训练轮次: 200 (不早停)")
    print("💾 结果保存: D:/yolo/yolov12/yolov12-main/yolov12n/yolov12n_WConv_CRA")
    print("📊 包含 standing, fall, all 详细性能数据")
    print("=" * 80)

    # 注册自定义模块
    register_custom_modules()

    # GPU检查
    if torch.cuda.is_available():
        device = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"🎮 GPU可用: {device}")
        print(f"🎮 GPU内存: {gpu_memory:.1f} GB")
        torch.cuda.empty_cache()
        print("🧹 已清理GPU缓存")
    else:
        print("⚠️  GPU不可用，将使用CPU训练")

    # 1. 加载基础模型
    print("\n📦 加载基础YOLOv12n模型...")
    model_path = "D:/yolo/yolov12/yolov12-main/yolov12n.pt"
    if not os.path.exists(model_path):
        print(f"❌ 基础模型不存在: {model_path}")
        sys.exit(1)
    try:
        model = YOLO(model_path)
        print(f"✅ 成功加载基础模型: {model_path}")
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        sys.exit(1)

    # 2. 检查数据集路径（新数据集）
    print("\n🔍 检查数据集路径...")
    base_path = "D:/yolo/yolov12/yolov12-main/our_fall_detection"
    data_dirs = {
        "训练集图像": f"{base_path}/images/train",
        "训练集标签": f"{base_path}/labels/train",
        "验证集图像": f"{base_path}/images/val",
        "验证集标签": f"{base_path}/labels/val",
        "测试集图像": f"{base_path}/images/test",
        "测试集标签": f"{base_path}/labels/test",
    }
    all_paths_exist = True
    for name, path in data_dirs.items():
        if os.path.exists(path):
            if "图像" in name:
                files = [f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                print(f"✅ {name}: {len(files)} 张图像")
            elif "标签" in name:
                files = [f for f in os.listdir(path) if f.lower().endswith('.txt')]
                print(f"✅ {name}: {len(files)} 个标签文件")
        else:
            print(f"❌ {name}路径不存在: {path}")
            all_paths_exist = False
    if not all_paths_exist:
        print("❌ 数据集路径不完整，训练中止")
        sys.exit(1)

    # 3. 创建数据集配置文件（注意类别顺序：1: fall, 0: standing）
    print("\n📝 创建数据集配置文件...")
    yaml_content = f"""# 跌倒检测数据集配置
path: {base_path}
train: images/train
val: images/val
test: images/test

nc: 2
names:
  1: fall
  0: standing
"""
    yaml_name = "fall_detection.yaml"
    try:
        with open(yaml_name, 'w', encoding='utf-8') as f:
            f.write(yaml_content)
        print(f"✅ 已创建数据集配置文件: {yaml_name}")
    except Exception as e:
        print(f"❌ 创建配置文件失败: {e}")
        sys.exit(1)

    # 4. 修改模型，添加WConv和CRA模块
    model = modify_model_with_wconv_cra(model)

    # 5. 检查自定义模块是否集成成功
    if not check_custom_modules_in_model(model):
        print("❌ 自定义模块集成失败，训练中止")
        sys.exit(1)

    # 6. 更新模型类别数（从80类改为2类，顺序与数据集一致）
    print("\n🔄 更新模型类别数量: 80 -> 2")
    try:
        model.model.nc = 2
        if hasattr(model.model, 'names'):
            model.model.names = {1: 'fall', 0: 'standing'}
        print(f"✅ 模型已更新:")
        print(f"  类别数: {model.model.nc}")
        print(f"  类别名称: {model.model.names}")
    except Exception as e:
        print(f"⚠️  更新模型类别数失败: {e}")

    # 7. 训练配置（针对SGD、学习率0.001、等效batch size 32进行优化）
    print("\n⚙️  配置训练参数（基于SGD优化器、学习率0.001、等效batch size 32优化）...")
    save_dir = "D:/yolo/yolov12/yolov12-main/yolov12n/yolov12n_WConv_CRA"
    os.makedirs(save_dir, exist_ok=True)

    # 实际batch size设为16，nbs=32使得自动梯度累积等效batch=32
    # 这样在8GB GPU上较为安全
    actual_batch = 16
    nominal_batch = 32  # 名义batch size，用于梯度累积

    train_args = {
        'data': yaml_name,
        'epochs': 200,
        'imgsz': 640,
        'batch': actual_batch,
        'nbs': nominal_batch,            # 名义batch size，自动累积到该值
        'workers': 4,
        'device': '0' if torch.cuda.is_available() else 'cpu',
        'project': save_dir,
        'name': 'train',
        'exist_ok': True,
        'patience': 200,                  # 不早停
        'save': True,
        'save_period': 25,
        'pretrained': False,
        'optimizer': 'SGD',                # 用户指定
        'lr0': 0.001,                      # 用户指定
        'lrf': 0.0001,                     # 最终学习率（余弦退火到0.0001）
        'cos_lr': True,                    # 余弦退火
        'momentum': 0.937,                  # SGD最佳动量
        'weight_decay': 0.0005,             # SGD最佳权重衰减
        'warmup_epochs': 20,                # 保持20轮warmup（适应数据集）
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 7.5,                         # 历史最佳损失权重
        'cls': 0.5,
        'dfl': 1.5,
        'close_mosaic': 15,
        'resume': False,
        'amp': True,                         # 混合精度
        'augment': True,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'val': True,
        'plots': True,
        'save_json': True,
        'iou': 0.65,
        'seed': 42,
        'deterministic': True,
        'single_cls': False,
        'rect': False,
    }

    print("📋 训练参数概览:")
    print(f"  - 实际Batch Size: {actual_batch} (通过nbs={nominal_batch}梯度累积等效{nominal_batch})")
    print(f"  - 优化器: SGD")
    print(f"  - 初始学习率: 0.001")
    print(f"  - 动量: 0.937")
    print(f"  - 权重衰减: 0.0005")
    print(f"  - 损失权重: box=7.5, cls=0.5, dfl=1.5")
    print(f"  - 训练轮次: 200 (不早停)")
    print(f"  - 保存目录: {save_dir}")

    # 8. 开始训练
    print("\n⏳ 开始训练...")
    try:
        results = model.train(**train_args)
        print("\n✅ 200轮训练完成!")

        # 9. 详细验证最佳模型
        print("\n🔍 详细验证最佳模型性能...")
        best_model_path = os.path.join(save_dir, 'train', 'weights', 'best.pt')
        if os.path.exists(best_model_path):
            print(f"📥 加载最佳模型: {best_model_path}")
            best_model = YOLO(best_model_path)

            # 创建验证结果目录
            results_dir = os.path.join(save_dir, 'val_results')
            os.makedirs(results_dir, exist_ok=True)

            metrics = best_model.val(
                data=yaml_name,
                iou=0.65,
                conf=0.001,
                plots=True,
                save_json=True,
                save_dir=results_dir
            )

            # 打印总体性能
            print(f"\n🎯 最佳模型总体性能:")
            print(f"  mAP50: {metrics.box.map50:.4f}")
            print(f"  mAP50-95: {metrics.box.map:.4f}")
            print(f"  精确率: {metrics.box.p:.4f}")
            print(f"  召回率: {metrics.box.r:.4f}")

            # 收集每个类别的性能
            class_perf = {}
            if hasattr(metrics.box, 'ap_class_index'):
                for i, class_idx in enumerate(metrics.box.ap_class_index):
                    class_name = best_model.names.get(class_idx, f'class_{class_idx}')
                    ap50 = metrics.box.ap50[i] if i < len(metrics.box.ap50) else 0.0
                    ap = metrics.box.ap[i] if i < len(metrics.box.ap) else 0.0
                    class_perf[class_name] = {'ap50': float(ap50), 'ap50_95': float(ap)}
                    print(f"\n  {class_name} (class {class_idx}):")
                    print(f"    AP50: {ap50:.4f}")
                    print(f"    AP50-95: {ap:.4f}")

            # 保存详细性能指标
            perf_metrics = {
                'model': 'yolov12n_WConv_CRA',
                'overall': {
                    'mAP50': float(metrics.box.map50),
                    'mAP50_95': float(metrics.box.map),
                    'precision': float(metrics.box.p),
                    'recall': float(metrics.box.r),
                },
                'per_class': class_perf,
                'config': {
                    'epochs': 200,
                    'batch_size': actual_batch,
                    'nominal_batch': nominal_batch,
                    'optimizer': 'SGD',
                    'lr0': 0.001,
                    'momentum': 0.937,
                    'weight_decay': 0.0005,
                    'box_loss': 7.5,
                    'cls_loss': 0.5,
                    'dfl_loss': 1.5,
                    'early_stopping': False,
                    'custom_modules': ['WConv', 'CRA']
                }
            }
            metrics_file = os.path.join(save_dir, 'detailed_performance_metrics.json')
            with open(metrics_file, 'w', encoding='utf-8') as f:
                json.dump(perf_metrics, f, indent=2, ensure_ascii=False)
            print(f"\n💾 详细性能指标已保存到: {metrics_file}")

            # 复制最佳模型
            final_model_path = os.path.join(save_dir, 'yolov12n_WConv_CRA_best.pt')
            shutil.copy2(best_model_path, final_model_path)
            print(f"💾 最佳模型已复制到: {final_model_path}")
        else:
            print("⚠️  未找到最佳模型文件")
            last_model_path = os.path.join(save_dir, 'train', 'weights', 'last.pt')
            if os.path.exists(last_model_path):
                print("📥 加载最后保存的模型进行验证")
                last_model = YOLO(last_model_path)
                metrics = last_model.val(data=yaml_name, iou=0.65, conf=0.001, plots=True)
                print(f"最终模型 mAP50-95: {metrics.box.map:.4f}")

    except Exception as e:
        print(f"\n❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()

    # 10. 分析训练结果CSV
    print("\n📊 分析训练过程结果...")
    try:
        results_csv = os.path.join(save_dir, 'train', 'results.csv')
        if os.path.exists(results_csv):
            df = pd.read_csv(results_csv)
            print(f"\n📈 训练结果统计 (共{len(df)}轮):")
            best_map50 = df['metrics/mAP50(B)'].max() if 'metrics/mAP50(B)' in df.columns else None
            best_map50_95 = df['metrics/mAP50-95(B)'].max() if 'metrics/mAP50-95(B)' in df.columns else None
            if best_map50:
                epoch_map50 = df['metrics/mAP50(B)'].idxmax() + 1
                print(f"  最佳mAP50: {best_map50:.4f} (epoch {epoch_map50})")
            if best_map50_95:
                epoch_map50_95 = df['metrics/mAP50-95(B)'].idxmax() + 1
                print(f"  最佳mAP50-95: {best_map50_95:.4f} (epoch {epoch_map50_95})")

            # 损失统计
            if 'train/cls_loss' in df.columns:
                cls_loss = df['train/cls_loss'].iloc[-1]
                print(f"  最终cls_loss: {cls_loss:.4f}")
            if 'train/box_loss' in df.columns:
                box_loss = df['train/box_loss'].iloc[-1]
                print(f"  最终box_loss: {box_loss:.4f}")
        else:
            print("⚠️  未找到results.csv文件")
    except Exception as e:
        print(f"⚠️  分析失败: {e}")

    # 11. 测试推理示例
    print("\n🧪 测试推理示例...")
    test_model = YOLO(final_model_path) if os.path.exists(final_model_path) else best_model
    test_images_dir = f"{base_path}/test/images"
    if os.path.exists(test_images_dir):
        test_images = [os.path.join(test_images_dir, f) for f in os.listdir(test_images_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))][:3]
        test_out_dir = os.path.join(save_dir, 'test_results')
        os.makedirs(test_out_dir, exist_ok=True)
        for i, img in enumerate(test_images):
            print(f"\n📸 测试图片 {i+1}: {os.path.basename(img)}")
            results = test_model.predict(
                source=img,
                conf=0.25,
                iou=0.45,
                imgsz=640,
                save=True,
                project=test_out_dir,
                name=f'test_{i+1}',
                exist_ok=True,
                save_txt=True,
                save_conf=True,
                verbose=False
            )
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                print(f"✅ 检测到 {len(boxes)} 个目标")
                class_counts = {}
                for box in boxes:
                    cls_id = int(box.cls.item())
                    class_name = test_model.names.get(cls_id, f'class_{cls_id}')
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                for name, cnt in class_counts.items():
                    print(f"  {name}: {cnt}")
            else:
                print("⚠️  未检测到目标")
    else:
        print("⚠️  测试集目录不存在")

    print("\n" + "=" * 80)
    print("🎉 训练完成！所有结果已保存。")
    print("=" * 80)


if __name__ == "__main__":
    main()