#!/usr/bin/env python

import os
import sys
import torch
from ultralytics import YOLO
import json
import pandas as pd


def main():
    print("=" * 80)
    print("🎯 YOLOv12n基础模型训练脚本")
    print("📦 使用原始yolov12n.pt模型，不添加任何自定义模块")
    print("⚙️  训练200轮，不早停")
    print("💾 结果保存在: D:/yolo/yolov12/yolov12-main/yolov12n/classic")
    print("=" * 80)
    
    # 检查GPU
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
    
    # 2. 检查数据集路径
    print("\n🔍 检查数据集路径...")
    base_path = "D:/yolo/yolov12/yolov12-main/fall_detection/our_fall_detection"
    
    # 检查路径是否存在
    paths = {
        "训练集图像": f"{base_path}/images/train",
        "验证集图像": f"{base_path}/images/val",
        "训练集标签": f"{base_path}/labels/train",
        "验证集标签": f"{base_path}/labels/val"
    }
    
    all_paths_exist = True
    for name, path in paths.items():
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
    
    # 3. 创建数据集配置文件
    print("\n📝 创建数据集配置文件...")
    yaml_content = f"""# 跌倒检测数据集配置 (两个类别)
path: {base_path}
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: standing
  1: fall
"""
    
    yaml_name = "fall_detection_own.yaml"
    try:
        with open(yaml_name, 'w', encoding='utf-8') as f:
            f.write(yaml_content)
        print(f"✅ 已创建数据集配置文件: {yaml_name}")
    except Exception as e:
        print(f"❌ 创建配置文件失败: {e}")
        sys.exit(1)
    
    # 4. 更新模型类别数（从原始80类改为2类）
    print("\n🔄 更新模型类别数量: 80 -> 2")
    try:
        model.model.nc = 2
        if hasattr(model.model, 'names'):
            model.model.names = {0: 'standing', 1: 'fall'}
        print(f"✅ 模型已更新:")
        print(f"  类别数: {model.model.nc}")
        print(f"  类别名称: {model.model.names}")
    except Exception as e:
        print(f"⚠️  更新模型类别数失败: {e}")
    
    # 5. 训练配置
    print("\n⚙️  配置训练参数...")
    
    # 确保保存目录存在
    save_dir = "D:/yolo/yolov12/yolov12-main/yolov12n/classic"
    os.makedirs(save_dir, exist_ok=True)
    
    train_args = {
        'data': yaml_name,
        'epochs': 200,  # 固定200轮
        'imgsz': 640,
        'batch': 16,  # 默认batch size
        'workers': 4,
        'device': '0' if torch.cuda.is_available() else 'cpu',
        'project': save_dir,
        'name': 'train',
        'exist_ok': True,
        'patience': 200,  # 设置为200，等于总epoch数，不早停
        'save': True,
        'save_period': 50,  # 每50轮保存一次
        'pretrained': True,
        'optimizer': 'SGD',  # YOLO默认优化器
        'lr0': 0.01,  # 初始学习率
        'lrf': 0.01,  # 最终学习率与初始相同，不衰减
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3.0,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        'close_mosaic': 10,
        'resume': False,
        'amp': True,  # 自动混合精度
        'fraction': 1.0,  # 使用全部数据
        'profile': False,
        'freeze': None,  # 不冻结层
        'multi_scale': False,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'val': True,
        'plots': True,
        'save_json': False,
        'save_hybrid': False,
        'conf': None,
        'iou': 0.7,
        'max_det': 300,
        'half': False,
        'dnn': False,
        'plots': True,
        'source': None,
        'vid_stride': 1,
        'stream_buffer': False,
        'visualize': False,
        'augment': True,
        'agnostic_nms': False,
        'classes': None,
        'retina_masks': False,
        'embed': None,
        'show': False,
        'save_frames': False,
        'save_txt': False,
        'save_conf': False,
        'save_crop': False,
        'show_labels': True,
        'show_conf': True,
        'show_boxes': True,
        'line_width': None,
        'format': 'torchscript',
        'keras': False,
        'optimize': False,
        'int8': False,
        'dynamic': False,
        'simplify': True,
        'opset': None,
        'workspace': 4,
        'nms': False,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'bgr': 0.0,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
        'copy_paste_mode': 'flip',
        'auto_augment': 'randaugment',
        'erasing': 0.4,
        'crop_fraction': 1.0,
        'cfg': None,
        'tracker': 'botsort.yaml',
        'seed': 0,
        'deterministic': True,
        'single_cls': False,
        'rect': False,
        'cos_lr': False,  # 不使用余弦退火
        'label_smoothing': 0.0,
        'nbs': 64,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
    }
    
    print("📋 训练参数配置:")
    print(f"  - 训练轮次: {train_args['epochs']}")
    print(f"  - Batch Size: {train_args['batch']}")
    print(f"  - 图像尺寸: {train_args['imgsz']}")
    print(f"  - 优化器: {train_args['optimizer']}")
    print(f"  - 学习率: {train_args['lr0']}")
    print(f"  - 早停耐心值: {train_args['patience']} (不早停)")
    print(f"  - 保存目录: {save_dir}")
    
    # 6. 开始训练
    print("\n⏳ 开始训练...")
    try:
        results = model.train(**train_args)
        print("\n✅ 200轮训练完成!")
        
        # 7. 验证最佳模型
        print("\n🔍 验证最佳模型性能...")
        
        # 查找最佳模型路径
        best_model_path = os.path.join(save_dir, 'train', 'weights', 'best.pt')
        if os.path.exists(best_model_path):
            print(f"📥 加载最佳模型: {best_model_path}")
            best_model = YOLO(best_model_path)
            
            # 验证性能
            metrics = best_model.val(
                data=yaml_name,
                iou=0.7,
                conf=0.001,
                plots=True
            )
            
            print(f"\n🎯 最佳模型性能指标:")
            print(f"  mAP50: {metrics.box.map50:.4f}")
            print(f"  mAP50-95: {metrics.box.map:.4f}")
            print(f"  精确率: {metrics.box.p:.4f}")
            print(f"  召回率: {metrics.box.r:.4f}")
            
            # 保存性能指标
            performance_metrics = {
                'mAP50': float(metrics.box.map50),
                'mAP50_95': float(metrics.box.map),
                'precision': float(metrics.box.p),
                'recall': float(metrics.box.r),
                'training_config': {
                    'model': 'yolov12n',
                    'epochs': 200,
                    'batch_size': train_args['batch'],
                    'optimizer': train_args['optimizer'],
                    'lr0': train_args['lr0'],
                    'early_stopping': False
                }
            }
            
            metrics_file = os.path.join(save_dir, 'performance_metrics.json')
            with open(metrics_file, 'w') as f:
                json.dump(performance_metrics, f, indent=2)
            print(f"\n💾 性能指标已保存到: {metrics_file}")
            
            # 复制最佳模型到根目录
            import shutil
            final_model_path = os.path.join(save_dir, 'yolov12n_best.pt')
            shutil.copy2(best_model_path, final_model_path)
            print(f"💾 最佳模型已复制到: {final_model_path}")
            
        else:
            print("⚠️  未找到最佳模型文件")
            
            # 尝试加载最后一个模型
            last_model_path = os.path.join(save_dir, 'train', 'weights', 'last.pt')
            if os.path.exists(last_model_path):
                print(f"📥 加载最后保存的模型: {last_model_path}")
                last_model = YOLO(last_model_path)
                
                metrics = last_model.val(
                    data=yaml_name,
                    iou=0.7,
                    conf=0.001,
                    plots=True
                )
                
                print(f"\n🎯 最终模型性能指标:")
                print(f"  mAP50: {metrics.box.map50:.4f}")
                print(f"  mAP50-95: {metrics.box.map:.4f}")
                
    except Exception as e:
        print(f"\n❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 8. 分析训练结果
    print("\n📊 分析训练结果...")
    try:
        results_file = os.path.join(save_dir, 'train', 'results.csv')
        if os.path.exists(results_file):
            df = pd.read_csv(results_file)
            
            print(f"\n📈 训练结果统计:")
            print(f"  总epoch数: {len(df)}")
            
            # 提取最佳指标
            best_metrics = {}
            for col in df.columns:
                if 'metrics/mAP50(B)' in col:
                    best_mAP50 = df[col].max()
                    best_epoch_mAP50 = df[col].idxmax() + 1
                    best_metrics['mAP50'] = best_mAP50
                    best_metrics['epoch_mAP50'] = best_epoch_mAP50
                elif 'metrics/mAP50-95(B)' in col:
                    best_mAP50_95 = df[col].max()
                    best_epoch_mAP50_95 = df[col].idxmax() + 1
                    best_metrics['mAP50-95'] = best_mAP50_95
                    best_metrics['epoch_mAP50-95'] = best_epoch_mAP50_95
            
            print(f"  最佳mAP50: {best_metrics.get('mAP50', 0):.4f} (epoch {best_metrics.get('epoch_mAP50', 0)})")
            print(f"  最佳mAP50-95: {best_metrics.get('mAP50-95', 0):.4f} (epoch {best_metrics.get('epoch_mAP50-95', 0)})")
            
            # 检查是否达到84%目标
            mAP50_95 = best_metrics.get('mAP50-95', 0)
            if mAP50_95 >= 0.84:
                print(f"\n🎉🎉🎉 达到目标！最佳mAP50-95 = {mAP50_95:.4f} (>=84%)")
            else:
                print(f"\n📊 当前最佳mAP50-95: {mAP50_95:.4f}")
                print(f"  距离84%目标还有: {(0.84 - mAP50_95)*100:.2f}%")
        
        # 查找是否有其他结果文件
        else:
            print("⚠️  未找到results.csv文件")
            
    except Exception as e:
        print(f"⚠️  分析训练结果失败: {e}")
    
    # 9. 测试推理
    print("\n🧪 测试模型推理...")
    try:
        # 尝试加载最佳模型进行测试
        test_model_path = best_model_path if os.path.exists(best_model_path) else last_model_path
        
        if os.path.exists(test_model_path):
            test_model = YOLO(test_model_path)
            
            # 使用测试集图片
            test_images_path = f"{base_path}/images/test"
            if os.path.exists(test_images_path):
                test_images = []
                for file in os.listdir(test_images_path):
                    if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        test_images.append(f"{test_images_path}/{file}")
                
                # 测试前2张图片
                for img_path in test_images[:2]:
                    if os.path.exists(img_path):
                        print(f"\n📸 测试图片: {os.path.basename(img_path)}")
                        results = test_model.predict(
                            source=img_path,
                            conf=0.25,
                            iou=0.45,
                            imgsz=640,
                            save=True,
                            project=os.path.join(save_dir, 'test'),
                            exist_ok=True,
                            verbose=False
                        )
                        
                        if results and len(results) > 0:
                            result = results[0]
                            if hasattr(result, 'boxes') and result.boxes is not None:
                                print(f"✅ 检测到 {len(result.boxes)} 个目标")
            else:
                print("⚠️  测试集路径不存在")
        else:
            print("⚠️  没有可用的模型进行测试")
            
    except Exception as e:
        print(f"⚠️  测试推理失败: {e}")
    
    print("\n" + "=" * 80)
    print("🎉 YOLOv12n基础模型训练完成!")
    print(f"📁 训练结果保存在: {save_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()