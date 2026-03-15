#!/usr/bin/env python

import torch
import torch.nn as nn
import time
import argparse
import numpy as np
import cv2
from pathlib import Path
from ultralytics import YOLO

# ==================== 注册自定义模块（必须与训练时一致）====================
class FinalUltimateWConv(nn.Module):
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


def register_custom_modules():
    """注册自定义模块到全局命名空间"""
    import __main__
    __main__.FinalUltimateWConv = FinalUltimateWConv
    __main__.FinalUltimateCRA = FinalUltimateCRA

    import ultralytics.nn.tasks as tasks_module
    tasks_module.FinalUltimateWConv = FinalUltimateWConv
    tasks_module.FinalUltimateCRA = FinalUltimateCRA


# ==================== 计算 FLOPs 辅助函数 ====================
def get_model_flops(model, imgsz=640):
    """尝试使用 ptflops 计算 FLOPs，若未安装则返回估算值"""
    try:
        from ptflops import get_model_complexity_info
        input_res = (3, imgsz, imgsz)
        macs, params = get_model_complexity_info(
            model.model, input_res, as_strings=True, print_per_layer_stat=False
        )
        # macs 是乘加操作次数，通常 FLOPs = 2 * MACs
        # 这里直接返回 macs 字符串（已包含单位）
        return macs
    except ImportError:
        # 估算值：基于参数量估算
        params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
        # YOLOv12n 原始 FLOPs 约 6.5 G，这里按参数量比例估算
        flops_est = params_m * 3.0  # 粗略估算
        return f"{flops_est:.1f} G (estimated)"


def main():
    # 设置默认路径（您提供的具体路径）
    default_image_path = r"D:\yolo\yolov12\yolov12-main\our_fall_detection\images\test\basketball146.jpg"
    default_model_path = r"D:\yolo\yolov12\yolov12-main\yolov12n\yolov12n_WConv_CRA\train\weights\best.pt"

    parser = argparse.ArgumentParser(description="YOLOv12n + WConv + CRA 预测")
    parser.add_argument("--image_path", type=str, default=default_image_path,
                        help=f"待预测的图像路径 (默认: {default_image_path})")
    parser.add_argument("--model_path", type=str, default=default_model_path,
                        help=f"模型权重路径 (默认: {default_model_path})")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸")
    parser.add_argument("--device", type=str, default="cuda:0", help="推理设备")
    parser.add_argument("--warmup", type=int, default=10, help="预热次数")
    parser.add_argument("--num_runs", type=int, default=50, help="测速重复次数")
    args = parser.parse_args()

    # 注册模块
    register_custom_modules()

    # 检查设备
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 加载模型
    print("加载模型中...")
    model = YOLO(args.model_path)
    print("模型加载成功！")

    # 1. 输出参数量
    params = sum(p.numel() for p in model.model.parameters())
    print(f"\n📊 PERFORMANCE METRICS RESULTS:")
    print(f"• Parameters: {params/1e6:.2f} M")

    # 2. 输出 FLOPs
    flops = get_model_flops(model, args.imgsz)
    print(f"• FLOPs: {flops}")

    # 3. 测速
    print("测速中...")
    # 读取图像
    img = cv2.imread(args.image_path)
    if img is None:
        print(f"❌ 无法读取图像: {args.image_path}")
        return
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 转为 RGB

    # 预热
    for _ in range(args.warmup):
        _ = model.predict(img_rgb, imgsz=args.imgsz, verbose=False)

    # 正式测速
    start = time.time()
    for _ in range(args.num_runs):
        _ = model.predict(img_rgb, imgsz=args.imgsz, verbose=False)
    end = time.time()
    avg_time = (end - start) / args.num_runs * 1000  # 毫秒
    print(f"• Inference Speed: {avg_time:.2f} ms per image (batch=1, {device})")

    # 4. 单次预测并输出结果
    results = model.predict(img_rgb, imgsz=args.imgsz, conf=0.25, verbose=False)[0]
    if results.boxes is not None and len(results.boxes) > 0:
        # 取置信度最高的检测
        boxes = results.boxes
        conf, cls = boxes.conf.max(dim=0)
        class_name = model.names[int(cls)]
        print(f"\n🎯 PREDICTION RESULT:")
        print(f"Most likely class: {class_name}")
        print(f"Probability: {conf:.3f}")
    else:
        print("\n⚠️ 未检测到目标")


if __name__ == "__main__":
    main()