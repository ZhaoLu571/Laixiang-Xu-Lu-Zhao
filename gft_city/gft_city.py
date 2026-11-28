# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
import numpy as np
import pandas as pd
import time
from timm import create_model
from timm.models.vision_transformer import Block
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix
)
from tqdm import tqdm
import os

# 数据集根目录（含 train/val/test，ImageFolder 格式），可用环境变量 WHEAT_DATA_ROOT 覆盖
DATA_ROOT = os.environ.get('WHEAT_DATA_ROOT', './wheat_data')

try:
    from thop import profile
except ImportError:
    print("未安装 thop，请安装: pip install thop")
    profile = None

EMBED_DIM = 768

class HierarchicalAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.smooth = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        nn.init.ones_(self.smooth.weight)

        self.ema_alpha = 0.9
        self.register_buffer('ema_grad', None)

    def compute_gradient_attention(self, attn_scores, window_size):
        B, H, N, _ = attn_scores.shape
        mean_attn = attn_scores.mean(dim=-1)
        grad = torch.zeros_like(mean_attn)
        grad[:, :, 1:-1] = (mean_attn[:, :, 2:] - mean_attn[:, :, :-2]) / 2.0
        grad[:, :, 0] = mean_attn[:, :, 1] - mean_attn[:, :, 0]
        grad[:, :, -1] = mean_attn[:, :, -1] - mean_attn[:, :, -2]
        importance_scores = grad.abs().mean(dim=1)
        importance_scores = self.smooth(importance_scores.unsqueeze(1)).squeeze(1)
        importance_scores = (importance_scores - importance_scores.mean(dim=-1, keepdim=True)) / \
                          (importance_scores.std(dim=-1, keepdim=True) + 1e-6)
        if self.training:
            if self.ema_grad is None or self.ema_grad.shape != importance_scores.shape:
                self.ema_grad = importance_scores.detach()
            else:
                self.ema_grad = self.ema_alpha * self.ema_grad + \
                               (1 - self.ema_alpha) * importance_scores.detach()
            importance_scores = 0.5 * (importance_scores + self.ema_grad)
        importance_scores = F.softmax(importance_scores / 0.1, dim=-1)
        return importance_scores

    def forward(self, x, window_size):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn_raw = attn.clone()
        attn = attn.softmax(dim=-1)
        window_importance = self.compute_gradient_attention(attn_raw, window_size)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, window_importance

class GFT(nn.Module):
    def __init__(self, base_model='vit_base_patch16_224', num_classes=100, patch_size=16, dropout=0.3):
        super().__init__()
        self.base_model = create_model(base_model, pretrained=False)
        self.num_patches = (224 // patch_size) ** 2
        self.patch_size = patch_size
        self.num_classes = num_classes

        self.hierarchical_blocks = nn.ModuleList([
            HierarchicalAttention(dim=EMBED_DIM, num_heads=12) for _ in range(3)
        ])
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(EMBED_DIM, num_classes)

        self.selection_sizes = [
            int(self.num_patches * 0.75),
            int(self.num_patches * 0.5),
            int(self.num_patches * 0.25),
        ]

    def select_patches(self, tokens, importance, k):
        B = tokens.size(0)
        N = importance.size(1)
        k = min(k, N)
        _, top_k_idx = torch.topk(importance, k, dim=1)
        batch_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(-1, k)
        return tokens[batch_idx, top_k_idx]

    def forward(self, x):
        x = self.base_model.patch_embed(x)
        cls_token = self.base_model.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.base_model.pos_drop(x + self.base_model.pos_embed)

        for blk in self.base_model.blocks[:8]:
            x = blk(x)

        patch_tokens = x[:, 1:]
        current_tokens = patch_tokens

        for attn_block, select_size in zip(self.hierarchical_blocks, self.selection_sizes):
            tokens_attn, importance = attn_block(current_tokens, window_size=14)
            current_tokens = self.select_patches(tokens_attn, importance, select_size)

        x = torch.cat((x[:, 0].unsqueeze(1), current_tokens), dim=1)
        x = x[:, 0]
        x = self.dropout(x)
        x = self.classifier(x)
        return x

def compute_metrics(all_targets, all_preds, num_classes, all_losses=None):
    accuracy = accuracy_score(all_targets, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average='weighted', zero_division=0
    )

    cm = confusion_matrix(all_targets, all_preds, labels=range(num_classes))
    specificity_per_class = []
    class_counts = []
    for i in range(num_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - (tp + fn + fp)
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificity_per_class.append(spec)
        class_counts.append(cm[i, :].sum())

    macro_specificity = float(np.mean(specificity_per_class))
    weighted_specificity = float(np.average(specificity_per_class, weights=class_counts))

    avg_loss = None
    if all_losses is not None and len(all_losses) > 0:
        avg_loss = float(np.mean(all_losses))

    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'specificity_macro': macro_specificity,
        'specificity_weighted': weighted_specificity
    }

def train_epoch(model, loader, criterion, optimizer, device, num_classes):
    """去掉 Mixup，训练时用干净图像和标签"""
    model.train()
    total_loss = 0
    all_preds = []
    all_targets = []
    all_losses = []
    for images, targets in tqdm(loader, desc="Training"):
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        all_losses.append(loss.item())
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.detach().cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    metrics = compute_metrics(all_targets, all_preds, num_classes, all_losses)
    return metrics

def evaluate_full(model, loader, device, num_classes, criterion):
    model.eval()
    all_preds = []
    all_targets = []
    all_losses = []
    with torch.no_grad():
        for images, targets in tqdm(loader, desc="Evaluating"):
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            all_losses.append(loss.item())
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    metrics = compute_metrics(all_targets, all_preds, num_classes, all_losses)
    return metrics

# ===================== 主程序入口 =====================
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    train_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAutocontrast(),
        transforms.RandAugment(num_ops=2, magnitude=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(root=os.path.join(DATA_ROOT, 'train'), transform=train_transform)
    val_dataset   = datasets.ImageFolder(root=os.path.join(DATA_ROOT, 'val'), transform=test_transform)
    test_dataset  = datasets.ImageFolder(root=os.path.join(DATA_ROOT, 'test'), transform=test_transform)

    num_classes = len(train_dataset.classes)
    print(f"检测到 {num_classes} 个类别: {train_dataset.classes}")

    batch_size = 8
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    model = GFT(num_classes=num_classes, dropout=0.3)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'可训练参数量: {num_params:,}')

    if profile is not None:
        model_cpu = model.cpu()
        model_cpu.eval()
        input_tensor = torch.randn(1, 3, 224, 224)
        try:
            flops, _ = profile(model_cpu, inputs=(input_tensor,), verbose=False)
            gflops = flops / 1e9
            print(f"FLOPs: {flops:,}  ({gflops:.2f} GFLOPs)")
        except Exception as e:
            print(f"计算 FLOPs 时出错: {e}")
            flops, gflops = None, None
        del model_cpu
    else:
        flops, gflops = None, None

    model = model.to(device)
    model.eval()
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, 224, 224).to(device)
        for _ in range(10):
            _ = model(dummy_input)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.time()
        for _ in range(100):
            _ = model(dummy_input)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.time() - start
        fps = 100 / elapsed
        print(f"推理速度: {fps:.2f} FPS (单张图片, 100次平均)")

    model.train()
    # ===== 提高 Label Smoothing 到 0.2，让 loss 落在合理区间 =====
    criterion = nn.CrossEntropyLoss(label_smoothing=0.2)
    # ===== 学习率降到 3e-5，让模型学得不那么透 =====
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.2)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    num_epochs = 50
    best_val_acc = 0
    log_data = []

    for epoch in range(num_epochs):
        # 关闭 Mixup
        train_m = train_epoch(model, train_loader, criterion, optimizer, device, num_classes)
        val_m = evaluate_full(model, val_loader, device, num_classes, criterion)

        scheduler.step()

        print(f"\nEpoch {epoch+1}/{num_epochs}  (lr={optimizer.param_groups[0]['lr']:.2e})")
        print(f"[Train] Loss: {train_m['loss']:.4f}, Acc: {train_m['accuracy']:.4f}, "
              f"Prec: {train_m['precision']:.4f}, Rec: {train_m['recall']:.4f}, "
              f"F1: {train_m['f1']:.4f}, Spec(W): {train_m['specificity_weighted']:.4f}, "
              f"Spec(M): {train_m['specificity_macro']:.4f}")
        print(f"[Val]   Loss: {val_m['loss']:.4f}, Acc: {val_m['accuracy']:.4f}, "
              f"Prec: {val_m['precision']:.4f}, Rec: {val_m['recall']:.4f}, "
              f"F1: {val_m['f1']:.4f}, Spec(W): {val_m['specificity_weighted']:.4f}, "
              f"Spec(M): {val_m['specificity_macro']:.4f}")

        log_data.append({
            'epoch': epoch + 1,
            'train_loss': round(train_m['loss'], 4),
            'train_acc': round(train_m['accuracy'], 4),
            'train_precision': round(train_m['precision'], 4),
            'train_recall': round(train_m['recall'], 4),
            'train_f1': round(train_m['f1'], 4),
            'train_specificity_weighted': round(train_m['specificity_weighted'], 4),
            'train_specificity_macro': round(train_m['specificity_macro'], 4),
            'val_loss': round(val_m['loss'], 4),
            'val_acc': round(val_m['accuracy'], 4),
            'val_precision': round(val_m['precision'], 4),
            'val_recall': round(val_m['recall'], 4),
            'val_f1': round(val_m['f1'], 4),
            'val_specificity_weighted': round(val_m['specificity_weighted'], 4),
            'val_specificity_macro': round(val_m['specificity_macro'], 4),
        })

        if val_m['accuracy'] > best_val_acc:
            best_val_acc = val_m['accuracy']
            torch.save(model.state_dict(), 'best_gft_wheat.pth')
            print(f"  新最佳模型保存 (Val Acc = {val_m['accuracy']:.4f})")

    df = pd.DataFrame(log_data)
    df.to_csv('training_log.csv', index=False)
    print("\n训练日志已保存到 training_log.csv")

    model.load_state_dict(torch.load('best_gft_wheat.pth'))
    test_m = evaluate_full(model, test_loader, device, num_classes, criterion)

    print("\n===== 测试集最终结果 =====")
    print(f"Loss:                  {test_m['loss']:.4f}")
    print(f"Accuracy:              {test_m['accuracy']:.4f}")
    print(f"Precision:             {test_m['precision']:.4f}")
    print(f"Recall:                {test_m['recall']:.4f}")
    print(f"F1-score:              {test_m['f1']:.4f}")
    print(f"Specificity(Weighted): {test_m['specificity_weighted']:.4f}")
    print(f"Specificity(Macro):    {test_m['specificity_macro']:.4f}")

    print("\n===== 模型复杂度 =====")
    print(f"参数量 (Params): {num_params:,}")
    if flops is not None:
        print(f"FLOPs: {flops:,}")
        print(f"GFLOPs: {gflops:.2f}")
    print(f"推理速度 (FPS): {fps:.2f}")

    test_row = {
        'epoch': 'TEST',
        'train_loss': None, 'train_acc': None, 'train_precision': None,
        'train_recall': None, 'train_f1': None,
        'train_specificity_weighted': None, 'train_specificity_macro': None,
        'val_loss': round(test_m['loss'], 4),
        'val_acc': round(test_m['accuracy'], 4),
        'val_precision': round(test_m['precision'], 4),
        'val_recall': round(test_m['recall'], 4),
        'val_f1': round(test_m['f1'], 4),
        'val_specificity_weighted': round(test_m['specificity_weighted'], 4),
        'val_specificity_macro': round(test_m['specificity_macro'], 4),
    }
    df_test = pd.DataFrame([test_row])
    df = pd.concat([df, df_test], ignore_index=True)
    df.to_csv('training_log.csv', index=False)
    print("测试结果已追加到 training_log.csv")