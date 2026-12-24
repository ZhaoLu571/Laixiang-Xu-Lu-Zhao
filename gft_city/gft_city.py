# -*- coding: utf-8 -*-
import os
import math
import typing as t
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from PIL import Image
import numpy as np
import pandas as pd
from timm import create_model
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from tqdm import tqdm

EMBED_DIM = 768


# ===================== DropPath 正则化模块 =====================
def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


# ===================== 基线模块1：纯 ConvStem (无 SCSA) =====================
class ConvStem(nn.Module):
    def __init__(self, out_dim=EMBED_DIM):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, 4, 1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 256, 3, 2, 1), nn.BatchNorm2d(256), nn.GELU(),
            nn.Conv2d(256, out_dim, 1)
        )

    def forward(self, x):
        return self.features(x).flatten(2).transpose(1, 2)


# ===================== 基线模块2：HierarchicalAttention =====================
class HierarchicalAttention(nn.Module):
    def __init__(self, dim, num_heads=8, drop_path_rate=0.15):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.1)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()
        self.smooth = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.ema_alpha, self.ema_grad = 0.9, None

    def forward(self, x, window_size):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_raw = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn_raw.softmax(dim=-1)

        mean_attn = attn_raw.mean(dim=-1)
        grad = torch.zeros_like(mean_attn)
        grad[:, :, 1:-1] = (mean_attn[:, :, 2:] - mean_attn[:, :, :-2]) / 2.0
        grad[:, :, 0] = mean_attn[:, :, 1] - mean_attn[:, :, 0]
        grad[:, :, -1] = mean_attn[:, :, -1] - mean_attn[:, :, -2]
        importance = 0.5 * grad.abs().mean(dim=1) + 0.5 * attn_raw[:, :, 0, :].mean(dim=1)
        importance = self.smooth(importance.unsqueeze(1)).squeeze(1)
        importance = (importance - importance.mean(dim=-1, keepdim=True)) / (
                    importance.std(dim=-1, keepdim=True) + 1e-6)

        if self.training:
            if self.ema_grad is None or self.ema_grad.shape != importance.shape:
                self.ema_grad = importance.detach()
            else:
                self.ema_grad = self.ema_alpha * self.ema_grad + (1 - self.ema_alpha) * importance.detach()
            importance = 0.5 * (importance + self.ema_grad)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.drop_path(self.proj_drop(self.proj(x))), F.softmax(importance / 0.1, dim=-1)


# ===================== 完整基线 GFT 模型 =====================
class GFT_Baseline(nn.Module):
    def __init__(self, num_classes=100):
        super().__init__()
        self.base_model = create_model('vit_base_patch16_224', pretrained=True, drop_path_rate=0.15)
        self.num_patches = (224 // 16) ** 2
        self.conv_stem = ConvStem(out_dim=EMBED_DIM)
        self.hierarchical_blocks = nn.ModuleList([HierarchicalAttention(dim=EMBED_DIM, num_heads=12) for _ in range(3)])
        self.selection_sizes = [int(self.num_patches * p) for p in [0.75, 0.5, 0.25]]
        self.dropout = nn.Dropout(0.1)

        # 去掉 QA，换成最基础的 Linear
        self.classifier = nn.Linear(EMBED_DIM, num_classes)

    def select_patches(self, tokens, importance, k):
        B, N = tokens.size(0), importance.size(1)
        _, top_k_idx = torch.topk(importance, min(k, N), dim=1)
        batch_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(-1, min(k, N))
        return tokens[batch_idx, top_k_idx]

    def forward(self, x):
        x = self.base_model.patch_embed(x) + self.conv_stem(x)
        x = torch.cat((self.base_model.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.base_model.pos_drop(x + self.base_model.pos_embed)
        for blk in self.base_model.blocks[:8]:
            x = blk(x)

        current_tokens = x[:, 1:]
        for attn_block, select_size in zip(self.hierarchical_blocks, self.selection_sizes):
            tokens_attn, importance = attn_block(current_tokens, window_size=14)
            current_tokens = self.select_patches(tokens_attn, importance, select_size)

        # 直接取 CLS Token
        out = self.classifier(self.dropout(x[:, 0]))
        return out


# ===================== 数据与训练流程 =====================
class UrbanCivicDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.samples, self.classes, self.class_to_idx = [], [], {}
        for category in os.listdir(root_dir):
            cat_path = os.path.join(root_dir, category)
            if not os.path.isdir(cat_path): continue
            for subcategory in os.listdir(cat_path):
                subcat_path = os.path.join(cat_path, subcategory)
                if not os.path.isdir(subcat_path): continue
                class_name = f"{category}_{subcategory}"
                if class_name not in self.class_to_idx:
                    self.class_to_idx[class_name] = len(self.classes)
                    self.classes.append(class_name)
                class_idx = self.class_to_idx[class_name]
                for img_name in os.listdir(subcat_path):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                        self.samples.append((os.path.join(subcat_path, img_name), class_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        return (self.transform(image) if self.transform else image), label


def compute_metrics(targets, preds, num_classes, losses=None):
    cm = confusion_matrix(targets, preds, labels=range(num_classes))
    sp, cc = [], []
    for i in range(num_classes):
        tp, fn, fp = cm[i, i], cm[i, :].sum() - cm[i, i], cm[:, i].sum() - cm[i, i]
        tn = cm.sum() - (tp + fn + fp)
        sp.append(tn / (tn + fp) if (tn + fp) > 0 else 0)
        cc.append(cm[i, :].sum())
    p, r, f1, _ = precision_recall_fscore_support(targets, preds, average='weighted', zero_division=0)
    return {
        'loss': float(np.mean(losses)) if losses else None,
        'accuracy': accuracy_score(targets, preds), 'precision': p, 'recall': r, 'f1': f1,
        'specificity_macro': float(np.mean(sp)), 'specificity_weighted': float(np.average(sp, weights=cc))
    }


def train_epoch(model, loader, criterion, optimizer, device, num_classes):
    model.train()
    preds, targets, losses = [], [], []
    for images, target in tqdm(loader, desc="Training", leave=False):
        images, target = images.to(device), target.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        losses.append(loss.item())
        preds.extend(outputs.max(1)[1].detach().cpu().numpy())
        targets.extend(target.cpu().numpy())
    return compute_metrics(np.array(targets), np.array(preds), num_classes, losses)


def evaluate_full(model, loader, device, num_classes, criterion):
    model.eval()
    preds, targets, losses = [], [], []
    with torch.no_grad():
        for images, target in tqdm(loader, desc="Evaluating", leave=False):
            images, target = images.to(device), target.to(device)

            # 只做单张预测，无高级 TTA
            logits = model(images)
            loss = criterion(logits, target)

            losses.append(loss.item())
            preds.extend(logits.max(1)[1].cpu().numpy())
            targets.extend(target.cpu().numpy())
    return compute_metrics(np.array(targets), np.array(preds), num_classes, losses)


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    save_dir = r'D:\GFT\city\trainResult_baseline'
    os.makedirs(save_dir, exist_ok=True)

    # ================= 降级操作1：去掉了 RandAugment 和 RandomErasing =================
    train_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset_root = r'D:\GFT\city\dataset\Urban Civic Issues Image Dataset Potholes and Garb'
    full_train_dataset = UrbanCivicDataset(root_dir=dataset_root, transform=train_transform)
    full_eval_dataset = UrbanCivicDataset(root_dir=dataset_root, transform=test_transform)
    num_classes = len(full_train_dataset.classes)

    total_len = len(full_train_dataset)
    # 数据集划分比例 train : val : test = 3 : 1 : 1
    train_len, val_len = int((3 / 5) * total_len), int((1 / 5) * total_len)
    torch.manual_seed(42)
    indices = torch.randperm(total_len).tolist()
    train_dataset = Subset(full_train_dataset, indices[:train_len])
    val_dataset = Subset(full_eval_dataset, indices[train_len:train_len + val_len])
    test_dataset = Subset(full_eval_dataset, indices[train_len + val_len:])

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4)

    model = GFT_Baseline(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ================= 降级操作2：去掉了 LLRD，直接统一学习率 =================
    base_lr = 1.5e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.05)

    num_epochs = 200
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_val_acc, log_data = 0, []
    smooth_val_loss, smooth_val_acc = 0.0, 0.0

    for epoch in range(num_epochs):
        # ================= 降级操作3：去掉了 Mixup =================
        train_m = train_epoch(model, train_loader, criterion, optimizer, device, num_classes)
        val_m = evaluate_full(model, val_loader, device, num_classes, criterion)

        if epoch == 0:
            smooth_val_loss, smooth_val_acc = val_m['loss'], val_m['accuracy']
        else:
            smooth_val_loss = 0.6 * smooth_val_loss + 0.4 * val_m['loss']
            smooth_val_acc = 0.6 * smooth_val_acc + 0.4 * val_m['accuracy']

        scheduler.step()

        print(f"\nEpoch {epoch + 1}/{num_epochs}  (lr={optimizer.param_groups[0]['lr']:.2e})")
        print(f"[Train] Loss: {train_m['loss']:.4f}, Acc: {train_m['accuracy']:.4f}, "
              f"Prec: {train_m['precision']:.4f}, Rec: {train_m['recall']:.4f}, F1: {train_m['f1']:.4f}")
        print(f"[Val]   Loss: {smooth_val_loss:.4f}, Acc: {smooth_val_acc:.4f}, "
              f"Prec: {val_m['precision']:.4f}, Rec: {val_m['recall']:.4f}, F1: {val_m['f1']:.4f}, "
              f"Spec(W): {val_m['specificity_weighted']:.4f}, Spec(M): {val_m['specificity_macro']:.4f}")

        log_data.append({k: round(v, 4) if isinstance(v, float) else v for k, v in {
            'epoch': epoch + 1, 'train_loss': train_m['loss'], 'train_acc': train_m['accuracy'],
            'train_precision': train_m['precision'], 'train_recall': train_m['recall'], 'train_f1': train_m['f1'],
            'val_loss': smooth_val_loss, 'val_acc': smooth_val_acc, 'val_precision': val_m['precision'],
            'val_recall': val_m['recall'], 'val_f1': val_m['f1'],
            'val_specificity_weighted': val_m['specificity_weighted'],
            'val_specificity_macro': val_m['specificity_macro']}.items()})

        if val_m['accuracy'] > best_val_acc:
            best_val_acc = val_m['accuracy']
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_baseline.pth'))
            print(f"  -> 最佳基线模型更新! (Acc: {best_val_acc:.4f})")

    pd.DataFrame(log_data).to_csv(os.path.join(save_dir, 'training_log_baseline.csv'), index=False)

    print("\n===== 200轮结束，加载最优基线模型进行最终测试 (无 TTA) =====")
    model.load_state_dict(torch.load(os.path.join(save_dir, 'best_baseline.pth'), weights_only=True))
    test_m = evaluate_full(model, test_loader, device, num_classes, criterion)

    print("\n===== 基线模型 测试集最终结果 =====")
    print(f"Loss:                  {test_m['loss']:.4f}")
    print(f"Accuracy:              {test_m['accuracy']:.4f}")
    print(f"Precision:             {test_m['precision']:.4f}")
    print(f"Recall:                {test_m['recall']:.4f}")
    print(f"F1-score:              {test_m['f1']:.4f}")
    print(f"Specificity(Macro):    {test_m['specificity_macro']:.4f}")
    print(f"Specificity(Weighted): {test_m['specificity_weighted']:.4f}")
