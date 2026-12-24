# -*- coding: utf-8 -*-
import os
import math
import typing as t
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode, RandomErasing
from PIL import Image
import numpy as np
import pandas as pd
from timm import create_model
from timm.data import Mixup, auto_augment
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


# ===================== 内联 SCSA 模块 =====================
class SCSA(nn.Module):
    def __init__(self, dim: int, head_num: int, window_size: int = 7,
                 group_kernel_sizes: t.List[int] = [3, 5, 7, 9], qkv_bias: bool = False,
                 down_sample_mode: str = 'avg_pool', attn_drop_ratio: float = 0., gate_layer: str = 'sigmoid'):
        super().__init__()
        self.dim = dim
        self.head_num = head_num
        self.head_dim = dim // head_num
        self.scaler = self.head_dim ** -0.5
        self.window_size = window_size
        assert self.dim % 4 == 0
        self.group_chans = group_chans = self.dim // 4
        self.local_dwc = nn.Conv1d(group_chans, group_chans, kernel_size=group_kernel_sizes[0],
                                   padding=group_kernel_sizes[0] // 2, groups=group_chans)
        self.global_dwc_s = nn.Conv1d(group_chans, group_chans, kernel_size=group_kernel_sizes[1],
                                      padding=group_kernel_sizes[1] // 2, groups=group_chans)
        self.global_dwc_m = nn.Conv1d(group_chans, group_chans, kernel_size=group_kernel_sizes[2],
                                      padding=group_kernel_sizes[2] // 2, groups=group_chans)
        self.global_dwc_l = nn.Conv1d(group_chans, group_chans, kernel_size=group_kernel_sizes[3],
                                      padding=group_kernel_sizes[3] // 2, groups=group_chans)
        self.sa_gate = nn.Sigmoid() if gate_layer == 'sigmoid' else nn.Softmax(dim=2)
        self.norm_h = nn.GroupNorm(4, dim)
        self.norm_w = nn.GroupNorm(4, dim)
        self.conv_d = nn.Identity()
        self.norm = nn.GroupNorm(1, dim)
        self.q = nn.Conv2d(dim, dim, 1, bias=qkv_bias, groups=dim)
        self.k = nn.Conv2d(dim, dim, 1, bias=qkv_bias, groups=dim)
        self.v = nn.Conv2d(dim, dim, 1, bias=qkv_bias, groups=dim)
        self.attn_drop = nn.Dropout(attn_drop_ratio)
        self.ca_gate = nn.Sigmoid() if gate_layer == 'sigmoid' else nn.Softmax(dim=1)

        if window_size == -1:
            self.down_func = nn.AdaptiveAvgPool2d((1, 1))
        elif down_sample_mode == 'avg_pool':
            self.down_func = nn.AvgPool2d(kernel_size=(window_size, window_size), stride=window_size)
        elif down_sample_mode == 'max_pool':
            self.down_func = nn.MaxPool2d(kernel_size=(window_size, window_size), stride=window_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h_in, w_in = x.size()
        x_h = x.mean(dim=3)
        l_x_h, g_x_h_s, g_x_h_m, g_x_h_l = torch.split(x_h, self.group_chans, dim=1)
        x_w = x.mean(dim=2)
        l_x_w, g_x_w_s, g_x_w_m, g_x_w_l = torch.split(x_w, self.group_chans, dim=1)

        x_h_attn = self.sa_gate(self.norm_h(torch.cat(
            (self.local_dwc(l_x_h), self.global_dwc_s(g_x_h_s), self.global_dwc_m(g_x_h_m), self.global_dwc_l(g_x_h_l)),
            dim=1))).view(b, c, h_in, 1)
        x_w_attn = self.sa_gate(self.norm_w(torch.cat(
            (self.local_dwc(l_x_w), self.global_dwc_s(g_x_w_s), self.global_dwc_m(g_x_w_m), self.global_dwc_l(g_x_w_l)),
            dim=1))).view(b, c, 1, w_in)
        x = x * x_h_attn * x_w_attn

        y = self.conv_d(self.down_func(x))
        _, _, h_, w_ = y.size()
        y = self.norm(y)
        q = self.q(y).reshape(b, self.head_num, self.head_dim, h_ * w_)
        k = self.k(y).reshape(b, self.head_num, self.head_dim, h_ * w_)
        v = self.v(y).reshape(b, self.head_num, self.head_dim, h_ * w_)

        attn = (q @ k.transpose(-2, -1)) * self.scaler
        attn = self.attn_drop(attn.softmax(dim=-1)) @ v
        attn = attn.reshape(b, c, h_, w_).mean((2, 3), keepdim=True)
        return self.ca_gate(attn) * x


# ===================== 内联 QueryHead 模块 =====================
class DecoderLayer(nn.Module):
    def __init__(self, dim=384, num_heads=6, mlp_ratio=4., dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout)
        self.gate_proj = nn.Linear(dim, dim)
        self.sigmoid = nn.Sigmoid()
        self.multi_attn = nn.MultiheadAttention(dim, num_heads, dropout)
        self.linear1 = nn.Linear(dim, int(mlp_ratio * dim))
        self.linear2 = nn.Linear(int(mlp_ratio * dim), dim)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.dropout1, self.dropout2, self.dropout3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)
        self.drop_path = DropPath(dropout) if dropout > 0. else nn.Identity()
        self.activation = nn.GELU()

    def forward(self, x):
        tgt, memory, query_pos = x['tgt'], x['x'], x['query_pos']
        attn_out, _ = self.self_attn(query_pos, query_pos, value=tgt)
        gate = self.sigmoid(self.gate_proj(attn_out))
        tgt = self.norm1(tgt + self.drop_path(self.dropout1(attn_out * (1 + gate))))

        tgt2 = self.multi_attn(query=tgt, key=memory, value=memory)[0]
        tgt = self.norm2(tgt + self.drop_path(self.dropout2(tgt2)))
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = self.norm3(tgt + self.drop_path(tgt2))
        return {'tgt': tgt, 'x': memory, 'query_pos': query_pos}


class QueryHead(nn.Module):
    def __init__(self, num_classes=100, num_queries=5, embed_dim=768, dec_layers=1, num_heads=12):
        super().__init__()
        self.num_queries = num_queries
        self.query_embed = nn.Embedding(num_queries, embed_dim)
        self.tgt_proj = nn.Linear(embed_dim, embed_dim)
        self.decoder_blocks = nn.Sequential(
            *[DecoderLayer(dim=embed_dim, num_heads=num_heads, dropout=0.1) for _ in range(dec_layers)])
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        bs, N, c = x.shape
        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1).to(x.device)
        tgt = self.tgt_proj(x[:, 0, :]).unsqueeze(0).repeat(self.num_queries, 1, 1)
        x_out = self.decoder_blocks({"tgt": tgt, 'x': x.permute(1, 0, 2), "query_pos": query_embed})
        return self.head(x_out['tgt'].permute(1, 0, 2)).mean(dim=1)


# ===================== ConvStem & HierarchicalAttention =====================
class ConvStem(nn.Module):
    def __init__(self, out_dim=EMBED_DIM):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, 4, 1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 256, 3, 2, 1), nn.BatchNorm2d(256), nn.GELU(),
            nn.Conv2d(256, out_dim, 1)
        )
        self.scsa = SCSA(dim=out_dim, head_num=8, window_size=7)

    def forward(self, x):
        return self.scsa(self.features(x)).flatten(2).transpose(1, 2)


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


# ===================== 完整 GFT 模型 =====================
class GFT(nn.Module):
    def __init__(self, num_classes=100, use_qa=True):
        super().__init__()
        self.base_model = create_model('vit_base_patch16_224', pretrained=True, drop_path_rate=0.15)
        self.num_patches = (224 // 16) ** 2
        self.conv_stem = ConvStem(out_dim=EMBED_DIM)
        self.hierarchical_blocks = nn.ModuleList([HierarchicalAttention(dim=EMBED_DIM, num_heads=12) for _ in range(3)])
        self.selection_sizes = [int(self.num_patches * p) for p in [0.75, 0.5, 0.25]]
        self.dropout = nn.Dropout(0.1)
        self.use_qa = use_qa
        if use_qa:
            self.qa_head = QueryHead(num_classes=num_classes, num_queries=5, embed_dim=EMBED_DIM, dec_layers=1)
        else:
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

        if self.use_qa:
            out = self.qa_head(self.dropout(torch.cat((x[:, 0].unsqueeze(1), current_tokens), dim=1)))
        else:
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


def train_epoch(model, loader, criterion, optimizer, device, num_classes, mixup_fn):
    model.train()
    preds, targets, losses = [], [], []
    for images, target in tqdm(loader, desc="Training", leave=False):
        images, target = images.to(device), target.to(device)
        if mixup_fn:
            images, target = mixup_fn(images, target)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        losses.append(loss.item())
        preds.extend(outputs.max(1)[1].detach().cpu().numpy())
        targets.extend(target.argmax(dim=1).cpu().numpy() if mixup_fn else target.cpu().numpy())
    return compute_metrics(np.array(targets), np.array(preds), num_classes, losses)


def evaluate_full(model, loader, device, num_classes, criterion, is_advanced_tta=False):
    model.eval()
    preds, targets, losses = [], [], []
    with torch.no_grad():
        for images, target in tqdm(loader, desc="Evaluating" + (" Advanced-TTA" if is_advanced_tta else ""),
                                   leave=False):
            images, target = images.to(device), target.to(device)

            logits_1 = model(images)
            loss = criterion(logits_1, target)

            if is_advanced_tta:
                logits_2 = model(torch.flip(images, dims=[3]))
                img_scale = F.interpolate(images, size=(240, 240), mode='bicubic', align_corners=False)
                img_crop = img_scale[:, :, 8:232, 8:232]
                logits_3 = model(img_crop)
                logits_4 = model(torch.flip(img_crop, dims=[3]))

                probs = (F.softmax(logits_1, dim=1) + F.softmax(logits_2, dim=1) +
                         F.softmax(logits_3, dim=1) + F.softmax(logits_4, dim=1)) / 4.0
            else:
                probs = F.softmax(logits_1, dim=1)

            losses.append(loss.item())
            preds.extend(probs.max(1)[1].cpu().numpy())
            targets.extend(target.cpu().numpy())
    return compute_metrics(np.array(targets), np.array(preds), num_classes, losses)


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    save_dir = r'D:\GFT\city\trainResult'
    os.makedirs(save_dir, exist_ok=True)

    print("正在初始化强数据增强 (第一阶段)...")
    train_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        auto_augment.rand_augment_transform(config_str='rand-m9-mstd0.5-inc1', hparams={}),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        RandomErasing(p=0.25)
    ])
    # 弱数据增强 (第二阶段微调用)
    ft_transform = transforms.Compose([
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
    ft_train_dataset = UrbanCivicDataset(root_dir=dataset_root, transform=ft_transform)  # 微调专用

    num_classes = len(full_train_dataset.classes)
    total_len = len(full_train_dataset)
    # 数据集划分比例 train : val : test = 3 : 1 : 1
    train_len, val_len = int((3 / 5) * total_len), int((1 / 5) * total_len)
    torch.manual_seed(42)
    indices = torch.randperm(total_len).tolist()

    train_dataset = Subset(full_train_dataset, indices[:train_len])
    ft_subset = Subset(ft_train_dataset, indices[:train_len])
    val_dataset = Subset(full_eval_dataset, indices[train_len:train_len + val_len])
    test_dataset = Subset(full_eval_dataset, indices[train_len + val_len:])

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4, drop_last=True)
    ft_loader = DataLoader(ft_subset, batch_size=8, shuffle=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4)

    model = GFT(num_classes=num_classes, use_qa=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    base_lr = 3e-5
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if
                    'base_model.blocks.0' in n or 'base_model.blocks.1' in n or 'base_model.blocks.2' in n or 'base_model.blocks.3' in n],
         'lr': base_lr * 0.1},
        {'params': [p for n, p in model.named_parameters() if
                    'base_model.blocks.4' in n or 'base_model.blocks.5' in n or 'base_model.blocks.6' in n or 'base_model.blocks.7' in n],
         'lr': base_lr * 0.5},
        {'params': [p for n, p in model.named_parameters() if 'base_model.blocks' not in n], 'lr': base_lr}
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, weight_decay=0.05)

    num_epochs = 200
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    mixup_fn = Mixup(mixup_alpha=0.2, cutmix_alpha=0.2, prob=0.2, switch_prob=0.5, mode='batch', label_smoothing=0.1,
                     num_classes=num_classes)

    best_val_acc, log_data = 0, []
    smooth_val_loss, smooth_val_acc = 0.0, 0.0

    for epoch in range(num_epochs):
        # ================= 核心改动：第 160 轮开启两阶段微调 =================
        if epoch == 160:
            print("\n" + "=" * 50)
            print(">>> 进入第二阶段：关闭 Mixup，使用轻度数据增强进行微调 <<<")
            print("=" * 50 + "\n")
            mixup_fn = None
            train_loader = ft_loader  # 切换为干净数据
        # =====================================================================

        train_m = train_epoch(model, train_loader, criterion, optimizer, device, num_classes, mixup_fn)
        val_m = evaluate_full(model, val_loader, device, num_classes, criterion)

        if epoch == 0:
            smooth_val_loss, smooth_val_acc = val_m['loss'], val_m['accuracy']
        else:
            smooth_val_loss = 0.6 * smooth_val_loss + 0.4 * val_m['loss']
            smooth_val_acc = 0.6 * smooth_val_acc + 0.4 * val_m['accuracy']

        scheduler.step()

        print(f"\nEpoch {epoch + 1}/{num_epochs}  (lr={optimizer.param_groups[-1]['lr']:.2e})")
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
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_gft_city_scsa_qa.pth'))
            print(f"  -> 最佳模型更新! (Acc: {best_val_acc:.4f})")

    pd.DataFrame(log_data).to_csv(os.path.join(save_dir, 'training_log_scsa_qa.csv'), index=False)

    print("\n===== 200轮结束，加载最优模型进行最终测试 (开启 4视角 进阶 TTA) =====")
    model.load_state_dict(torch.load(os.path.join(save_dir, 'best_gft_city_scsa_qa.pth'), weights_only=True))
    test_m = evaluate_full(model, test_loader, device, num_classes, criterion, is_advanced_tta=True)

    print("\n===== 最终双模块模型 测试集结果 =====")
    print(f"Loss:                  {test_m['loss']:.4f}")
    print(f"Accuracy:              {test_m['accuracy']:.4f}")
    print(f"Precision:             {test_m['precision']:.4f}")
    print(f"Recall:                {test_m['recall']:.4f}")
    print(f"F1-score:              {test_m['f1']:.4f}")
    print(f"Specificity(Macro):    {test_m['specificity_macro']:.4f}")
    print(f"Specificity(Weighted): {test_m['specificity_weighted']:.4f}")
