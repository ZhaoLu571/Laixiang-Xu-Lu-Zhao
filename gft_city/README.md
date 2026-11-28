# GFT-SCSA-QA: 小麦病害细粒度分类

基于 GFT（Gradient Focal Transformer）的小麦叶部病害图像分类，在 ViT-B/16 主干上引入 **SCSA** 空间-通道协同注意力与 **QA** 查询注意力分类头，并提供逐模块消融脚本。

**测试集结果（5 类，1452 张）：Acc 99.52% · Precision 99.53% · Recall 99.52% · F1 99.52%**

## 1. 任务与数据集

5 类小麦叶部状态，ImageFolder 目录格式：

| 类别 | Blight | Healthy | Leaf rust | Powdery mildew | Septoria |
|---|---|---|---|---|---|
| 说明 | 叶枯病 | 健康 | 叶锈病 | 白粉病 | 壳针孢叶斑病 |

| 划分 | train | val | test | 合计 |
|---|---|---|---|---|
| 图像数 | 4341 | 1446 | 1452 | 7239 |

数据集未随仓库分发。按下列结构放到 `./wheat_data`（或用环境变量 `WHEAT_DATA_ROOT` 指定其他路径）：

```
wheat_data/
├── train/<类别名>/*.jpg
├── val/<类别名>/*.jpg
└── test/<类别名>/*.jpg
```

类别数与类别名由 `ImageFolder` 自动读取，新增类别无需改代码。

## 2. 方法

- **Backbone**：`vit_base_patch16_224`（timm，`pretrained=False`，从零训练），输入 224×224
- **GFT 主干**：取前 8 层 Transformer 的 patch token，经 3 级分层注意力做渐进式 patch 选择（保留 75% → 50% → 25%），只对判别性区域做细粒度建模
- **SCSA**（Spatial and Channel Synergistic Attention，含 SMSA + PCSA）：在 patch token 还原的特征图上做空间-通道协同增强，提升病斑这类局部弱特征的响应；来源 Si et al., *Neurocomputing* 634 (2025) 129866
- **QA**（Query Attention Head，含 QDCA）：用可学习 query 对筛选后的 token 做交叉注意力聚合，替代线性分类头；来源 Jiang et al., *Neurocomputing* 703 (2026) 134731

四个脚本对应 2×2 消融配置，模型结构只由 `use_scsa` / `use_qa` 两个开关控制：

| 脚本 | SCSA | QA | 权重 / 日志输出 |
|---|---|---|---|
| `gft_wheat.py` | ✗ | ✗ | `best_gft_wheat.pth` / `training_log.csv` |
| `gft_wheat_QA.py` | ✗ | ✓ | `best_gft_wheat_qa.pth` / `training_log_qa.csv` |
| `gft_wheat_SCSA.py` | ✓ | ✗ | `best_gft_wheat_scsa.pth` / `training_log_scsa.csv` |
| `gft_wheat_SCSA_QA.py` | ✓ | ✓ | `best_gft_wheat_scsa_qa.pth` / `training_log_scsa_qa.csv` |

## 3. 环境安装

```bash
conda create -n gft-wheat python=3.11 -y
conda activate gft-wheat

# PyTorch 按本机 CUDA 版本选择，示例为 CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## 4. 训练与评估

脚本为单文件自包含，训练结束后自动在测试集上评估，并打印参数量、FLOPs 与推理 FPS。

```bash
# 主模型（SCSA + QA），约 50 epoch
python gft_wheat_SCSA_QA.py

# 消融实验
python gft_wheat.py            # 基线 GFT
python gft_wheat_QA.py         # 仅 QA
python gft_wheat_SCSA.py       # 仅 SCSA
```

数据不在默认位置时：

```bash
set WHEAT_DATA_ROOT=D:\wheat_data    # Windows
export WHEAT_DATA_ROOT=/data/wheat_data   # Linux/macOS
```

训练配置（`gft_wheat_SCSA_QA.py`）：AdamW，lr 3e-5，weight decay 0.1，StepLR（step 15，γ 0.5），50 epoch，batch 8，label smoothing 0.1；数据增强为 RandomHorizontalFlip + RandomAutocontrast + RandAugment(2, 15) + Mixup。

## 5. 实验结果

主模型（SCSA + QA）测试集指标，来自 `training_log_scsa_qa.csv`：

| 指标 | Accuracy | Precision | Recall | F1 | Specificity (weighted) |
|---|---|---|---|---|---|
| 数值 | 99.52% | 99.53% | 99.52% | 99.52% | 99.89% |

第 50 epoch 验证集 Accuracy 99.59%。消融各组的完整对比表待补充（`training_log_*.csv` 生成后按同口径填入）。

## 6. 项目结构

```
Wheat_GFT/
├── gft_wheat.py             # 基线 GFT（无 SCSA / QA）
├── gft_wheat_QA.py          # 仅加 QA 分类头
├── gft_wheat_SCSA.py        # 仅加 SCSA 注意力
├── gft_wheat_SCSA_QA.py     # 完整模型（SCSA + QA）
├── training_log_scsa_qa.csv # 主模型逐 epoch 训练/验证/测试记录
├── requirements.txt
└── README.md
```

权重文件（约 400MB）未纳入版本控制，需要时可按第 4 节自行训练复现。

## 7. 引用

论文投稿中，录用后补充 BibTeX。若需引用本仓库：

```bibtex
@misc{gft_scsa_qa_wheat,
  title  = {GFT-SCSA-QA: Fine-grained Wheat Leaf Disease Classification},
  author = {Bo Li, Lu Zhao, Tiwei Zeng, Yidan Chen, Hao Zhao, Laixiang Xu},
  year   = {2026},
  note   = {Manuscript submitted for publication}
}
```

## 8. 联系方式

- 邮箱：zhaolu@huuc.edu.cn
- 问题反馈：在本仓库提交 Issue
