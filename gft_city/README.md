# GFT-SQ

1. 路面坑洼与垃圾堆积智能分类是构建智慧城市精细化管理体系、保障居民出行安全的关键技术之一。在快速城市化进程中，市政异常具有随机分布、形态不规则、背景复杂等特点，坑洼边缘、垃圾纹理等细粒度特征易受光照变化、路面材质、车辆行人遮挡等因素干扰，对自动化识别与实时监测提出了严峻挑战。传统人工巡检与市民上报方式存在效率低、主观性强、覆盖范围有限等问题，地探雷达等方法又依赖人工解译、成本较高且精度不稳定，难以满足大规模城市治理对低成本、非侵入性与普适性的综合需求。

本文提出一种融合空间-通道协同注意力（SCSA）与查询注意力（QA）的轻量化城市治理分类模型 GFT-SQ。该模型以 GFT 为骨干，通过梯度注意力学习对齐与渐进式 patch 筛选聚焦坑洼边缘、垃圾轮廓等判别性区域，并在前端特征提取阶段嵌入 SCSA 模块增强复杂背景下多语义空间与通道特征表达，同时引入即插即用的 QA 模块进行查询驱动的通道语义细化，以缓解小样本标注条件下的过拟合问题。实验表明，该模型在 QR4Change 数据集上取得 94.64% 的分类准确率，对于提升市政异常自动检测能力、支撑智慧城市自动化巡检具有重要参考意义。

## 2. GFT-SQ 核心创新点
（1）空间-通道协同注意力（SCSA）模块：针对复杂街道场景中坑洼边缘、垃圾纹理等细粒度目标易受背景干扰的问题，在特征前端提取阶段嵌入 SCSA 模块。该模块通过多尺度深度可分离一维卷积沿空间维度提取多语义空间线索，并利用单头通道自注意力进行通道语义细化，缓解多尺度卷积带来的语义间隙，显著增强模型对不规则坑洼与垃圾堆积区域的细粒度判别能力。SCSA 采用池化压缩与通道注意力设计，具有即插即用、计算开销可控的特点，便于嵌入现有巡检模型。
（2）查询注意力（QA）模块：为缓解有限标注数据下的过拟合问题并增强全局通道语义表达，在分类头引入 QA 模块。该模块通过可学习查询向量、门控自注意力与多头交叉注意力，对主干输出进行查询驱动的通道细化与特征聚合，替代传统简单线性分类头，使模型在小样本条件下仍能保持较好的泛化能力。QA 仅作用于分类阶段，不改变 GFT 主干结构，具有即插即用优势。
（3）梯度聚焦与双模块协同机制：通过 GFT 的梯度注意力学习对齐与渐进式 patch 筛选，模型能够聚焦坑洼边界、垃圾轮廓等判别性区域，并逐阶段保留 75%、50%、25% 的关键 token，降低自注意力计算冗余；SCSA 进一步强化局部空间-通道细节表达，QA 提升全局语义聚合与小样本泛化能力。三者形成“局部细粒度增强—全局语义细化—判别区域聚焦”的协同机制，在复杂背景和有限标注条件下实现性能互补。

效率与精度平衡：相较于基线 GFT 模型，提出的 GFT-SQ 在 QR4Change 数据集上取得 94.64% 的分类准确率，在复杂背景、小目标缺陷和有限标注场景下表现出更强的细粒度判别与泛化能力。效率方面，GFT 的渐进式 patch 筛选降低了自注意力冗余，SCSA 通过池化压缩与单头通道注意力控制附加开销，QA 仅作用于分类头，整体保持较好的轻量化部署潜力。若需与摔倒检测段落完全对齐，可在实测后补充参数量、FLOPs、单帧推理耗时及相较基线的具体提升数值。

## 3. 实验数据集：城市公民问题图像数据集：坑洼和垃圾
### 3.1 数据集概况
本研究基于公开开源的城市治理场景图像数据集，包含路面坑洼、垃圾堆积等市政异常类别，数据集来源于公开网络资源，需自行下载并按项目目录组织后使用：

| 数据集名称 | 包含类别 | 图像总数 | 图像分辨率 | 数据分布（训练:验证:测试） |
|------------|-------------------------|----------|------------|-----------------------|
| QR4Change | garbage、 pothole | 4933 | 统一resize至224×224 | 3:1:1 |


### 3.2 数据集获取与结构

1. 下载链接：
链接: https://data.mendeley.com/datasets/zndzygc3p3/2#1

2. 文件夹组织 （下载后解压至项目根目录，结构如下）：

Urban Civic Issues Image Dataset Potholes and Garb/
├── garbage/          # 垃圾图像
│   ├── yes/          
│   └── no/           
└── pothole/          # 坑洞图像
    ├── yes/
    └── no/

## 4. 实验环境配置

### 4.1 依赖安装

推荐使用 Anaconda 创建虚拟环境：

```bash
conda create -n gft-sq python=3.11
conda activate gft-sq

# 安装 PyTorch / TorchVision，请按本机 CUDA 版本调整
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu117

# 安装其他依赖
pip install timm scikit-learn pandas numpy pillow tqdm
```

核心依赖包括：`torch`、`torchvision`、`timm`、`scikit-learn`、`pandas`、`numpy`、`Pillow`、`tqdm`。

### 4.2 硬件要求

- GPU：推荐显存 ≥ 8GB 的 NVIDIA GPU，代码默认 `batch_size=8`。
- CPU：可运行，但 200 轮完整训练耗时很长，不推荐。
- 预训练权重：`timm.create_model('vit_base_patch16_224', pretrained=True)` 首次运行需联网下载 ViT-B/16 预训练权重。

## 5. 实验结果

论文报告完整模型 GFT-SQ 在 QR4Change 上取得 94.64% 分类准确率。仓库同时提供基线、单模块消融和完整模型脚本，便于复现实验与对比。

Model version.       	     Params (M)	     FLOPs (G)	   Speed (s)	 Accuracy
Improved GFT	     93.46	         26.108    	   0.0072	     92.00%
Improved GFT+SCSA	 93.47	         26.110	       0.0086	     94.33%
Improved GFT+QA	     104.09	         26.281	       0.0086	     93.62%
GFT-SQ	             104.11	         26.318	       0.0100	     94.64%
注：

1. Params (M) 指模型可训练参数总量，单位为百万（M）。数值越小，模型体积越小、占用内存越少，越适合边缘设备或轻量化部署。表中 QA 相关模型参数量增加较明显，主要来自查询注意力分类头的额外参数。

2. FLOPs (G) 指模型单次前向推理的浮点运算量，单位为十亿（G）。数值越小，表示计算复杂度越低、理论计算开销越小。

3. Speed (s) 指模型在 batch=1 条件下处理单帧图像的平均推理耗时，单位为秒（s）。数值越小，推理速度越快，越适合实时巡检场景；具体耗时受 GPU 型号、CUDA 版本和测试环境影响。

4. Accuracy 指模型在测试集上的分类准确率，数值越高，表示模型对路面坑洼、垃圾堆积等市政异常类别的整体识别能力越强。

模型版本说明：Improved GFT 为基线模型；Improved GFT+SCSA 与 Improved GFT+QA 分别为单模块消融模型；GFT-SQ 为同时集成 SCSA 与 QA 的完整模型。所有模型均在相同数据划分和输入设置下评估，以保证对比公平性。

从表中可见，GFT-SQ 以 104.11M 参数量、26.318G FLOPs 和 0.0100s 单帧推理耗时取得最高 94.64% 分类准确率；SCSA 主要提升细粒度判别能力，QA 进一步改善全局语义聚合与小样本泛化能力，二者协同后取得最佳精度。

## 6. 代码使用说明

### 6.1 模型训练

运行 gft_city_SCSA_QA.py 脚本启动完整模型 GFT-SQ 训练。脚本会自动加载 vit_base_patch16_224 预训练权重，并集成 SCSA 与 QA 模块。运行前请在脚本 __main__ 中修改数据集路径与保存路径：
dataset_root = r'D:\GFT\city\dataset\Urban Civic Issues Image Dataset Potholes and Garb'
save_dir = r'D:\GFT\city\trainResult'

示例命令：
python gft_city_SCSA_QA.py

关键参数说明：
dataset_root	数据集根目录路径	D:\GFT\city\dataset\Urban Civic Issues Image Dataset Potholes and Garb
save_dir	模型与日志保存目录	D:\GFT\city\trainResult
num_epochs	训练轮数	200
batch_size	批次大小（根据显存调整）	8
base_lr	基础学习率，配合 LLRD 分层衰减	3e-5
optimizer	优化器	AdamW（weight_decay=0.05）
scheduler	学习率调度器	CosineAnnealingLR
criterion	损失函数	CrossEntropyLoss(label_smoothing=0.1)
mixup_fn	Mixup / CutMix 配置	alpha=0.2, prob=0.2, switch_prob=0.5
device	训练设备，自动选择	cuda（无 GPU 时为 cpu）

补充说明：

数据划分固定为 train:val:test = 3:1:1，随机种子 torch.manual_seed(42)，四个脚本保持一致。

完整模型默认在第 160 轮关闭 Mixup 并切换轻度增强微调；若做公平消融，请按前文建议统一关闭或统一开启。

最优权重保存条件为验证集准确率提升，而非固定轮数保存。

训练输出：

训练过程中，验证集准确率提升时会自动保存当前最优模型 best_gft_city_scsa_qa.pth，位于 save_dir 下；每轮训练/验证指标同步记录到 training_log_scsa_qa.csv。训练结束后脚本会自动加载最优权重，并在测试集上开启 4 视角 TTA 输出最终指标。

其他脚本对应输出：

| 脚本 | 默认保存目录 | 最优权重名 |
|---|---|---|
| `gft_city.py` | `D:\GFT\city\trainResult_baseline` | `best_baseline.pth` |
| `gft_city_QA.py` | `D:\GFT\city\trainResult_QA_only` | `best_QA_only.pth` |
| `gft_city_SCSA.py` | `D:\GFT\city\trainResult_scsa_only` | `best_scsa.pth` |
| `gft_city_SCSA_QA.py` | `D:\GFT\city\trainResult` | `best_gft_city_scsa_qa.pth` |

### 6.2 预训练权重
提供基于城市治理异常分类数据集训练完成的完整模型最优权重，可直接用于推理或微调。权重通过百度网盘获取：

通过网盘分享的文件：城市治理预训练权重
链接: https://pan.baidu.com/s/1vbpTHlh5Ph1uUEzl3yKkeg?pwd=ofd1 提取码: ofd1

适用场景：当前权重与代码默认数据集类别一致，面向路面坑洼、垃圾堆积等城市治理异常分类任务。若需扩展其他市政缺陷类别或类似街道场景，建议基于此权重微调（可冻结部分主干，仅训练分类头或 QA 头），以显著减少所需训练数据量。

## 7. 项目文件结构

GFT-SQ-Urban-Governance/
├── gft_city.py                    # GFT Baseline：无 SCSA、无 QA
├── gft_city_QA.py                 # GFT + QA 消融
├── gft_city_SCSA.py               # GFT + SCSA 消融
├── gft_city_SCSA_QA.py            # 完整 GFT-SQ：SCSA + QA
├── dataset/
│   └── Urban Civic Issues Image Dataset Potholes and Garb/
│       ├── garbage/
│       │   ├── yes/
│       │   └── no/
│       └── pothole/
│       │   ├── yes/
│       └── └── no/
├── trainResult_baseline/          # 基线结果
├── trainResult_QA_only/           # QA 消融结果
├── trainResult_scsa_only/         # SCSA 消融结果
├── trainResult/                   # 完整模型结果
└── README.md

## 8. 已知问题与注意事项
数据集适配方面，代码按“两级目录自动生成类别”，论文使用 QR4Change，仓库默认路径为 Urban Civic Issues Image Dataset Potholes and Garb，复现论文数值时请确认数据集路径、类别目录和类别数与论文一致；预训练权重方面，timm 首次运行需要下载 ViT-B/16 预训练权重，离线环境需提前准备缓存；显存不足时可降低 batch_size，完整模型默认 batch=8、输入 224×224；训练时长方面，默认 200 epochs，完整模型含两阶段微调与 TTA，CPU 训练不推荐；消融数值方面，README 仅列出论文报告的完整模型 94.64%，单模块消融请以实际训练日志为准；TTA 仅测试阶段开启 4 视角，训练与验证阶段不开启；随机性方面，数据划分使用 torch.manual_seed(42)，但不同硬件、CUDA、timm/PyTorch 版本可能带来轻微数值差异。

## 9. 引用与联系方式
### 9.1 引用方式
论文处于投刊阶段，正式发表后将更新BibTeX引用格式，当前可临时引用：

@article{Classification,
  title={A Lightweight GFT-SQ Model for Pit and Garbage Classification in Urban Governance},
  author={[作者姓名，待发表时补充]},
  journal={[期刊名称，待录用后补充]},
  year={2026},
  note={Manuscript submitted for publication}
}

### 9.2 联系方式

如遇到代码运行问题或学术交流需求，请联系：

- 邮箱：`zhaolu@huuc.edu.cn`
- GitHub Issue：可在本仓库提交 Issue，会在 1–3 个工作日内回复。
