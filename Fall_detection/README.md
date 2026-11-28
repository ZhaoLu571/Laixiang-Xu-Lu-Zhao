# WConv-CRA-YOLO-Fall-Detection

Fall Detection

1. 人体摔倒检测是构建智能化校园安防体系、保障学生运动安全的关键技术之一。在大学体育教学场景中，运动损伤具有突发性与高发性，田径、球类、体操等多样化体育项目带来的剧烈姿态变化，以及室外强光、室内逆光、人群遮挡等复杂环境因素，对实时监测提出了严峻挑战。传统基于穿戴设备的检测方法存在传感器易脱落、误报率高、部署成本大等问题，难以满足公共体育课对普适性、低成本与非侵入性的综合需求。

本文提出一种融合加权卷积（WConv）与通道缩减注意力（CRA）的轻量化摔倒检测模型WConv-CRA-YOLO。该模型以YOLOv12为基线，通过在骨干网络中嵌入WConv模块降低计算复杂度，并集成CRA模块增强对遮挡、多人及小目标场景下的特征判别能力，有效解决了现有方法在计算效率与复杂场景鲁棒性之间难以平衡的核心问题。实验表明，该模型在自建数据集上取得99.5%的mAP50与89.2%的mAP50-95检测精度，对于提升大学体育教学安全保障水平具有重要参考意义。

2. WConv-CRA-YOLO 核心创新点

（1）加权卷积（WConv）模块：针对边缘设备部署的轻量化需求，在骨干网络中嵌入WConv模块。该模块通过引入基于距离的权重矩阵与可学习的缩放因子，在保持特征提取能力的同时，将模型参数量控制在2.52M，显著降低了计算复杂度，使模型能够高效运行于资源受限的校园监控终端。
（2）通道缩减注意力（CRA）模块：为增强模型在遮挡与复杂光照下的特征判别力，在网络关键位置引入CRA模块。该模块通过对查询和键进行通道压缩与空间池化，将计算复杂度从二次降至线性，实现高效的多尺度全局上下文建模，显著提升了模型对人群遮挡场景的理解能力。
（3）双模块协同机制：通过WConv与CRA的协同设计，在保持高推理速度的前提下显著增强了对复杂动态环境的适应能力。WConv模块强化局部判别性特征提取，CRA模块提升全局上下文建模能力，二者互补实现了性能的全面提升。

效率与精度平衡：相较于经典YOLOv12n基线模型，提出的方法在保持 17.53ms 实时推理速度的同时，检测精度（mAP50）从97.2%提升至99.5%，mAP50-95从85.2%提升至94.2%，在复杂场景下的漏检率显著低于基线模型。同时，通过WConv模块的轻量化设计，模型参数量控制在2.52M，满足嵌入式终端的部署需求。

3. 实验数据集：大学生摔倒检测数据集
3.1 数据集概况
本研究基于自建大学体育场景摔倒检测数据集，包含三种大学生体育课摔倒状态，数据集存储于百度网盘，需自行下载后使用： 

| 数据集名称 | 包含类别 | 图像总数 | 图像分辨率 | 数据分布（训练:验证:测试） |
|------------|-------------------------|----------|------------|-----------------------|
| Our fall detection | Standing、 Fall | 4129 | 统一resize至960×544（适配模型输入） | 3:1:1 |

3.2 数据集获取与结构

1. 下载链接：
通过网盘分享的文件：our_fall_detection.zip
链接: https://pan.baidu.com/s/1yEUZeQwhDrBzFySVNIkClA 提取码: ofd1

2. 文件夹组织 （下载后解压至项目根目录，结构如下）：

our_fall_detection/
├── images/
│   ├── train/          # 训练集图像（包含篮球场、跑道、室内场景图像）
│   ├── val/            # 验证集图像（同上）
│   └── test/           # 测试集图像（同上）
└── labels/
    ├── train/          # 训练集标注文件（YOLO格式txt，与图像一一对应）
    ├── val/            # 验证集标注文件
    └── test/           # 测试集标注文件

4. 实验环境配置

4.1 依赖安装
推荐使用Anaconda创建虚拟环境，确保依赖版本匹配：

# 1. 创建并激活虚拟环境
conda create -n wconv-cra-yolo python=3.11
conda activate wconv-cra-yolo

# 2. 安装PyTorch、TorchVision（需适配CUDA版本，示例为CUDA 11.7；CPU用户可替换为cpu版本 ）
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 --index-url https://download.pytorch.org/whl/cu117

# 3. 安装其他核心依赖库（数据处理、可视化、模型工具等）
#    pip 安装（推荐，速度快、兼容性强）
pip install numpy pandas scipy matplotlib seaborn opencv-python pillow tqdm thop

# 4. 安装YOLOv12所需的其他依赖
#    请根据你实际使用的YOLOv12代码库（如sunsmarterjie/yolov12）中的 requirements.txt 进行安装。
#    特别需要注意的是 flash-attention 库的安装，其版本需要与PyTorch和CUDA严格匹配。
#    可以参考原教程，下载与 torch 2.0.1+cu117 兼容的 flash_attn wheel 文件进行本地安装。
#    例如（具体文件名需根据实际情况查找）：
#    pip install flash_attn-2.3.0+cu117torch2.0cxx11abiFALSE-cp311-cp311-win_amd64.whl

4.2 硬件要求
GPU：推荐显存≥8GB的NVIDIA GPU（如RTX 3060/4060，CUDA≥11.7）。训练200轮约3-4小时，显存占用≤4GB。  
CPU：单帧推理约0.3-0.5秒，不推荐完整训练（预估>40小时）。

5. 实验结果
5.1 核心指标对比（USFD数据集）
本文提出的 WConv-CRA-YOLO 与基线 YOLOv12n 及其变体在自建大学体育场景摔倒检测数据集（USFD）上的性能对比如下。结果表明，双模块集成模型在检测精度上显著提升，同时保持了轻量化与实时性优势。

模型	               mAP@50 (%)	mAP@[0.5:0.95] (%)	参数量 (M)	推理速度 (ms)
YOLOv12n (基线)	        97.2	       89.7	          2.5	      17.7
+WConv	                98.5	      92.8	          2.5     	  17.9
+CRA	                98.8	      91.3	          2.5	      18.1
WConv-CRA-YOLO (本文)	99.5	      94.4	          2.5	      17.5
注：

1. mAP@50 指在 IoU 阈值为 0.5 时的平均精度均值，用于衡量模型的基础检测性能。数值越高，模型对目标位置和类别的识别能力越强。

2. mAP@[0.5:0.95] 指在 IoU 阈值从 0.5 到 0.95（步长 0.05）下的平均 mAP，用于衡量模型的定位鲁棒性。数值越高，模型在不同重叠度要求下的表现越稳定。

3. 参数量 (M) 指模型可训练参数的总量（以百万为单位），用于衡量模型的轻量化程度。数值越小，模型体积越小、占用内存越少，越适合边缘设备部署。

4. 推理速度 (ms) 指模型在 NVIDIA GeForce RTX 4060 Laptop GPU 上处理单帧图像的平均耗时，用于衡量模型的响应效率。数值越小，推理速度越快，越适合实时监控场景。

6. 代码使用说明
6.1 模型训练
运行 train.py 脚本启动训练。脚本会自动加载基础 YOLOv12n 模型，并集成 WConv 和 CRA 模块。示例命令（适配跌倒检测数据集）：

python train.py \
  --data ./our_fall_detection \
  --epochs 200 \
  --batch 32 \
  --lr0 0.001 \
  --optimizer SGD \
  --save_dir ./runs/yolov12n_WConv_CRA \
  --device cuda:0
  关键参数说明：

参数名	含义	默认值
--data	数据集根目录路径	./our_fall_detection
--epochs	训练轮数	200
--batch	批次大小（根据显存调整）	32
--lr0	初始学习率	0.001
--optimizer	优化器（SGD / Adam / AdamW）	SGD
--save_dir	模型保存目录	./runs/exp
--device	训练设备（cuda:0 或 cpu）	cuda:0
训练输出：
训练过程中，每 25 轮会自动保存一次模型，训练结束后最佳模型将保存为 best.pt，位于 save_dir/train/weights/ 下。

6.2 模型预测
使用训练好的权重进行单张图像预测，运行 predict.py 脚本，示例命令：

python predict.py \
  --image_path ./images/test/basketball146.jpg \
  --model_path ./weights/best.pt \
  --device cuda:0
  预测输出示例：

📊 PERFORMANCE METRICS RESULTS:
• Parameters: 2.52 M
• FLOPs: 7.6 G (estimated)
测速中...
• Inference Speed: 16.50 ms per image (batch=1, cuda:0)

🎯 PREDICTION RESULT:
Most likely class: standing
Probability: 0.894

6.3 预训练权重
提供基于跌倒检测数据集训练完成的最优权重，可直接用于预测或微调。除随项目仓库附带的权重外，也可通过百度网盘获取完整权重文件：

通过网盘分享的文件：best.zip
链接: https://pan.baidu.com/s/1ebzwZN8G92RwiDSDG0sUoQ 提取码: ofd1

适用场景：针对跌倒检测场景中的“站立(standing)”和“跌倒(fall)”两类分类。若需扩展其他动作类别或类似场景，建议基于此权重微调（冻结部分主干，仅训练检测头，可显著减少训练数据量）。

7. 项目文件结构
WConv-CRA-YOLO-Fall-Detection/
├── data/                                  # 数据集目录（可按需软链接或存放）
│   └── our_fall_detection/                # 跌倒检测数据集（原始结构）
│       ├── images/                         # 图像文件夹
│       │   ├── train/                      # 训练集图像
│       │   ├── val/                        # 验证集图像
│       │   └── test/                       # 测试集图像
│       └── labels/                         # 标签文件夹（YOLO格式txt）
│           ├── train/
│           ├── val/
│           └── test/
├── models/                                 # 整体模型实现
│   ├── yolo_WConv.py                       # WConv模块实现
│   ├──yolo_CRA.py                          # CRA模块实现
|   └──yolo_WConv_CRA                       # 主模型 （整合上述模块）
├── weights/                                 # 预训练权重存放
│   └── best.pt                              # 最优模型权重
├── train.py                                 # 训练脚本（集成WConv/CRA，含最佳训练配置）
├── predict.py                               # 预测与性能评估脚本（输出参数量、FLOPs、速度、预测结果）
├── fall_detection.yaml                       # 数据集配置文件（指向data/own_fall_detection）
├── requirements.txt                          # 依赖包列表
└── README.md                                 # 项目说明文档

8. 已知问题与注意事项
数据集适配：当前模型与权重仅针对“站立(standing)”和“跌倒(fall)”两类场景。若需扩展其他动作类别（如行走、跑步等）或类似监控场景，需补充对应数据集并基于本权重微调；CUDA版本问题：若安装PyTorch时出现CUDA不兼容，可替换为CPU版本（需将所有脚本的 --device 改为 cpu），但训练和推理效率会大幅下降；显存占用：训练时若显存不足（如8GB GPU），建议将 batch 设为8，并通过梯度累积（accumulate=2）等效模拟batch=16，或适当降低 imgsz。

9. 引用与联系方式
9.1 引用方式
论文处于投刊阶段，正式发表后将更新BibTeX引用格式，当前可临时引用：

@article{fall_detection,
  title={A lightweight and efficient deep learning model based on improved YOLOv12 for fall detection in college sport activities},
  author={[Bingxu Cao 1, Lu Zhao 2, Hao Zhao 3, Hao Xi 4, Laixiang Xu 5, Shengyuan Yang 6 and *]},
  journal={[information]},
  year={2026},
  note={Manuscript submitted for publication}
}

9.2 联系方式
若遇到代码运行问题或学术交流需求，请联系：

邮箱zhaolu@huuc.edu.cn
GitHub Issue：直接在本仓库提交Issue，会在1-3个工作日内回复。
