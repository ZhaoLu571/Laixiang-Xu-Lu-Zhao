# 代码仓库索引

本仓库收录在读论文的代码与实验记录，每个方向一个子目录，各自带独立 README。

| 目录 | 方向 | 核心内容 |
|---|---|---|
| [Fall_detection](./Fall_detection) | 人体摔倒检测 | WConv-CRA-YOLOv12，mAP50 99.5%，参数量 2.52M |
| [Wheat_GFT](./Wheat_GFT) | 小麦病害细粒度分类 | GFT + SCSA + QA，测试集 Acc 99.52% |

## 使用约定

- 各子目录的 `README.md` 为该项目入口，含环境安装、数据准备与训练命令
- 数据集与权重文件不纳入版本控制，按各 README 的说明自行获取或训练
- 环境变量 `WHEAT_DATA_ROOT` 可用于指定 `Wheat_GFT` 的数据集根目录

## 联系

zhaolu@huuc.edu.cn
