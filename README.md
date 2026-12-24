# 代码仓库索引

本仓库收录在读论文的代码与实验记录，每个方向一个子目录，各自带独立 README。

| 目录 | 方向 | 核心内容 |
|---|---|---|
| [Fall_detection](./Fall_detection) | 人体摔倒检测 | WConv-CRA-YOLOv12，mAP50 99.5%，参数量 2.52M |
| [gft_city](./gft_city) | 城市治理异常分类 | GFT + SCSA + QA，QR4Change 测试集 Acc 94.64% |

## 使用约定

- 各子目录的 README.md 为该项目入口，含环境安装、数据准备与训练命令
- 数据集与权重文件不纳入版本控制，按各 README 的说明自行获取或训练
- gft_city 的数据集根目录通过脚本中的 dataset_root 指定，运行前请修改为本地实际路径

## 联系

zhaolu@huuc.edu.cn
