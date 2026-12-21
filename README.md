# 人机交互期末设计 · 手写多数字识别与 CIFAR-100 图像分类工作台

基于 Flask + PyTorch 的人机交互 Web 项目，严格按 MVC 分层：

| 层次 | 位置 | 职责 |
|---|---|---|
| Model | `models/` | `digit_fc.py` 全连接网络、`lenet_cifar100.py` LeNet-5、`segment.py` 多数字分割预处理、`weights/` 权重 |
| View | `templates/` + `static/` | 画板页面、图像分类页面、CSS 与 JS 交互逻辑 |
| Controller | `app.py` | 页面路由 + `/api/recognize`、`/api/classify`、`/api/sample` 推理接口 |

## 功能

1. **手写多数字识别画板**（`/board`）：三层 Canvas（点阵背景 / 笔迹 / 识别框覆盖层），支持 5 种画笔颜色、笔宽调节、橡皮、撤销（Ctrl+Z）、清空；提交后二值化 → 连通域分割 → 每个数字归一化为 28×28 → 全连接网络逐位分类 → 从左到右拼接，并在画板上画出定位框与置信度。
2. **CIFAR-100 图像分类**（`/classify`）：点击或拖拽上传图片，或随机抽取 CIFAR-100 测试集样本，LeNet-5 输出 Top-5 概率条形图，并对照真实标签判断对错。
3. **实验可视化**（`results/figs/`）：训练曲线、每类 Precision/Recall/F1 柱状图、混淆矩阵、网络结构图。

## 目录结构

```
人机交互/
├── app.py                    # Flask 入口（Controller）
├── models/                   # Model 层
│   ├── digit_fc.py           # 全连接网络 784-512-256-128-10
│   ├── lenet_cifar100.py     # LeNet-5（3×32×32 输入，100 类）
│   ├── segment.py            # 二值化、连通域分割、28×28 归一化
│   └── weights/              # digit_fc.pth、lenet_cifar100.pth
├── train/
│   ├── train_mnist.py        # 训练全连接网络（数据增强 + 余弦退火）
│   ├── train_cifar100.py     # 训练 LeNet-5
│   ├── evaluate.py           # 生成每类 Precision/Recall/F1 表格与总体指标
│   ├── visualize.py          # 训练曲线、指标图、混淆矩阵
│   └── network_diagram.py    # 网络结构图 + 逐层文字描述表
├── templates/                # View 层模板（base / index / board / classify）
├── static/                   # View 层样式与脚本（css/style.css、js/board.js、js/classify.js）
├── data/                     # MNIST、CIFAR-100 数据集
├── results/                  # 指标表、图片、训练历史
├── 附加题_Controlpose/       # ControlPose 复现脚本与结果
└── report/                   # 期末报告与演示视频
```

## 运行环境

- Python 3.10+（Ubuntu 下使用 Anaconda 环境）
- PyTorch（CPU 版即可）
- Flask、torchvision、opencv-python-headless、numpy、pillow、matplotlib、scikit-learn

## Ubuntu 运行步骤

```bash
# 1. 安装依赖（二选一）
conda install pytorch torchvision cpuonly -c pytorch -y
pip install -r requirements.txt

# 2. 启动网页（MNIST 权重已随仓库提供；CIFAR-100 首次抽样本会自动下载）
python app.py
# 浏览器访问 http://127.0.0.1:5000

# 3. 如需重新训练（数据集由 torchvision 自动下载到 data/）
python train/train_mnist.py
python train/train_cifar100.py 20

# 4. 指标评估与可视化
python train/evaluate.py
python train/visualize.py
python train/network_diagram.py
```

Windows 下把 `python` 换成 `D:\python\python.exe` 即可，其余命令相同。