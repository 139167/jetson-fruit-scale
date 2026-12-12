# Jetson Fruit Scale

[English](README.md) | **简体中文**

**Jetson Nano 智能水果计价秤**
USB 摄像头 + 冻结主干 ResNet18 分类、HX711 称重、PyQt5 全屏计价

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.5%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Jetson Nano](https://img.shields.io/badge/Jetson-Nano-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/embedded/jetson-nano)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **项目类型**：Jetson Nano 边缘视觉工程样机（水果称重计价）
>
> **作者**：MMiter（见 [LICENSE](LICENSE)）
>
> **硬件**：NVIDIA Jetson Nano / USB 摄像头 / HX711 + 5 kg 称重传感器 / Arduino / 触摸屏
>
> **模型**：torchvision ResNet18，冻结主干，10 类全连接头，192×192 输入

本仓库是一台自助水果计价秤的单机原型。USB 摄像头画面送入 ResNet18：主干冻结，只重训最后一层全连接，输出 10 类水果；Arduino 读取 HX711 与 5 kg 称重传感器，通过串口持续上报克数；PyQt5 窗口全屏运行，把品类、重量、单价与总价拼到同一屏，显示静态支付二维码，并把每笔完成的交易追加到 `result.txt`。训练权重与两张界面图片不随仓库分发，[models/README.md](models/README.md) 与 [assets/README.md](assets/README.md) 说明了需要自备的文件。

---

## 目录

- [1. 背景与目标](#1-背景与目标)
- [2. 设计概览](#2-设计概览)
- [3. 可验证行为与参数](#3-可验证行为与参数)
- [4. 仓库结构](#4-仓库结构)
- [5. 代码结构](#5-代码结构)
- [6. 接口与配置](#6-接口与配置)
- [7. 快速开始](#7-快速开始)
- [8. 复现与使用](#8-复现与使用)
- [9. 代码与文档对应关系](#9-代码与文档对应关系)
- [10. 硬件与部署](#10-硬件与部署)
- [11. 安全与凭据处理](#11-安全与凭据处理)
- [12. 局限与后续工作](#12-局限与后续工作)
- [13. 许可证](#13-许可证)

---

## 1. 背景与目标

水果摊结账时，收银员要依次识别品类、称重、查单价、算总价。每一步都可能按错键，也可能让队伍变长。本项目把这几步放到一台 Jetson Nano 上，用摄像头、称重传感器和触摸屏完成。

设计围绕三个具体问题：

1. 冻结主干的 ResNet18 只训练最后一个 10 类全连接层，能否在 Jetson Nano 的 CPU 上、在秤读数稳定后对单帧画面完成分类？
2. 秤应该如何判断水果已经放稳，使每次称重只触发一次分类，而不是每帧都触发？
3. 能否在不联网的前提下，把品类、重量和单价表变成屏幕上的总价，并留下只追加的交易记录？

范围是工程样机，不是计量器具：仓库里没有支付对接、没有标定界面，也没有精度基准。

## 2. 设计概览

| 组件 | 设计 |
|---|---|
| 分类 | `torchvision.models.resnet18(pretrained=True)`；主干参数全部冻结；`fc` 换成 `nn.Linear(512, 10)`；192×192 RGB 输入；CPU 推理 |
| 称重 | HX711 24 位 ADC + 5 kg 称重传感器；Arduino D2（SCK）、D3（DT）；9600 波特率；每 250 ms 输出一次克数 |
| 判稳 | 6 点滑动窗口（`weight = [0] * 6`）；`max - min <= 2 g`、最新值 `> 10 g`、且与上次结算值相差 `> 2 g` 时触发 |
| 置信度 | softmax 最大值 `>= 0.5`；否则索引为 `-1`，落到末尾的 `error` 类 |
| 计价 | `src/main.py` 中的 `price` 字典，单位元/千克；`total = price * grams / 1000`，显示一位小数 |
| 界面 | PyQt5 `QWidget`，6 个标签，全屏；两个 `QThread` 通过 Qt 信号把结果送回 GUI 线程 |
| 交易记录 | 每次成功称重向仓库根目录的 `result.txt` 追加一行 |
| 路径 | 由 `__file__` 推导仓库根目录；`FRUIT_MODEL` 可覆盖权重路径；素材固定从 `assets/` 读取 |

`Thread` 负责摄像头与推理，`Thread2` 负责串口。共享的可变状态只有模块级 `weight` 列表和 `weight_now` 标量：摄像头线程在窗口稳定时触发分类，GUI 线程在 `setWeight` 槽里更新窗口。没有加锁，见第 12 节。

## 3. 可验证行为与参数

本 README 没有运行基准测试。预训练权重不在仓库中，代码和 notebook 也没有记录准确率、延迟或吞吐数据。下表列出可以直接在源码中核对的行为与参数。

| 项目 | 取值 | 来源 |
|---|---|---|
| 模型与输入 | ResNet18，ImageNet 预训练，10 类头，192×192 RGB | `notebooks/train_prog.ipynb`；`src/main.py` |
| 训练 | 冻结主干，只优化 `fc`；20 个 epoch，Adam，lr 0.001，batch 4，交叉熵 | `notebooks/train_prog.ipynb` |
| 类别与单价 | 10 类水果加 `error`；10 个水果单价，`error` = 0 | `src/main.py` |
| 判稳 | 6 个采样点；max − min ≤ 2 g；最新值 > 10 g；与上次结算值相差 > 2 g | `src/main.py` |
| 置信度阈值 | 0.5 | `src/main.py` |
| 串口 | `/dev/ttyTHS1`，9600 波特率，1 s 超时 | `src/main.py` |
| Arduino 输出 | 每 250 ms 输出克数 | `arduino/HX711_5Kg.ino` |
| 权重文件 | 完整 `torch.nn.Module`，约 43 MB | `models/README.md` |
| 推理设备 | CPU | `src/main.py` |

## 4. 仓库结构

```
jetson-fruit-scale/
├── README.md / README.zh-CN.md      英文与中文文档
├── LICENSE                          MIT
├── requirements.txt                 运行与训练依赖
├── .gitattributes / .gitignore      Linguist 规则；忽略权重、数据与 result.txt
├── arduino/                         HX711.h、HX711.cpp、HX711_5Kg.ino
├── assets/README.md                 welcome.jpg 与 zhifu2.png 的占位说明
├── docs/iterations/                 4.py、5.py、6.py、7.py；历史版本
├── models/README.md                 best_model.pth（约 43 MB）的占位说明
├── notebooks/                       train_prog.ipynb、Final.ipynb
├── src/                             main.py、gui_class.py、main_window.py、video_display.py
└── ui/                              gui_class.ui、untitled.ui、untitled_generated.py
```

`result.txt` 在运行时生成于仓库根目录，已被 .gitignore 忽略。缓存、虚拟环境和下载的数据集不纳入版本库，新克隆的仓库中不存在。

## 5. 代码结构

### 5.1 分层

| 层 | 文件 | 职责 |
|---|---|---|
| 应用 | `src/main.py` | 路径解析、摄像头与串口线程、判稳与置信度门限、单价查询、GUI 槽、交易记录 |
| 界面 | `src/gui_class.py`、`src/main_window.py`、`ui/` | Qt Designer 源文件与 `pyuic5` 产物；`gui_class.py` 是 `main.py` 使用的窗体 |
| 视频组件 | `src/video_display.py` | 独立的摄像头/文件/RTSP 查看器；`main.py` 不导入 |
| 训练 | `notebooks/` | 迁移学习训练与早期单体快照 |
| 固件 | `arduino/` | HX711 位操作读取、去皮、250 ms 串口输出 |
| 归档 | `docs/iterations/` | 4–7 的开发快照，运行时不导入 |
| 占位 | `models/README.md`、`assets/README.md` | 未分发权重与图片的说明 |

### 5.2 数据流

```mermaid
flowchart LR
    CAM[USB 摄像头<br/>VideoCapture 0] --> FRAME[RGB 帧]
    SER[Arduino + HX711<br/>9600 波特率] --> WT[Thread2<br/>解析克数]
    WT --> WIN[setWeight<br/>6 点窗口]
    WIN --> GATE{稳定?<br/>极差 ≤ 2 g<br/>最新 > 10 g<br/>差值 > 2 g}
    GATE -- 否 --> FRAME
    GATE -- 是 --> PRE[缩放 192x192<br/>转张量]
    PRE --> NET[ResNet18<br/>冻结主干<br/>10 类全连接]
    NET --> SOFT[softmax] --> CONF{最大值 ≥ 0.5}
    CONF -- 是 --> CLS[类别索引]
    CONF -- 否 --> ERR[error 索引 -1]
    CLS --> BUY[查单价<br/>总价 = 单价 x 克数 / 1000]
    ERR --> BUY
    BUY --> UI[PyQt5 状态 1 或 2]
    UI --> TXT[result.txt]
    WIN --> ZERO{重量为 0?}
    ZERO -- 是 --> WAIT[状态 0<br/>welcome.jpg]
```

### 5.3 核心模块

| 文件 | 说明 |
|---|---|
| `src/main.py` | 定义 `ROOT`、`MODEL_PATH`、`ASSETS_DIR`、`RESULT_FILE`；加载完整模型；`Thread` 取帧、检查 6 点窗口、缩放到 192×192、调用 `predict_image` 并发出类别/状态；`Thread2` 解析串口行；`GUI` 构建 `Ui_Form`、连接信号、调用 `showFullScreen()` 并写 `result.txt` |
| `src/gui_class.py` | 由 `ui/gui_class.ui` 生成；定义 `Ui_Form` 及 `label` 到 `label_6`；`setupUi` 还会设置一个旧的绝对路径图片，随后被应用覆盖 |
| `src/main_window.py` | 由仓库中不存在的 `MainWindow.ui` 生成；没有任何入口导入 |
| `src/video_display.py` | `Display` 类，支持摄像头、文件和 RTSP 播放；需要 `radioButtonCam`、`radioButtonFile`、`Open`、`Close`、`DispalyLabel`；RTSP 地址来自 `FRUIT_SCALE_RTSP_URL` |
| `arduino/HX711_5Kg.ino` | `setup()` 以 9600 启动串口、等待 3 s 并去皮；`loop()` 每 250 ms 输出克数 |
| `arduino/HX711.cpp`、`arduino/HX711.h` | 引脚宏 `HX711_SCK 2`、`HX711_DT 3`；24 位读取、增益 128；`GapValue 430` 换算为克 |
| `notebooks/train_prog.ipynb` | 用 `ImageFolder` 读取 `fruit/train` 与 `fruit/test`；冻结 ResNet18；训练 `fc` 20 个 epoch；把完整模型保存为 `./fruit_model.pth` |
| `notebooks/Final.ipynb` | 更早的单 cell 应用副本，含写死的 Windows 与 Linux 路径；仅作记录，不是当前入口 |
| `docs/iterations/4.py` … `7.py` | `src/` 之前的版本：4–6 用 Keras；7 是早期 PyTorch/CUDA 版；均未被导入 |

## 6. 接口与配置

### 6.1 运行时配置

| 变量 | 默认值 | 读取方 | 作用 |
|---|---|---|---|
| `FRUIT_MODEL` | `<repo>/models/best_model.pth` | `src/main.py` | 完整权重文件的路径 |
| `FRUIT_SCALE_RTSP_URL` | `""` | `src/video_display.py` | 独立查看器的 RTSP 地址 |

```bash
export FRUIT_MODEL=/opt/fruit-scale/best_model.pth
export FRUIT_SCALE_RTSP_URL="rtsp://<user>:<password>@<camera-ip>:554/h264/ch1/main/av_stream"
```

`FRUIT_MODEL` 在导入时读取。默认值为 `<repo>/models/best_model.pth`；相对路径按当前工作目录解析。文件必须是完整的 pickle 模型对象，因为 `src/main.py` 直接调用 `torch.load`，而不是加载 `state_dict`。

`FRUIT_SCALE_RTSP_URL` 只在 `src/video_display.py` 选中摄像头单选按钮时读取。默认值为空字符串：变量未设置时，`cv2.VideoCapture("")` 打不开视频流，显示循环立即退出，标签保持空白；该分支没有回退到摄像头索引 0。仓库刻意不保存任何摄像头凭据，URL（包括用户名和密码）在运行时由环境提供。主程序 `src/main.py` 不导入 `video_display`，而是直接用 `cv2.VideoCapture(0)` 打开本地摄像头。

### 6.2 串口协议

| 参数 | 取值 |
|---|---|
| 设备 | `/dev/ttyTHS1` |
| 波特率 | 9600 |
| 帧格式 | pyserial 默认 8-N-1 |
| 读超时 | 1 s |
| Arduino 输出周期 | 250 ms |
| 主机解析 | `line[:-3]`，拒绝含空格、`g`、CR、LF 的字节，再 `int()` |
| 重连 | 异常后 sleep 0.5 s 并重新打开串口 |

```text
# arduino/HX711_5Kg.ino 实际发送
1234\r\n

# src/main.py 的 line[:-3] 假设存在 3 字节尾部
1234g\r\n
```

按仓库内固件运行时，主机会连同 CR/LF 一起多删掉最后一位数字；后果见第 12 节。

### 6.3 模型输入与类别表

| 索引 | 类别 | 单价（元/千克） |
|---:|---|---:|
| 0 | `apple` | 8.00 |
| 1 | `banana` | 4.50 |
| 2 | `grapes` | 2.70 |
| 3 | `kiwi` | 10.00 |
| 4 | `mango` | 8.20 |
| 5 | `orange` | 5.60 |
| 6 | `pear` | 7.00 |
| 7 | `pineapple` | 7.50 |
| 8 | `pomegranate` | 4.50 |
| 9 | `watermelon` | 5.00 |
| 10 | `error` | 0.00 |

- 索引顺序必须与 `ImageFolder` 的字母序目录一致：notebook 用 `ImageFolder` 训练，`GUI.resultshow` 用模型输出索引去取 `variety` 列表。
- `classes` 复制了 10 个水果名，但运行时不引用；应用实际索引的是带末尾 `error` 的 `variety`。
- 推理链路：`Image.fromarray(rgbImage)` → `resize((192, 192))` → `transforms.functional.to_tensor`（缩放到 `[0, 1]`）。训练时的 mean/std 归一化在 `src/main.py` 中被注释掉；见第 12 节。
- 总价：`fruit_price * weight_now / 1000`，用 `%.1f` 格式化。置信度低于 0.5 时发出索引 `-1`，选中 `error` 并进入 GUI 状态 2。

### 6.4 GUI 状态与素材

| 状态 | 触发条件 | 状态文字 | 图片 | 副作用 |
|---:|---|---|---|---|
| 0 | `weight[-1] == 0` | 等待检测 / 请放入果蔬 | `assets/welcome.jpg` | 把 `weight_now` 置 0，报价清为 `无 / 0.00 / 0.0` |
| 1 | 类别置信度 `>= 0.5` | 检测完成 / 请支付 X 元 | `assets/zhifu2.png` | 向 `result.txt` 追加一行 |
| 2 | 类别置信度 `< 0.5` | 检测失败 / 当前放置物品不是果蔬 / 请重新放置 | `assets/welcome.jpg` | 不写记录 |

```text
2026年12月12日 15:16:17 apple 8.00  1200 g 9.6
```

时间戳由 `QDateTime.toString()` 生成，随区域设置变化；类别之后的字段依次是单价、克数和总价（元）。两张图片从 `assets/` 读取并缩放到 400×400；[assets/README.md](assets/README.md) 建议准备约 400×400 的图片。缺图只会让标签空白，不影响分类与计价。

## 7. 快速开始

前置条件：Jetson Nano，或其他带 Python 3 和显示器的 Linux 主机；PyTorch 与 torchvision（Jetson 上应安装与 JetPack 匹配的 NVIDIA wheel，不要直接 `pip install torch`）；枚举为 `/dev/video0` 的 USB 摄像头；烧录了 HX711 固件的 Arduino 与 5 kg 称重传感器；`models/best_model.pth` 以及 `assets/` 下的两张图片。

```bash
cd jetson-fruit-scale
pip install -r requirements.txt
python3 -c "import torch, torchvision, cv2, serial, PyQt5; print('imports ok')"
```

> **仓库不包含**：`models/best_model.pth`（约 43 MB）与 `assets/welcome.jpg` / `assets/zhifu2.png`。从 [Releases](https://github.com/139167/jetson-fruit-scale/releases) 下载权重放到 `models/`，并阅读 [models/README.md](models/README.md)；按 [assets/README.md](assets/README.md) 准备两张图片。程序在类定义阶段加载权重，文件缺失时会在窗口出现前报错退出。两张图片只影响界面显示，缺图时对应区域为空白。

1. 用 Arduino IDE 打开 `arduino/HX711_5Kg.ino`，选择开发板并上传。启动后等待 3 s、完成去皮，然后以 9600 波特率每 250 ms 输出一次克数。
2. 从 `src/` 目录启动程序，保证 `gui_class` 可导入：

```bash
cd src
python3 main.py
```

串口在 `Thread2.run` 中写死为 `/dev/ttyTHS1`；如果开发板把 Arduino 枚举成 `/dev/ttyACM0` 等其他设备，需要改这一行。窗口调用 `showFullScreen()`，没有窗口化回退。

## 8. 复现与使用

| 任务 | 命令 | 产出 |
|---|---|---|
| 安装依赖 | `pip install -r requirements.txt` | 含 PyTorch、OpenCV、pyserial、PyQt5 的 Python 环境 |
| 导入冒烟测试 | `python3 -c "import torch, torchvision, cv2, serial, PyQt5; print('imports ok')"` | `imports ok` |
| 训练模型 | `jupyter notebook notebooks/train_prog.ipynb` | notebook 工作目录下的 `fruit_model.pth` |
| 运行计价秤 | `cd src && python3 main.py` | 全屏 GUI；每次成功称重向 `result.txt` 追加记录 |
| 使用其他权重 | `cd src && FRUIT_MODEL=/path/to/best_model.pth python3 main.py` | 用指定权重文件运行的应用 |
| 烧录固件 | Arduino IDE，`arduino/HX711_5Kg.ino` | 9600 波特率的克数流 |

训练 notebook 期望 `./fruit/train/<类别>/*.jpg` 与 `./fruit/test/<类别>/*.jpg`，每个类别一个目录。数据集不在仓库中。notebook 把 `fruit_model.pth` 保存为完整模型；应用需要 `models/best_model.pth`，因此要复制或重命名该文件，并保持类别目录顺序不变。[models/README.md](models/README.md) 说明了 Release 中可能同时提供的其他权重文件。`requirements.txt` 不包含 Jupyter；如果环境里还没有，需要单独安装。

## 9. 代码与文档对应关系

| 文档/主张 | 代码 | 状态 |
|---|---|---|
| 10 类 ResNet18 迁移学习、冻结主干 | `notebooks/train_prog.ipynb`：`resnet18(pretrained=True)`、`requires_grad = False`、`fc = nn.Linear(in_f, 10)` | ✅ |
| 192×192 输入、CPU 推理 | notebook 的 `Resize((192, 192))`；`src/main.py` 的 `img.resize((192, 192))`、`device = torch.device('cpu')` | ✅ |
| 判稳触发与置信度阈值 | `src/main.py` 的 `Thread.run` 条件与 `if max(preds) >= 0.5` | ✅ |
| 单价表与总价 | `src/main.py` 的 `price`、`GUI.resultshow` | ✅ |
| 9600 波特率、`/dev/ttyTHS1` | `src/main.py` 的 `Thread2.run`；`arduino/HX711_5Kg.ino` | ✅ |
| 权重路径覆盖 | `src/main.py` 的 `FRUIT_MODEL` | ✅ |
| 从环境读取 RTSP 地址 | `src/video_display.py` 的 `Display.Open` | ⚠️ 已实现，但 `main.py` 不导入该模块，仓库内 `.ui` 也没有它需要的控件名 |
| 缺失权重与图片 | 类定义处的 `torch.load`；`QPixmap(str(ASSETS_DIR / ...))` | ⚠️ 缺权重会中止启动；缺图片只留下空白标签 |
| 训练 notebook 直接产出部署权重 | notebook 保存 `./fruit_model.pth`；`src/main.py` 加载 `models/best_model.pth` | ⚠️ 需要手动复制或重命名 |
| 固件与主机解析一致 | `arduino/HX711_5Kg.ino` 发送 `<数字>\r\n`；`src/main.py` 用 `line[:-3]` 截断 | ⚠️ 不一致，最后一位数字被丢弃 |
| Keras `predict()` 辅助函数 | `src/main.py` 的 `predict()`，相关 import 已注释 | ⚠️ 死代码，调用会 `NameError` |
| `src/main_window.py` | 由不存在的 `MainWindow.ui` 生成；未被导入 | ⚠️ 遗留文件 |

## 10. 硬件与部署

| 项目 | 取值 | 来源 |
|---|---|---|
| 计算与显示 | Jetson Nano，CPU 推理；全屏 Qt 窗体，设计尺寸 1450×691 | `src/main.py`；`src/gui_class.py` |
| 摄像头 | 索引 0 的 USB 摄像头；CSI 相关 import 已注释；预览缩放到 640×480 | `src/main.py` |
| 传感器与 ADC | 5 kg 称重传感器；HX711 24 位、增益 128 | `arduino/HX711.cpp`、`arduino/HX711_5Kg.ino` |
| Arduino 引脚 | SCK = D2，DT = D3 | `arduino/HX711.h` |
| 标定 | `GapValue = 430`，即每克对应的原始计数 | `arduino/HX711.cpp` |
| Arduino 串口 | 9600 波特率，250 ms 周期，启动 3 s 后去皮 | `arduino/HX711_5Kg.ino` |
| 主机串口 | `/dev/ttyTHS1`，9600 波特率，1 s 超时 | `src/main.py` |

固件只定义了这两个数据引脚；供电与接地取决于 HX711 板卡，仓库中没有编码。`GapValue` 与称重传感器和板卡相关，更换任一部件都需要重新标定。`Get_Maopi()` 只在启动时去皮：没有漂移补偿，也没有重新去皮按钮。串口设备名写死在 `Thread2.run` 中，界面始终调用 `showFullScreen()`；没有窗口化模式、systemd 单元或自启动脚本。

## 11. 安全与凭据处理

- **仓库中没有摄像头凭据。** `src/video_display.py` 原先硬编码了带摄像头用户名和密码的 RTSP 地址。本次清理后，地址来自 `FRUIT_SCALE_RTSP_URL`，[6.1 节](#61-运行时配置)的示例只使用占位符。
- **未设置即为空，而不是默认视频流。** 默认值是 `""`，未设置或地址错误时只会得到空白查看器，不会静默连接到内置地址。这是有意为之：仓库里没有可泄漏的默认凭据 URL。
- **环境变量不是保险箱。** 同一用户的其他进程可以看到环境变量，shell 历史和进程管理器也可能记录它。请从密钥存储或未跟踪的本地文件注入地址，不要把真实 URL 或密码提交到仓库。
- **RTSP 链路是可选的。** `src/main.py` 从不读取 `FRUIT_SCALE_RTSP_URL`，而是打开 `VideoCapture(0)`；该变量只影响独立的查看器。
- **交易记录。** `result.txt` 是只追加的纯文本，包含时间戳、类别、单价、克数和总价；它已被 .gitignore 忽略，不包含顾客身份信息。
- **加载模型即执行代码。** `torch.load` 加载完整模块时会反序列化任意 Python 对象；只加载来源可信的 `best_model.pth`。
- **串口输入是可信的。** 主机直接解析 Arduino 发来的内容，没有校验和或认证；能接触 UART 的人可以注入读数。

## 12. 局限与后续工作

以下问题在现有源码中可以直接看到，本次清理没有修复。

1. **Keras `predict()` 是死代码。** `src/main.py` 的 `predict()` 使用 `image.img_to_array` 和 `preprocess_input`，但 `keras.preprocessing` 与 `keras.applications.inception_v3` 的 import 已被注释。调用它会抛 `NameError`；运行时走的是 `predict_image()`。
2. **串口解析依赖 3 字节尾部。** `Thread2.run` 执行 `weight_ = line[:-3]`，并拒绝含空格、`g`、CR、LF 的行。仓库内的 `arduino/HX711_5Kg.ino` 只发送 `<数字>\r\n`，因此最后一位数字会被丢掉。固件格式一变，或出现校验和、多行消息，解析就会失效。应改用 `line.strip()` 加正则，或使用带帧头的协议。
3. **`weight` 列表没有并发保护。** 模块级 6 元素列表在摄像头线程（`Thread.run`）中读取，在 GUI 线程（`GUI.setWeight`）中修改。`pop(0)` 与 `append()` 是两个独立操作；GIL 的原子性并不覆盖这一对操作。`weight_now` 由摄像头线程写入、由 GUI 线程读取，二者没有同步。用 `queue.Queue` 或加锁后的快照更稳妥。
4. **只微调一层全连接。** notebook 冻结全部主干参数，只优化 `fc`（512→10）。这样做成本低，对 10 类够用，但特征无法适应新的摄像头、光照或水果集合。增加类别就要换新头并重训，仓库中也没有记录留出集准确率。
5. **推理预处理与训练不一致。** 训练用 mean/std 0.5 做 `transforms.Normalize`，而 `src/main.py` 的 `preprocess()` 把减均值/除标准差注释掉了，运行时输入是 `[0, 1]` 张量。模型在运行时看到的输入分布与训练时不同。
6. **缺失文件没有优雅处理。** `Thread.model = torch.load(MODEL_PATH, ...)` 在类定义阶段执行；`models/best_model.pth` 不存在时，进程会在 GUI 出现前报错。缺少 `assets/welcome.jpg` 或 `assets/zhifu2.png` 只会留下空白标签。`src/gui_class.py` 还会在 `setupUi` 中设置 `/home/nano/fruits/welcome.jpg`，这个路径在新机器上并不存在。
7. **没有自动化测试或 CI。** 验证方式是手动的：接上摄像头和 Arduino 启动 GUI，放上水果，检查屏幕和 `result.txt`。判稳逻辑、串口解析和价格计算都没有单元测试。

后续工作：把串口解析改成带长度前缀和校验和的帧协议；用队列保护重量窗口；恢复训练时的归一化；解冻 `layer4` 并记录留出集混淆矩阵；为判稳、解析和计价补测试；增加端口与摄像头的配置文件；权重缺失时弹出明确错误；把 `video_display.py` 接到匹配的 `.ui`，或直接删除。

## 13. 许可证

MIT License，Copyright (c) 2025 MMiter。见 [LICENSE](LICENSE)。

本仓库的 MIT 许可覆盖其源代码。模型权重、训练数据集和两张界面图片不包含在仓库中；再分发前请核对其原始条款。PyTorch、torchvision、OpenCV、PyQt5 与 pyserial 仍遵循各自的许可证。
