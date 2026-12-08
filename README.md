# Jetson Fruit Scale · 智能水果计价秤

Jetson Nano 上的自助水果称重计价系统：摄像头识别水果品类，电子秤读重量，按单价算出总价，全显示在一块触摸屏上。

```
摄像头 ──► ResNet18 识别品类 ─┐
                              ├──► 计价 ──► PyQt5 全屏界面
HX711 称重 ──► 串口读重量 ────┘
```

当年做这个是为了学校创客项目：水果摊称重 + 算钱全自动，还能留一份交易流水。

---

## 硬件

| 部件 | 型号 / 说明 |
|---|---|
| 主控 | NVIDIA Jetson Nano（跑推理，CPU 模式即可） |
| 摄像头 | USB 摄像头（代码里 `cv2.VideoCapture(0)`；也留了 CSI 版本的注释） |
| 称重 | HX711 + 5 kg 压力传感器，接 Arduino，串口 9600 波特率上报 |
| 显示 | 接在 Jetson 上的触摸屏，界面全屏运行 |

Arduino 端的代码在 `arduino/`，烧进去即可，它会持续往串口打印重量（单位 g）。

---

## 软件结构

```
src/
├── main.py            主程序：摄像头线程 + 串口线程 + 计价界面（314 行）
├── gui_class.py       由 ui/gui_class.ui 用 pyuic5 生成（不要手改）
├── main_window.py     另一个界面的生成代码
└── video_display.py   视频显示组件
ui/                    Qt Designer 源文件
notebooks/
├── train_prog.ipynb   迁移学习训练：ResNet18 冻结主干，只训最后的全连接层
└── Final.ipynb        识别效果验证
docs/iterations/       4.py ~ 7.py，开发过程中的中间版本
```

### 识别部分

用 `torchvision.models.resnet18(pretrained=True)`，冻结全部主干参数，把 `fc` 换成 `nn.Linear(512, 10)`，只训练这一层。输入 192×192，10 类水果：苹果、香蕉、葡萄、猕猴桃、芒果、橙子、梨、菠萝、石榴、西瓜。

### 称重与判稳

串口线程持续读重量，主线程维护一个长度 6 的滑动窗口。只有满足：

```
max(窗口) - min(窗口) <= 2g   且   当前重量 > 10g   且   与上次结算值相差 > 2g
```

才认为"放稳了"，触发一次识别。这个判稳逻辑是整个项目里最实用的部分——不然摄像头每帧都在识别，界面会疯。

### 计价

识别置信度 ≥ 0.5 才算数，否则提示"请重新放置"。单价表写在 `main.py` 末尾的 `price` 字典里。

---

## 运行

### 1. 装依赖

```bash
pip install -r requirements.txt
```

Jetson 上装 PyTorch 要去 NVIDIA 官方源下对应 JetPack 版本的 wheel，不要直接 `pip install torch`。

### 2. 放模型

模型权重不随仓库分发（43 MB，GitHub 单文件超 100 MB 会被拒）。从 [Releases](../../releases) 下载 `best_model.pth` 放到：

```
models/best_model.pth
```

也可以用环境变量指定别的位置：

```bash
export FRUIT_MODEL=/path/to/best_model.pth
```

### 3. 放界面素材

`assets/` 下需要两张图（原项目里的，未随仓库分发）：

- `welcome.jpg` —— 待机画面
- `zhifu2.png` —— 支付二维码

缺图时界面会显示空白，不影响识别和计价逻辑。

### 4. 启动

```bash
cd src
python main.py
```

需要接上 Arduino 串口。Jetson Nano 上是 `/dev/ttyTHS1`，其他机器改成自己的端口名（`main.py` 里 `serial.Serial(...)` 那行）。

---

## 训练自己的模型

```bash
# 数据集按 ImageFolder 结构放：fruit/train/<类别>/*.jpg、fruit/test/<类别>/*.jpg
jupyter notebook notebooks/train_prog.ipynb
```

用的是 Fruit-360 的子集（10 类，约 1460 张训练图）。数据集不随仓库分发，可以从 Kaggle 的 `fruits-360` 下载后挑这 10 类。

---

## 已知问题

- **`predict()` 函数是死代码**：里面用的 `image.img_to_array` / `preprocess_input` 是 Keras 的 API，对应的 import 已经注释掉，真调用会 `NameError`。实际推理走的是 `predict_image()`（纯 PyTorch）。
- **只训最后一层**：ResNet18 主干冻结，10 类小数据集够用，但换成更多品类时精度会掉得很快，届时要解冻后面的 block 做微调。
- **串口解析很脆**：靠 `line[:-3]` 砍掉末尾的 `g\r\n` 三个字符，随后还有一个 `while` 循环检查残留的 `' '`/`'g'`/`'\r'`/`'\n'`。换个 Arduino 输出格式就崩，应该用正则。
- **没有并发保护**：识别线程和称重线程共享 `weight` 列表，靠 GIL 侥幸没出事。

## 许可证

MIT
