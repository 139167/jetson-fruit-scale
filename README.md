# Jetson Fruit Scale

[**English**](README.md) | [简体中文](README.zh-CN.md)

**Jetson Nano smart fruit scale**
USB camera + frozen ResNet18 classification, HX711 load cell, PyQt5 full-screen checkout

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.5%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Jetson Nano](https://img.shields.io/badge/Jetson-Nano-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/embedded/jetson-nano)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Project type**: Jetson Nano edge-vision engineering prototype (fruit weighing and pricing)
>
> **Author**: MMiter (see [LICENSE](LICENSE))
>
> **Hardware**: NVIDIA Jetson Nano / USB camera / HX711 + 5 kg load cell / Arduino / touchscreen
>
> **Model**: torchvision ResNet18, frozen backbone, 10-class linear head, 192×192 input

This repository is a single-machine prototype of a self-service fruit scale. A USB camera frame is classified by a ResNet18 whose backbone is frozen and whose final fully connected layer is retrained for ten fruit classes; an Arduino reads an HX711 5 kg load cell and streams grams over a serial line; a PyQt5 window runs full screen, combines class, weight, unit price and total, shows a static payment QR and appends each completed transaction to `result.txt`. The trained weights and the two UI images are not distributed with the repository: [models/README.md](models/README.md) and [assets/README.md](assets/README.md) describe what to supply.

---

## Table of contents

- [1. Background and goals](#1-background-and-goals)
- [2. Design overview](#2-design-overview)
- [3. Verified behaviour and parameters](#3-verified-behaviour-and-parameters)
- [4. Repository layout](#4-repository-layout)
- [5. Code structure](#5-code-structure)
- [6. Interfaces and configuration](#6-interfaces-and-configuration)
- [7. Quick start](#7-quick-start)
- [8. Reproducing and using the system](#8-reproducing-and-using-the-system)
- [9. Code-documentation mapping](#9-code-documentation-mapping)
- [10. Hardware and deployment](#10-hardware-and-deployment)
- [11. Security and credential handling](#11-security-and-credential-handling)
- [12. Limitations and future work](#12-limitations-and-future-work)
- [13. License](#13-license)

---

## 1. Background and goals

At a fruit stall the cashier has to recognise the produce, weigh it, look up the unit price and compute the total. Each step is a chance for a wrong keypress or a queue. This project puts those steps on one Jetson Nano with a camera, a load cell and a touchscreen.

The design targets three concrete questions:

1. Can a ResNet18 with a frozen backbone and a ten-class linear head run on the Jetson Nano CPU fast enough to classify a single frame after the scale settles?
2. How should the scale decide that the fruit has been placed and is stable, so that classification runs once per weighing instead of on every frame?
3. Can class, weight and a price table be turned into a visible total and an append-only transaction record without a network connection?

The scope is a prototype, not a certified scale: there is no payment integration, no calibration UI and no accuracy benchmark in the repository.

## 2. Design overview

| Component | Design |
|---|---|
| Classification | `torchvision.models.resnet18(pretrained=True)`; every backbone parameter frozen; `fc` replaced by `nn.Linear(512, 10)`; 192×192 RGB input; CPU inference |
| Weight acquisition | HX711 24-bit ADC with a 5 kg load cell; Arduino pins D2 (SCK) and D3 (DT); 9600 baud; one gram reading every 250 ms |
| Stability gate | Six-sample sliding window (`weight = [0] * 6`); trigger when `max - min <= 2 g`, the latest value is `> 10 g`, and `abs(latest - last_settled) > 2 g` |
| Confidence gate | Softmax maximum `>= 0.5`; otherwise index `-1`, which maps to the trailing `error` class |
| Pricing | `price` dict in `src/main.py` in yuan per kilogram; `total = price * grams / 1000`, displayed to one decimal |
| GUI | PyQt5 `QWidget` with six labels, full screen; two `QThread`s emit Qt signals into the GUI thread |
| Transaction log | Append one line per successful weighing to `result.txt` in the repository root |
| Paths | Repository root derived from `__file__`; `FRUIT_MODEL` overrides the weight path; assets are read from `assets/` |

`Thread` owns the camera and performs inference; `Thread2` owns the serial port. The only shared mutable state is the module-level `weight` list and the `weight_now` scalar. The camera thread fires a classification when the window is stable; the GUI thread updates the window from the `setWeight` slot. There is no lock; see [section 12](#12-limitations-and-future-work).

## 3. Verified behaviour and parameters

No benchmark was run for this README. The pretrained weights are not in the repository, and no accuracy, latency or throughput result is recorded in the code or notebooks. The table lists behaviour that can be checked directly in the source.

| Item | Value | Source |
|---|---|---|
| Model and input | ResNet18, ImageNet pretrained, 10-class head, 192×192 RGB | `notebooks/train_prog.ipynb`; `src/main.py` |
| Training | Frozen backbone, only `fc` optimised; 20 epochs, Adam, lr 0.001, batch 4, cross-entropy | `notebooks/train_prog.ipynb` |
| Classes and prices | 10 fruits plus `error`; 10 fruit prices, `error` = 0 | `src/main.py` |
| Stability gate | 6 samples; max − min ≤ 2 g; latest > 10 g; delta from last settled > 2 g | `src/main.py` |
| Confidence threshold | 0.5 | `src/main.py` |
| Serial link | `/dev/ttyTHS1`, 9600 baud, 1 s timeout | `src/main.py` |
| Arduino output | Grams every 250 ms | `arduino/HX711_5Kg.ino` |
| Weight file | Whole `torch.nn.Module`, about 43 MB | `models/README.md` |
| Inference device | CPU | `src/main.py` |

## 4. Repository layout

```
jetson-fruit-scale/
├── README.md / README.zh-CN.md      English and Chinese documentation
├── LICENSE                          MIT
├── requirements.txt                 Runtime and training dependencies
├── .gitattributes / .gitignore      Linguist rules; ignored weights, data, result.txt
├── arduino/                         HX711.h, HX711.cpp, HX711_5Kg.ino
├── assets/README.md                 Placeholder for welcome.jpg and zhifu2.png
├── docs/iterations/                 4.py, 5.py, 6.py, 7.py; historical versions
├── models/README.md                 Placeholder for best_model.pth (~43 MB)
├── notebooks/                       train_prog.ipynb, Final.ipynb
├── src/                             main.py, gui_class.py, main_window.py, video_display.py
└── ui/                              gui_class.ui, untitled.ui, untitled_generated.py
```

`result.txt` is created at run time in the repository root and is gitignored. Caches, virtual environments and downloaded datasets are untracked and absent from a fresh clone.

## 5. Code structure

### 5.1 Layers

| Layer | Files | Responsibility |
|---|---|---|
| Application | `src/main.py` | Path resolution, camera and serial threads, stability and confidence gates, price lookup, GUI slots, transaction log |
| UI forms | `src/gui_class.py`, `src/main_window.py`, `ui/` | Qt Designer sources and `pyuic5` output; `gui_class.py` is the form used by `main.py` |
| Video component | `src/video_display.py` | Standalone camera/file/RTSP viewer; not imported by `main.py` |
| Training | `notebooks/` | Transfer-learning run and an earlier monolithic snapshot |
| Firmware | `arduino/` | HX711 bit-bang read, tare, 250 ms serial output |
| Archives | `docs/iterations/` | Development snapshots 4–7; not imported at run time |
| Placeholders | `models/README.md`, `assets/README.md` | Instructions for the weights and images that are not shipped |

### 5.2 Data flow

```mermaid
flowchart LR
    CAM[USB camera<br/>VideoCapture 0] --> FRAME[RGB frame]
    SER[Arduino + HX711<br/>9600 baud] --> WT[Thread2<br/>parse grams]
    WT --> WIN[setWeight<br/>6-sample window]
    WIN --> GATE{stable?<br/>range ≤ 2 g<br/>last > 10 g<br/>delta > 2 g}
    GATE -- no --> FRAME
    GATE -- yes --> PRE[resize 192x192<br/>to tensor]
    PRE --> NET[ResNet18<br/>frozen backbone<br/>10-class fc]
    NET --> SOFT[softmax] --> CONF{max ≥ 0.5}
    CONF -- yes --> CLS[class index]
    CONF -- no --> ERR[error index -1]
    CLS --> BUY[price lookup<br/>total = price x g / 1000]
    ERR --> BUY
    BUY --> UI[PyQt5 state 1 or 2]
    UI --> TXT[result.txt]
    WIN --> ZERO{weight 0?}
    ZERO -- yes --> WAIT[state 0<br/>welcome.jpg]
```

### 5.3 Core modules

| File | Description |
|---|---|
| `src/main.py` | Defines `ROOT`, `MODEL_PATH`, `ASSETS_DIR` and `RESULT_FILE`; loads the whole model; `Thread` grabs frames, checks the six-sample window, resizes to 192×192, runs `predict_image` and emits class/state; `Thread2` parses the serial line; `GUI` builds `Ui_Form`, connects signals, calls `showFullScreen()` and writes `result.txt` |
| `src/gui_class.py` | Generated from `ui/gui_class.ui`; defines `Ui_Form` with `label` through `label_6`; `setupUi` also sets a legacy absolute pixmap path that the application later replaces |
| `src/main_window.py` | Generated from a `MainWindow.ui` that is not in the repository; not imported by any entry point |
| `src/video_display.py` | `Display` class for camera, file and RTSP playback; expects `radioButtonCam`, `radioButtonFile`, `Open`, `Close` and `DispalyLabel`; the RTSP URL comes from `FRUIT_SCALE_RTSP_URL` |
| `arduino/HX711_5Kg.ino` | `setup()` starts serial at 9600, waits 3 s and tares; `loop()` prints grams every 250 ms |
| `arduino/HX711.cpp`, `arduino/HX711.h` | Pin macros `HX711_SCK 2` and `HX711_DT 3`; 24-bit read at gain 128; `GapValue 430` conversion to grams |
| `notebooks/train_prog.ipynb` | `ImageFolder` over `fruit/train` and `fruit/test`; freezes ResNet18; trains `fc` for 20 epochs; saves the whole model to `./fruit_model.pth` |
| `notebooks/Final.ipynb` | Earlier single-cell copy of the application with hard-coded Windows and Linux paths; kept as a record, not the current entry point |
| `docs/iterations/4.py` … `7.py` | Pre-`src/` versions: 4–6 use Keras; 7 is an early PyTorch/CUDA variant; none are imported |

## 6. Interfaces and configuration

### 6.1 Runtime configuration

| Variable | Default | Read by | Effect |
|---|---|---|---|
| `FRUIT_MODEL` | `<repo>/models/best_model.pth` | `src/main.py` | Path to the whole-model weight file |
| `FRUIT_SCALE_RTSP_URL` | `""` | `src/video_display.py` | RTSP URL for the standalone viewer |

```bash
export FRUIT_MODEL=/opt/fruit-scale/best_model.pth
export FRUIT_SCALE_RTSP_URL="rtsp://<user>:<password>@<camera-ip>:554/h264/ch1/main/av_stream"
```

`FRUIT_MODEL` is read at import time. The default is `<repo>/models/best_model.pth`; a relative value is resolved against the current working directory. The file must contain a complete pickled module, because `src/main.py` calls `torch.load` directly rather than loading a `state_dict`.

`FRUIT_SCALE_RTSP_URL` is read only by `src/video_display.py` when the camera radio button is selected. The default is the empty string: with the variable unset, `cv2.VideoCapture("")` does not open a stream, the display loop exits immediately and the label stays empty. There is no fallback to camera index 0 in that branch. The repository intentionally contains no camera credentials; the URL, including any user name and password, is supplied by the environment at run time. The main application (`src/main.py`) does not import `video_display`; it opens the local camera directly with `cv2.VideoCapture(0)`.

### 6.2 Serial protocol

| Parameter | Value |
|---|---|
| Device | `/dev/ttyTHS1` |
| Baud rate | 9600 |
| Frame format | pyserial default 8-N-1 |
| Read timeout | 1 s |
| Arduino output period | 250 ms |
| Host parser | `line[:-3]`, reject bytes containing space, `g`, CR or LF, then `int()` |
| Reconnect | On exception, sleep 0.5 s and reopen the port |

```text
# emitted by arduino/HX711_5Kg.ino
1234\r\n

# what src/main.py line[:-3] expects (a 3-byte trailer)
1234g\r\n
```

With the bundled sketch the host removes the last digit as well as CR/LF; [section 12](#12-limitations-and-future-work) explains the consequence.

### 6.3 Model input and class map

| Index | Class | Price (yuan/kg) |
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

- The index order must match `ImageFolder`'s alphabetical directory order, because the notebook trains with `ImageFolder` and `GUI.resultshow` indexes the `variety` list with the model's output index.
- `classes` duplicates the ten fruit names but is not referenced at run time; `variety` (with the trailing `error`) is the list the application indexes.
- Inference pipeline: `Image.fromarray(rgbImage)` → `resize((192, 192))` → `transforms.functional.to_tensor` (scales to `[0, 1]`). The mean/std normalisation used in training is commented out in `src/main.py`; see [section 12](#12-limitations-and-future-work).
- Total price: `fruit_price * weight_now / 1000`, formatted with `%.1f`. A confidence below 0.5 emits index `-1`, which selects `error` and GUI state 2.

### 6.4 GUI states and assets

| State | Trigger | Status text | Image | Side effect |
|---:|---|---|---|---|
| 0 | `weight[-1] == 0` | 等待检测 / 请放入果蔬 | `assets/welcome.jpg` | Resets `weight_now = 0` and clears the quote to `无 / 0.00 / 0.0` |
| 1 | class confidence `>= 0.5` | 检测完成 / 请支付 X 元 | `assets/zhifu2.png` | Appends one line to `result.txt` |
| 2 | class confidence `< 0.5` | 检测失败 / 当前放置物品不是果蔬 / 请重新放置 | `assets/welcome.jpg` | No log line |

```text
2026年12月12日 15:16:17 apple 8.00  1200 g 9.6
```

The timestamp is built from `QDateTime.toString()` and is therefore locale-dependent; the fields after the class are the unit price, the weight in grams and the total in yuan. The two images are loaded from `assets/` and scaled to 400×400; [assets/README.md](assets/README.md) recommends preparing images of about that size. Missing images produce empty labels but do not stop classification or pricing.

## 7. Quick start

Prerequisites: a Jetson Nano or another Linux host with Python 3 and a display; PyTorch and torchvision (on a Jetson, install the NVIDIA wheel matching JetPack rather than a generic `pip install torch`); a USB camera at `/dev/video0`; an Arduino with the HX711 sketch and a 5 kg load cell; `models/best_model.pth` and the two images in `assets/`.

```bash
cd jetson-fruit-scale
pip install -r requirements.txt
python3 -c "import torch, torchvision, cv2, serial, PyQt5; print('imports ok')"
```

> **Not included**: `models/best_model.pth` (about 43 MB) and `assets/welcome.jpg` / `assets/zhifu2.png`. Download the weight file from [Releases](https://github.com/139167/jetson-fruit-scale/releases) into `models/` and read [models/README.md](models/README.md); prepare the two images as described in [assets/README.md](assets/README.md). The application loads the weights at class-definition time, so it exits with an error before opening the window when the file is missing. The images only affect the displayed panels; without them those panels are blank.

1. Open `arduino/HX711_5Kg.ino` in the Arduino IDE, select the board and upload it. On boot it waits 3 s, tares the load cell and then prints grams every 250 ms at 9600 baud.
2. Start the application from the `src/` directory so that `gui_class` is importable:

```bash
cd src
python3 main.py
```

The serial port is fixed at `/dev/ttyTHS1` in `Thread2.run`; change that line if the board exposes the Arduino as another device such as `/dev/ttyACM0`. The window calls `showFullScreen()` and has no windowed fallback.

## 8. Reproducing and using the system

| Task | Command | Output |
|---|---|---|
| Install dependencies | `pip install -r requirements.txt` | Python environment with PyTorch, OpenCV, pyserial and PyQt5 |
| Import smoke test | `python3 -c "import torch, torchvision, cv2, serial, PyQt5; print('imports ok')"` | `imports ok` |
| Train a model | `jupyter notebook notebooks/train_prog.ipynb` | `fruit_model.pth` in the notebook working directory |
| Run the scale | `cd src && python3 main.py` | Full-screen GUI; appends `result.txt` on each successful weighing |
| Use alternate weights | `cd src && FRUIT_MODEL=/path/to/best_model.pth python3 main.py` | Application running with the specified weight file |
| Flash the firmware | Arduino IDE, `arduino/HX711_5Kg.ino` | 9600 baud gram stream |

The training notebook expects `./fruit/train/<class>/*.jpg` and `./fruit/test/<class>/*.jpg`, with one directory per class. The dataset is not in the repository. The notebook writes `fruit_model.pth` as a complete model; the application expects `models/best_model.pth`, so copy or rename the file and keep the class directory order unchanged. [models/README.md](models/README.md) documents the alternative weight files that may be published with the release. `requirements.txt` does not include Jupyter; install it separately if the notebook is not already runnable.

## 9. Code-documentation mapping

| Claim / document | Code | Status |
|---|---|---|
| 10-class ResNet18 transfer learning, frozen backbone | `notebooks/train_prog.ipynb`: `resnet18(pretrained=True)`, `requires_grad = False`, `fc = nn.Linear(in_f, 10)` | ✅ |
| 192×192 input, CPU inference | Notebook `Resize((192, 192))`; `src/main.py` `img.resize((192, 192))`, `device = torch.device('cpu')` | ✅ |
| Weight-stability trigger and confidence threshold | `src/main.py` `Thread.run` condition and `if max(preds) >= 0.5` | ✅ |
| Price table and total | `src/main.py` `price`, `GUI.resultshow` | ✅ |
| Serial at 9600 on `/dev/ttyTHS1` | `src/main.py` `Thread2.run`; `arduino/HX711_5Kg.ino` | ✅ |
| Model path override | `FRUIT_MODEL` in `src/main.py` | ✅ |
| RTSP URL from the environment | `src/video_display.py` `Display.Open` | ⚠️ Implemented, but the module is not imported by `main.py` and the shipped `.ui` files lack its widget names |
| Missing weights and images | `torch.load` at class definition; `QPixmap(str(ASSETS_DIR / ...))` | ⚠️ Missing weights abort startup; missing images only leave blank labels |
| Training notebook produces the deployed weight file | Notebook saves `./fruit_model.pth`; `src/main.py` loads `models/best_model.pth` | ⚠️ Manual copy or rename step |
| Firmware matches the host parser | `arduino/HX711_5Kg.ino` prints `<number>\r\n`; `src/main.py` slices `line[:-3]` | ⚠️ Mismatch; the last digit is dropped |
| Keras `predict()` helper | `src/main.py` `predict()` with commented imports | ⚠️ Dead code; raises `NameError` if called |
| `src/main_window.py` | Generated from an absent `MainWindow.ui`; not imported | ⚠️ Leftover |

## 10. Hardware and deployment

| Item | Value | Source |
|---|---|---|
| Compute and display | Jetson Nano, CPU inference; full-screen Qt form, 1450×691 design size | `src/main.py`; `src/gui_class.py` |
| Camera | USB camera at index 0; the CSI import is commented out; preview scaled to 640×480 | `src/main.py` |
| Load cell and ADC | 5 kg load cell; HX711 24-bit, gain 128 | `arduino/HX711.cpp`, `arduino/HX711_5Kg.ino` |
| Arduino pins | SCK = D2, DT = D3 | `arduino/HX711.h` |
| Calibration | `GapValue = 430` raw counts per gram | `arduino/HX711.cpp` |
| Arduino serial | 9600 baud, 250 ms period, tare 3 s after boot | `arduino/HX711_5Kg.ino` |
| Host serial | `/dev/ttyTHS1`, 9600 baud, 1 s timeout | `src/main.py` |

Only the two data pins are defined in the firmware; supply and ground wiring depends on the HX711 board and is not encoded in the repository. `GapValue` is specific to the load cell and board, so replacing either requires recalibration. `Get_Maopi()` tares once at boot: there is no drift compensation and no re-tare button. The serial device name is compiled into `Thread2.run`, and the UI always calls `showFullScreen()`; there is no windowed mode, systemd unit or autostart script.

## 11. Security and credential handling

- **No camera credentials in the repository.** `src/video_display.py` previously hard-coded an RTSP URL containing a camera user name and password. In this copy the URL comes from `FRUIT_SCALE_RTSP_URL`, and the example in [section 6.1](#61-runtime-configuration) uses placeholders only.
- **Unset means empty, not a default stream.** The fallback is `""`, so an unset or wrong URL produces a blank viewer instead of silently connecting to a built-in address. That is deliberate: there is no default credential-bearing URL to leak.
- **The environment is not a vault.** Environment variables are visible to processes of the same user and may be captured by shell history or a process supervisor. Inject the URL from a secret store or an untracked local file, and do not commit a real URL or password.
- **The RTSP path is optional.** `src/main.py` never reads `FRUIT_SCALE_RTSP_URL`; it opens `VideoCapture(0)`. The variable affects only the standalone viewer.
- **Transaction log.** `result.txt` is append-only plain text containing a timestamp, class, unit price, grams and total. It is gitignored and contains no customer identity.
- **Model loading is code execution.** `torch.load` on a complete module unpickles arbitrary Python objects. Only load a `best_model.pth` from a source you trust.
- **Serial input is trusted.** The host parses whatever the Arduino sends, with no checksum or authentication. Physical access to the UART can inject readings.

## 12. Limitations and future work

The following issues are visible in the current source and are not fixed in this copy.

1. **Dead Keras `predict()`.** `src/main.py` defines `predict()` using `image.img_to_array` and `preprocess_input`, but the `keras.preprocessing` and `keras.applications.inception_v3` imports are commented out. Calling it raises `NameError`; run time uses `predict_image()` instead.
2. **Serial parsing is tied to a three-byte trailer.** `Thread2.run` does `weight_ = line[:-3]` and rejects any line containing a space, `g`, CR or LF. The bundled `arduino/HX711_5Kg.ino` prints only `<number>\r\n`, so the last digit is discarded. Any change to the firmware format, or a checksum or multi-line message, breaks the parser. Use `line.strip()` plus a regex or a framed protocol.
3. **`weight` is shared without a lock.** The module-level six-element list is read in the camera thread (`Thread.run`) and mutated in the GUI thread (`GUI.setWeight`). `pop(0)` and `append()` are separate operations; GIL atomicity does not make the pair atomic. `weight_now` is written in the camera thread and read in the GUI thread without synchronisation. A `queue.Queue` or a mutex-protected snapshot would be safer.
4. **Fine-tuning is one linear layer.** The notebook freezes every backbone parameter and optimises only `fc` (512→10). This is cheap and sufficient for ten classes, but the features cannot adapt to a new camera, lighting or fruit set. Adding classes means a new head and retraining, and the repository records no held-out accuracy.
5. **Inference preprocessing differs from training.** Training normalises with mean/std 0.5 (`transforms.Normalize`), while `preprocess()` in `src/main.py` comments the subtraction and division out and feeds `[0, 1]` tensors. The model therefore sees a different input distribution at run time.
6. **Missing binaries are not handled gracefully.** `Thread.model = torch.load(MODEL_PATH, ...)` runs at class-definition time; if `models/best_model.pth` is absent the process raises before the GUI appears. Missing `assets/welcome.jpg` or `assets/zhifu2.png` only produce empty labels. `src/gui_class.py` also sets `/home/nano/fruits/welcome.jpg` during `setupUi`, a path that does not exist on a fresh machine.
7. **No automated tests or CI.** Verification is manual: start the GUI with a camera and an Arduino, place a fruit, and inspect the screen and `result.txt`. There is no unit test for the stability gate, the parser or the price calculation.

Future work: replace the serial parser with a framed, length-prefixed protocol and a checksum; protect the weight window with a queue; enable the training-time normalisation; unfreeze `layer4` and record a held-out confusion matrix; add tests for the gate, parser and pricing; add a configuration file for the port and camera; turn a missing weight file into a clear error dialog; and either wire `video_display.py` to a matching `.ui` or remove it.

## 13. License

MIT License, Copyright (c) 2025 MMiter. See [LICENSE](LICENSE).

The repository's MIT license covers its source code. The model weights, the training dataset and the two UI images are not included here; check their original terms before redistributing them. PyTorch, torchvision, OpenCV, PyQt5 and pyserial remain under their own licenses.
