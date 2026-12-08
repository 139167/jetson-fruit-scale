# 模型权重

本目录存放推理用的 PyTorch 权重 `best_model.pth`（约 43 MB）。

权重不随版本库分发，放在 **Releases** 里，需要时手动下载后放到这里：

```
models/
└── best_model.pth    ← 从 Releases 下载
```

## 说明

`best_model.pth` 是**整个模型对象**（不是 `state_dict`），所以加载方式是：

```python
import torch
model = torch.load("models/best_model.pth", map_location="cpu")
model.eval()
```

能在纯 CPU 上加载，无需先构造网络结构——这也是当初选择 `torch.save(model)` 而不是 `torch.save(model.state_dict())` 的原因：Jetson 上少一步网络定义，省事。

代价是权重文件和训练时的类定义强绑定。如果以后改了 `main.py` 里的网络结构（`ImageClassificationBase` / `Fruit360CnnModel`），旧权重就加载不了了。

## 其他权重

Release 里同时提供：

| 文件 | 说明 |
|---|---|
| `best_model.pth` | ResNet18 迁移学习版，`main.py` 默认使用（约 43 MB） |
| `fruit_model.pth` | 早期自建 CNN 的训练产物，效果较差，仅作对照 |
| `best_model_small.ckpt` | 某个中间版本的小模型（2.5 MB），来源待确认 |
