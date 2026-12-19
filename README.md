# 通用中文姓名识别（ViT + Transformer）

> 公开镜像说明：CASIA-HWDB1.1 训练数据约 7.9 GB，未上传到 GitHub；课程报告文件不在公开仓库中。
> 本仓库包含源码、实验结果图、Demo 示例；较大的模型权重和 Demo 视频放在 Releases 中。

项目代码位于 [`task3_signature_transformer/`](task3_signature_transformer/)。

## 结果

| 模型 | CASIA Test Top-1 | CASIA Test Top-5 |
|---|---:|---:|
| 最终 ViT（3,755 类） | 90.70% | 98.29% |
| ResNet18 教师 | 94.90% | 98.99% |

用户样例：李天顺（原始 Top-1 李灭顺 → 先验 李天顺）；王昌龄（自动 2 字 → 校验 3 字）。

![训练过程](task3_signature_transformer/results/training_epochs.png)
![训练集/测试集](task3_signature_transformer/results/final_train_test_accuracy.png)

## 模型与 Demo 视频

模型权重和演示视频体积较大，放在 [Releases](https://github.com/LEEx221/task3/releases) 中：

- `run_casia_vit_best.pt` → `task3_signature_transformer/outputs/run_casia_vit/best.pt`
- `run_casia_vit_kd_best.pt` → `task3_signature_transformer/outputs/run_casia_vit_kd/best.pt`
- `run_casia_char_best.pt` → `task3_signature_transformer/outputs/run_casia_char/best.pt`
- `demo_video.mp4` → 演示视频

## 快速开始

```bash
cd task3_signature_transformer
python -m pip install -r requirements.txt

python scripts/predict_name.py --image demo/examples/li_tianshun_full.jpg
python demo/app_gradio.py
```

默认模型路径为 `task3_signature_transformer/outputs/run_casia_vit/best.pt`。

## 说明

- 词表为 GB2312 一级 3,755 个常用字；对工整、字间有少量空隙的姓名有效。
- 连笔严重、字符完全粘连或词表外生僻字仍会失败。
- 训练数据不随仓库分发；可使用 `scripts/download_casia_parallel.py` 和 `scripts/preprocess_casia.py` 获取。
- 详细结果和图像说明见 `task3_signature_transformer/results/README.md`。
