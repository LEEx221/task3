# Results

本目录保存最终 ViT（3,755 类）的可视化结果和统计表。所有图由 `scripts/make_result_figures.py` 使用最终模型、CASIA 数据和保留的训练日志生成。

## 指标口径

- **训练集**：448,959 张，最终模型 Top-1 **94.51%**、Top-5 **99.47%**。
- **测试集**：CASIA-HWDB1.1 官方 Test，60 位未见书写人、223,991 张，最终模型 Top-1 **90.70%**、Top-5 **98.29%**。
- **教师**：CASIA ResNet18，Top-1 **94.90%**、Top-5 **98.99%**（只在训练期使用）。
- 本实验**没有单独验证集**；官方 Test 同时用于训练期间的监控和最终报告，因此逐 epoch 曲线标注为“验证/测试”，不是独立的 validation/test 两条曲线。
- 原训练日志只保存了每轮**训练损失**和官方 Test Top-1/Top-5，没有保存逐轮训练集准确率；因此没有伪造“训练集准确率随 epoch”曲线。训练集准确率在最终模型上补测，见 `final_train_test_accuracy.png`。
- CE 热身的 loss 没有落盘，`training_epochs.png` 的 loss 面板只画 KD/全增强阶段，并在图中注明。

## 图像

| 文件 | 内容 |
|---|---|
| `training_epochs.png` | 6 个训练阶段的验证/测试 Top-1、Top-5 与训练损失 |
| `final_train_test_accuracy.png` | 最终模型：训练集 vs 测试集 Top-1/Top-5 |
| `model_comparison.png` | 最终 ViT 学生 vs ResNet18 教师（CASIA Test） |
| `performance_table.png` | 最终性能汇总表（图像版） |
| `class_accuracy_distribution.png` | 3,755 个类别各自的 Top-1 分布 |
| `top_confusions.png` | 最常见的 20 个混淆对 |
| `confidence_distribution.png` | 预测正确/错误样本的 Top-1 置信度分布 |
| `writer_accuracy.png` | 60 位未见测试书写人的 Top-1 排序 |
| `user_cases.png` | 李天顺、王昌龄两个样例的切分与识别 |
| `segmentation_examples.png` | 自动切分红框示例 |

## 表格

| 文件 | 内容 |
|---|---|
| `performance.csv` | 最终性能表（训练集/测试集/教师） |
| `sample_cases.csv` | 两个用户样例结果 |
| `epoch_metrics.csv` | 6 个阶段的训练损失与验证/测试 Top-1/Top-5 |
| `class_accuracy.csv` | 每个类别在测试集上的支持数与 Top-1 |
| `confusions.csv` | 前 100 个混淆对 |

重新生成：

```bash
python scripts/make_result_figures.py
```

说明：`scripts/make_result_figures.py` 会重新在训练集和测试集上推理，约需几分钟；最终模型为 `outputs/run_casia_vit/best.pt`。
