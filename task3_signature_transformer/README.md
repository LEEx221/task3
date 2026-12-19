# 通用中文姓名识别（ViT + Transformer）

输入一张手写中文姓名图，自动检测文字行、切分单字，用 CASIA-HWDB1.1 训练的 3,755 类纯 ViT 单字分类器逐字识别，再用通用字频先验合成整名。

```text
姓名图片 → 行检测/单字切分 → ViT 单字分类（3,755 类）
        → 每字 Top-10 + 字频先验 → 整名结果
```

## 结果

| 模型 / 样例 | 指标 | 结果 |
|---|---|---|
| ViT 学生（最终） | CASIA 测试 Top-1 / Top-5 | 90.70% / 98.29% |
| ResNet18 教师（仅训练期） | CASIA 测试 Top-1 / Top-5 | 94.90% / 98.99% |
| 李天顺 | 原始 Top-1 → 先验后 | 李灭顺 → 李天顺 |
| 王昌龄 | 自动字数 → 输出 | 2 → 3 字，王昌龄 |

最终 ViT 参数量 5,721,771；测试集为 60 位未见书写人、223,991 张单字。详细表格见 `results/performance.csv`、`results/sample_cases.csv`，全部可视化图见 `results/README.md` 和最终报告第 6 章。**单字指标不是整名准确率。**

## 目录

```text
task3_signature_transformer/
├── 大作业报告.docx          # 最终报告
├── 大作业报告.pdf           # 最终报告
├── README.md
├── requirements.txt
├── data/
│   ├── casia_gnt/            # CASIA 预处理后的 train1 / test（64×64）
│   ├── external/casia_gnt/   # CASIA 原始 GNT zip（TrainPart1 / Test）
│   └── char_freq_3755.json   # 运行时字频表
├── demo/
│   ├── app_gradio.py         # 单页 Demo，只支持上传图片
│   └── examples/             # 李天顺、王昌龄报告样例
├── docs/
│   └── 通用姓名识别_单字检测.md
├── outputs/
│   ├── run_casia_vit/        # ★ 最终 ViT
│   ├── run_casia_vit_kd/     # 保留的唯一中间 checkpoint（3 轮蒸馏）
│   └── run_casia_char/       # 蒸馏教师 ResNet18
├── results/                  # 性能表、训练/测试曲线、类别/混淆/置信度、样例图
├── scripts/                  # 推理、评估、训练、结果图、下载/预处理、字频
└── src/                      # 最小推理代码
```

## 快速开始

```bash
python -m pip install -r requirements.txt

# 命令行整名推理
python scripts/predict_name.py --image demo/examples/li_tianshun_full.jpg
python scripts/predict_name.py --image demo/examples/wang_changling.jpg

# 网页 Demo（只有上传图片入口）
python demo/app_gradio.py
```

默认模型：`outputs/run_casia_vit/best.pt`。Demo 启动后访问 http://127.0.0.1:7860 。

## 复现训练

CASIA 训练数据（`data/casia_gnt/train1`、`data/casia_gnt/test`）和原始 zip 都保留。

```bash
# CASIA 预处理（如需从原始 zip 重做）
python scripts/preprocess_casia.py --zip data/external/casia_gnt/Gnt1.1TrainPart1.zip --out data/casia_gnt/train1
python scripts/preprocess_casia.py --zip data/external/casia_gnt/Gnt1.1Test.zip --out data/casia_gnt/test

# 教师
python scripts/train_casia_char.py --data data/casia_gnt/train1 --epochs 10 \
  --batch 256 --lr 1e-3 --max-test 60000 --out outputs/run_casia_char

# 最终 ViT：CE 热身 -> 3 轮蒸馏 -> 2 轮全增强
python scripts/train_casia_vit.py --data data/casia_gnt/train1 --epochs 1 --out outputs/run_casia_vit_ce
python scripts/train_casia_vit.py --data data/casia_gnt/train1 --resume outputs/run_casia_vit_ce/best.pt \
  --teacher outputs/run_casia_char/best.pt --kd-weight 0.5 --kd-temp 2.0 --epochs 3 --out outputs/run_casia_vit_kd
python scripts/train_casia_vit.py --data data/casia_gnt/train1 --resume outputs/run_casia_vit_kd/best.pt \
  --teacher outputs/run_casia_char/best.pt --kd-weight 0.5 --kd-temp 2.0 --epochs 2 --aug full \
  --out outputs/run_casia_vit

# 评估与推理
python scripts/eval_casia_char.py --checkpoint outputs/run_casia_vit/best.pt
python scripts/predict_name.py --image demo/examples/li_tianshun_full.jpg
```

`run_casia_vit_ce` 是 CE 热身临时目录，完成后可删除；最终只保留 `run_casia_vit`、`run_casia_vit_kd` 和 `run_casia_char`。

> 如果 torchvision 无法下载 ResNet18 的 ImageNet 预训练权重，可把 `TORCH_HOME` 指向本机已有的 torch 缓存后重试；不影响最终模型和推理。

## 模型与训练

- ViT：64×64 灰度，patch 8×8，d_model=256，4 头，6 层 Transformer Encoder，FFN 1024，平均池化。
- 训练：1 轮交叉熵 + 3 轮蒸馏 + 2 轮全增强；AdamW，batch 256，lr 5e-4，weight decay 0.05，label smoothing 0.1。
- 教师：CASIA ResNet18 单字分类器，Top-1 94.9%；只在训练阶段使用。
- 切分：背景归一化、行投影、列投影最大间隔；异常时用 ViT 置信度动态规划选切点，并尝试 k+1 自动字数。
- 解码：每字 Top-10 + `score = log(p) + w·zipf_frequency(char, zh)`，默认 `w=1.0`。

## 适用范围

当前词表是 GB2312 一级 3,755 字；对工整、字间有少量空隙的姓名较稳定。连笔严重、字符完全粘连或词表外生僻字仍会失败；这不是任意连笔签名模型。最终报告第 6、8 章有详细局限说明。

## 报告与结果

- 最终报告：`大作业报告.docx` / `大作业报告.pdf`
- 性能表：`results/performance.csv`
- 样例表：`results/sample_cases.csv`
- 可视化汇总：`results/README.md`；生成脚本：`scripts/make_result_figures.py`
- 方案说明：`docs/通用姓名识别_单字检测.md`
