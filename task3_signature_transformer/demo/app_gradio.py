"""Gradio Demo：通用中文姓名识别（单字检测 + ViT 单字分类）。

启动：
    python demo/app_gradio.py
    python demo/app_gradio.py --checkpoint outputs/run_casia_vit/best.pt
    python demo/app_gradio.py --share  # 临时公网链接

流程：上传姓名图 -> 自动切分单字 -> 3,755 个 CASIA 常用字 ViT 分类
-> 字频先验整名解码。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gradio as gr

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.models.name_recognizer import load_char_checkpoint, recognize_name as predict_name  # noqa: E402
from src.utils.config import pick_device, setup_console  # noqa: E402

NAME_CKPT = "outputs/run_casia_vit/best.pt"
FREQ_PATH = ROOT / "data/char_freq_3755.json"
NAME_STATE = {"model": None, "chars": None, "freq": None, "device": None}
DEVICE_NAME = "auto"


def _to_pil(image):
    if image is None or not isinstance(image, Image.Image):
        return image
    if image.mode == "RGBA":
        bg = Image.new("RGB", image.size, (255, 255, 255))
        bg.paste(image, mask=image.split()[-1])
        return bg
    return image.convert("RGB") if image.mode != "RGB" else image


def load_name_model(checkpoint: str) -> str:
    ckpt = Path(checkpoint)
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    if not ckpt.exists():
        return f"未找到通用单字模型：{ckpt}"
    try:
        device = pick_device(DEVICE_NAME)
        model, chars, payload = load_char_checkpoint(str(ckpt), str(device))
    except Exception as exc:
        return f"加载失败：{exc}"
    freq = NAME_STATE.get("freq")
    if not freq:
        if FREQ_PATH.exists():
            freq = json.loads(FREQ_PATH.read_text(encoding="utf-8"))
        else:
            freq = {}
    NAME_STATE.update(model=model, chars=chars, freq=freq, device=device)
    prior_txt = f"字频先验 {len(freq)} 字" if freq else "未加载字频先验"
    return f"通用单字模型已加载：{ckpt.name}（ViT，{len(chars)} 类，{device}）；{prior_txt}"


@torch.no_grad()
def recognize_name_ui(image, count_choice, prior_weight):
    image = _to_pil(image)
    if image is None:
        return "", "", "请先上传姓名图片。", []
    if NAME_STATE["model"] is None:
        return "", "", "通用单字模型未加载，请先点击“加载通用模型”。", []
    k = None if count_choice in (None, "自动") else int(count_choice)
    try:
        pred = predict_name(
            image, NAME_STATE["model"], NAME_STATE["chars"], NAME_STATE["freq"],
            num_chars=k, prior_weight=float(prior_weight),
        )
    except Exception as exc:
        return "", "", f"识别失败：{exc}", []
    if not pred.chars:
        return "", "", "未检测到字符。请确认图片中有清晰、分开的姓名，且字间留有少量空隙。", []
    lines = [
        f"自动估计字数={pred.segmentation.estimated_chars}；实际切分数={len(pred.chars)}；"
        f"字频先验权重={pred.prior_weight:.2f}",
        f"无人为先验的 Top1 串：{pred.raw_text}",
        "",
    ]
    for i, p in enumerate(pred.chars, 1):
        top5 = "，".join(f"{c} {v:.1%}" for c, v in p.topk[:5])
        lines.append(
            f"第 {i} 字：模型 Top1={p.raw_char}（{p.raw_prob:.1%}）→ 先验后={p.chosen_char}"
            f"（字频 {p.freq:.2f}）"
        )
        lines.append(f"  Top5：{top5}")
    return pred.text, pred.raw_text, "\n".join(lines), [c for c in pred.segmentation.chars]


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="通用中文姓名识别 Demo") as demo:
        gr.Markdown(
            "# 通用中文姓名识别 Demo\n"
            "**单字检测 + ViT 单字分类**：整图切分 → 3,755 个 CASIA 常用字分类 → 字频先验整名解码。\n\n"
            "上传姓名图片。字间有空隙时直接切分；"
            "空隙较小时，系统会用单字分类置信度重新选择切点，尽量把每个字完整切开。\n\n"
            "> 建议上传清晰、正对、字间略有空隙的姓名图片；连笔严重、字符完全粘连时仍可能识别失败。\n\n"
            "> 隐私提示：演示可使用化名/笔名图片，无需使用真实签名。"
        )
        with gr.Row():
            with gr.Column(scale=1):
                name_ckpt_box = gr.Textbox(value=NAME_CKPT, label="通用模型路径（.pt）")
                name_load_btn = gr.Button("加载通用模型")
                name_status = gr.Markdown("尚未加载通用模型")
                name_count = gr.Dropdown(choices=["自动", "1", "2", "3", "4", "5", "6"],
                                         value="自动", label="字数（自动或手动指定）")
                name_prior = gr.Slider(0, 2, value=1.0, step=0.1,
                                       label="字频先验权重（0=不使用）")
            with gr.Column(scale=2):
                name_upload = gr.Image(label="姓名图片", type="pil", height=380)
                name_up_btn = gr.Button("切分并识别", variant="primary")
                name_text = gr.Textbox(label="识别结果（先验后）", interactive=False)
                name_raw = gr.Textbox(label="原始 Top1 串（不使用先验）", interactive=False)
                name_detail = gr.Textbox(label="逐字 Top5 与先验", interactive=False, lines=8)
                name_gallery = gr.Gallery(label="切分出的单字", columns=4, height=200)
                gr.Examples(
                    examples=[
                        [str(ROOT / "demo/examples/li_tianshun_full.jpg"), "自动", 1.0],
                        [str(ROOT / "demo/examples/li_tianshun_crop.jpg"), "自动", 1.0],
                        [str(ROOT / "demo/examples/wang_changling.jpg"), "自动", 1.0],
                    ],
                    inputs=[name_upload, name_count, name_prior],
                    outputs=[name_text, name_raw, name_detail, name_gallery],
                    fn=recognize_name_ui,
                    cache_examples=False,
                    run_on_click=True,
                    example_labels=["李天顺（原图）", "李天顺（裁剪）", "王昌龄（新样本）"],
                    label="示例：通用姓名识别",
                )
        name_load_btn.click(load_name_model, inputs=[name_ckpt_box], outputs=[name_status])
        name_up_btn.click(recognize_name_ui,
                          inputs=[name_upload, name_count, name_prior],
                          outputs=[name_text, name_raw, name_detail, name_gallery])
        demo.load(load_name_model, inputs=[name_ckpt_box], outputs=[name_status])
    return demo


def main() -> None:
    setup_console()
    global DEVICE_NAME, NAME_CKPT
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=NAME_CKPT)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    DEVICE_NAME = args.device
    NAME_CKPT = args.checkpoint

    print(load_name_model(args.checkpoint))
    build_ui().queue().launch(server_name="127.0.0.1", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
