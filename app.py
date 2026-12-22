"""Minimal upload-and-ask Gradio demo using the same inference code as evaluation."""

import os
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr
from PIL import Image

from traffic_vqa.model import QwenVideoQA, parse_choice
from traffic_vqa.video import extract_frames


@lru_cache(maxsize=1)
def get_model() -> QwenVideoQA:
    # 可用环境变量指定本地模型目录或开启 4-bit 量化，例如显存 8GB 时设 TRAFFIC_VQA_LOAD_IN_4BIT=1
    return QwenVideoQA(
        model_id=os.environ.get("TRAFFIC_VQA_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct"),
        load_in_4bit=os.environ.get("TRAFFIC_VQA_LOAD_IN_4BIT", "") == "1",
    )


def ask(video: str | None, question: str, choices: str, count: int, strategy: str):
    if not video or not Path(video).is_file():
        raise gr.Error("请先上传 mp4 视频")
    if not question.strip():
        raise gr.Error("请输入问题")
    options = [line.strip() for line in choices.splitlines() if line.strip()]
    if options and not 2 <= len(options) <= 4:
        raise gr.Error("选择题请逐行输入 2–4 个非空选项")
    if options:
        options += [""] * (4 - len(options))
    try:
        with TemporaryDirectory(prefix="trafficqa_demo_") as temp_dir:
            frames = extract_frames(Path(video), Path(temp_dir), int(count), strategy)
            response = get_model().answer(frames, question, options or None)
            index = parse_choice(response, options) if options else None
            frame_items = []
            for frame in frames:
                with Image.open(frame.path) as img:
                    frame_items.append((img.copy(), f"t={frame.timestamp:.2f}s"))
            result = f"选项 {index}: {options[index]}\n\n{response}" if index is not None else response
            return result, frame_items
    except Exception as exc:
        raise gr.Error(f"推理失败：{exc}") from exc


with gr.Blocks(title="道路交通场景视频问答 v0.2") as demo:
    gr.Markdown("# 道路交通场景理解与风险感知 · v0.2\n上传短视频并提问；结果用于课程实验，不用于实时驾驶决策。")
    video = gr.Video(label="交通视频（mp4）")
    question = gr.Textbox(label="问题", value="视频中最需要注意的交通参与者是谁？")
    choices = gr.Textbox(label="可选：候选答案（每行一个；留空表示开放问答）", lines=4)
    with gr.Row():
        count = gr.Slider(1, 8, value=4, step=1, label="抽帧数量")
        strategy = gr.Radio(["uniform", "early"], value="uniform", label="抽帧方式")
    button = gr.Button("分析视频")
    answer = gr.Textbox(label="模型回答", lines=6)
    gallery = gr.Gallery(label="实际送入模型的画面", columns=4)
    button.click(ask, [video, question, choices, count, strategy], [answer, gallery])


if __name__ == "__main__":
    demo.launch()
