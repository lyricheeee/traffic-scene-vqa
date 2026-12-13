"""Qwen2.5-VL multimodal inference; model weights are downloaded at first use."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

from .video import Frame


DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


def parse_choice(text: str, options: Sequence[str]) -> int | None:
    match = re.search(r"<choice>\s*([0-3])\s*</choice>", text, re.I)
    if not match:
        match = re.search(r"(?:^|\n)\s*(?:答案|answer)\s*[:：]\s*([0-3A-D])\b", text, re.I)
    if not match:
        return None
    value = match.group(1).upper()
    index = "ABCD".index(value) if value in "ABCD" else int(value)
    return index if index < len(options) and options[index].strip() else None


def build_prompt(question: str, options: Sequence[str] | None) -> str:
    prefix = (
        "你是交通视频问答助手。画面按视频时间顺序给出。只根据可见画面回答；"
        "无法确定原因或未来结果时应说明不确定，不能把推断当成观察事实。\n"
        f"问题：{question.strip()}\n"
    )
    if options is None:
        return prefix + "先回答问题，再用一句话说明可见依据。"
    choices = "\n".join(f"{i}. {value}" for i, value in enumerate(options) if value.strip())
    return prefix + (
        "从下列候选答案中选一项。输出格式为 <choice>数字</choice>，"
        "随后简短解释可见依据；如证据不足，也须说明不确定。\n" + choices
    )


class QwenVideoQA:
    def __init__(self, model_id: str = DEFAULT_MODEL, max_pixels: int = 512 * 28 * 28):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=256 * 28 * 28, max_pixels=max_pixels
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype="auto", device_map="auto"
        )

    def answer(self, frames: Sequence[Frame], question: str,
               options: Sequence[str] | None = None) -> str:
        if not frames:
            raise ValueError("至少提供一帧")
        from qwen_vl_utils import process_vision_info

        content = [{"type": "text", "text": build_prompt(question, options)}]
        for frame in frames:
            content.extend([
                {"type": "text", "text": f"视频时间 {frame.timestamp:.2f} 秒："},
                {"type": "image", "image": Path(frame.path).resolve().as_uri()},
            ])
        messages = [{"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = process_vision_info(messages)
        inputs = self.processor(
            text=[prompt], images=images, videos=videos, padding=True,
            return_tensors="pt"
        ).to(self.model.device)
        generated = self.model.generate(**inputs, max_new_tokens=160, do_sample=False)
        new_tokens = generated[0][inputs.input_ids.shape[1]:]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()
