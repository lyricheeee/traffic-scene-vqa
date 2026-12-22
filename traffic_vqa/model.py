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
        match = re.search(
            r"(?:^|\n)\s*(?:答案|answer|选项|option)\s*[:：]?\s*([0-3A-D])\b", text, re.I
        )
    if not match:
        # 部分模型不遵守标签格式，直接以 "1. ..." 或 "1) ..." 开头作答
        match = re.match(r"\s*([0-3])\s*[.、)）:：\-]", text)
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
        "从下列候选答案中选一项。第一行只输出 <choice>数字</choice>，"
        "例如 <choice>1</choice>；第二行起简短解释可见依据。"
        "如证据不足，也须说明不确定。\n" + choices
    )


class QwenVideoQA:
    def __init__(self, model_id: str = DEFAULT_MODEL, max_pixels: int = 512 * 28 * 28,
                 load_in_4bit: bool = False):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=256 * 28 * 28, max_pixels=max_pixels
        )
        kwargs = {"torch_dtype": "auto", "device_map": "auto"}
        if load_in_4bit:
            import torch
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs)

    def answer(self, frames: Sequence[Frame], question: str,
               options: Sequence[str] | None = None) -> str:
        if not frames:
            raise ValueError("至少提供一帧")
        from PIL import Image
        from qwen_vl_utils import process_vision_info

        content = [{"type": "text", "text": build_prompt(question, options)}]
        for frame in frames:
            with Image.open(frame.path) as image:
                rgb_image = image.convert("RGB").copy()
            content.extend([
                {"type": "text", "text": f"视频时间 {frame.timestamp:.2f} 秒："},
                {"type": "image", "image": rgb_image},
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
