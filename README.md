# 道路交通场景理解与风险感知：视频问答首版 v0.1

课程方向：02 图形图像及多模态。项目作者：李雨辰（SZ2607090）。

本版本以 **SUTD-TrafficQA 的视频四选一问答**为可复现的首个任务。它把交通视频均匀抽为四帧，以时间顺序输入开源 Qwen2.5-VL-3B-Instruct，输出候选选项与可见依据；同一代码提供 Web Demo、按题型评估和抽帧方式消融。事件归因、预测等题型与风险理解相关，但数据集的选择题正确率不能解释为真实事故发生概率。

## 首版功能

- 读取官方 R2 标注，核对问答记录与视频文件名。
- 使用 `ffmpeg` 按时间抽取视频帧；提供均匀抽帧与前段密集抽帧两种策略。
- 以相同的问答模块支持命令行评估及 Gradio 视频上传界面。
- 保存逐题回答、总体与分题型指标，便于后续版本在固定样本上比较。
- 运行 `python -m unittest discover -s tests -v` 可检查标注解析、输出解析与实际视频抽帧。

## 数据获取

1. 在 [SUTD-TrafficQA 官方项目](https://github.com/sutdcv/SUTD-TrafficQA)及其[下载页面](https://sutdcv.github.io/SUTD-TrafficQA/#/download)查看原始视频获取方式。把少量 MP4 放入 `data/videos/`，保留标注中的原始文件名。原始视频**不包含在本压缩包中**。
2. 在 [Zenodo 记录](https://zenodo.org/records/7431011)获取 `R2_test.jsonl`（或训练集）。Zenodo 该记录列出了问答标注和预提取的 `.h5` 特征，未列出原始 MP4；`.h5` 特征不能直接作为本项目的视频帧输入。
3. 放置为 `data/R2_test.jsonl` 和 `data/videos/<标注中的文件名>.mp4`。先仅选若干视频，节省磁盘与算力。首次独立评估用 test，后续训练只用 train，并在固定测试样本上比较。

官方标注是一行一个 JSON 数组，第一行可为 11 列表头；答案索引为 0–3。兼容格式依据：[官方示例](https://github.com/sutdcv/SUTD-TrafficQA/blob/master/examples/annotation_sample.jsonl)及[官方读取代码](https://github.com/sutdcv/SUTD-TrafficQA/blob/master/examples/jsonl_reader.py)。

## 安装与运行（Windows 建议在 WSL2 Ubuntu 中执行）

需要 Python 3.11 或 3.12、`ffmpeg`、`ffprobe` 和用于 3B 视觉模型的 GPU 资源。请先按自己的 GPU 驱动选择 PyTorch 安装方式；CUDA/PyTorch 组合应与设备匹配。

```bash
sudo apt update
sudo apt install -y ffmpeg
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

数据预检无需下载模型：

```bash
python prepare.py --annotations data/R2_test.jsonl --videos data/videos
```

当 `questions_with_video` 大于零后，运行 30 道固定顺序的样本：

```bash
python evaluate.py --annotations data/R2_test.jsonl --videos data/videos --max-samples 30 --frames 4 --strategy uniform --out outputs/uniform
python evaluate.py --annotations data/R2_test.jsonl --videos data/videos --max-samples 30 --frames 4 --strategy early --out outputs/early
```

两个 `selection.json` 的 `record_ids` 必须相同才可作抽帧方式消融；其对应的 `summary.json` 含总体准确率、各题型结果和处理失败次数，`predictions.jsonl` 保存逐题原始回答。`accuracy_processed` 为成功处理视频的题目准确率，`accuracy_all_selected` 将视频处理失败也计入分母。请在报告中写清使用哪一种口径。

启动交互界面：

```bash
python app.py
```

首启时会下载模型；如果提示显存不足，可减少帧数，或在有 GPU 的计算环境中运行。仅有 CPU 时也可能极慢。视频和权重均不应提交到公开代码仓库。应用展示实际输入帧，并允许留空选项作开放问答，但官方基准评估只针对四选一问题。

## 结构

- `traffic_vqa/dataset.py`：官方 R2 标注解析和视频匹配统计。
- `traffic_vqa/video.py`：视频元数据、固定抽帧与图像提取。
- `traffic_vqa/model.py`：Qwen2.5-VL 模型调用与选择题输出解析。
- `prepare.py`：数据预检；`evaluate.py`：实际评估与消融；`app.py`：Web Demo。
- `tests/`：标注、抽帧、模型输出格式的离线验证。
- `SZ2607090-李雨辰-02-Multimodal.md`：首版方法与功能验证报告。

## 后续版本的可验证改进

| 版本 | 改动 | 固定对照 |
| --- | --- | --- |
| v0.2 | 改抽帧时间分布、帧数和图像尺寸 | 同一模型/同一测试视频，按题型准确率与耗时 |
| v0.3 | 引入小规模训练集指令微调或 LoRA | 微调前后同一测试集；记录算力、参数与训练数据 |
| v0.4 | 重点分析归因、预测、反事实题及画面证据 | 样本级错误分析、人工核查的依据质量 |
| 最终版 | 高清画面、多图输入、视频上传的稳定 Demo | 完整架构图、消融实验、截图与复现说明 |

当前实现由本项目独立编写；模型与数据的出处已在上文列出。真实测试结果只有在下载视频和权重并运行 `evaluate.py` 后才能填写。
