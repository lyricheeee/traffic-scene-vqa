# v0.2 实测结果与证据

本目录保存 v0.2 可公开分享的实测结果、逐题记录、案例抽帧拼图与 Demo 截图，**不含**原始视频、完整标注或模型权重。原始视频与标注来自 SUTD-TrafficQA，仅限非商业科研使用，不得二次分发。所有数字均由本目录 `runs/` 下的 `summary.json` 与 `predictions.jsonl` 直接生成或可核对。

## 文件清单

| 路径 | 内容 |
| --- | --- |
| `preflight.json` | `python prepare.py --annotations data/R2_test.jsonl --videos data/videos` 的输出：R2_test 共 6,075 条问答；放入选样的 30 段官方视频后 `questions_with_video = 62`，`distinct_missing_videos = 4081`；各题型计数 U 3595 / A 1625 / F 223 / R 299 / C 185 / I 148 |
| `runs/v02_uniform/selection.json`、`predictions.jsonl`、`summary.json` | 固定 30 题，策略 `uniform`，4 帧，`max_pixels=401408`，4-bit NF4；此处只保留文本结果（整批送模抽帧在运行机的 `outputs/` 下，少量案例图见 `images/`） |
| `runs/v02_early/selection.json`、`predictions.jsonl`、`summary.json` | 固定 30 题，策略 `early`，4 帧，`max_pixels=401408`，4-bit NF4；此处只保留文本结果（整批送模抽帧在运行机的 `outputs/` 下，少量案例图见 `images/`） |
| `runs/v02_uniform8/selection.json`、`predictions.jsonl`、`summary.json` | 固定 30 题，策略 `uniform`，8 帧，`max_pixels=200704`，4-bit NF4；此处只保留文本结果（整批送模抽帧在运行机的 `outputs/` 下，少量案例图见 `images/`） |
| `images/case_*.jpg` | 由送入模型的抽帧按时间顺序拼接的案例图（图中标注帧序号与时间点） |
| `images/demo_screenshot.png` | 实际运行 Gradio Demo 的整页截图（真实上传视频、抽帧与回答） |
| `demo_run.json` | Demo 本次运行的输入（record 17732 视频、问题、选项、抽帧设置）与模型回答原文 |

† uniform-8 为附加消融：8 帧 × `max_pixels=200704`（256×28×28），与 4 帧 × `max_pixels=401408`（512×28×28）的单题视觉 token 上限一致。在 8 GB 显存上先尝试过默认分辨率（8 × 401408 像素上限），实测单题耗时升至约 57 秒、显存占用 7846/8151 MiB 并发生换页，已中止并改用等 token 预算设置；该中止尝试未写入任何结果表。

## 复现命令

```bash
python prepare.py --annotations data/R2_test.jsonl --videos data/videos
python select_sample.py --annotations data/R2_test.jsonl --per-type 5 \
    --out samples/v02_stratified30.json
python evaluate.py --annotations data/R2_test.jsonl --videos data/videos \
    --selection-file samples/v02_stratified30.json \
    --frames 4 --strategy uniform \
    --load-in-4bit --save-frames --out outputs/v02_uniform
python evaluate.py --annotations data/R2_test.jsonl --videos data/videos \
    --selection-file samples/v02_stratified30.json \
    --frames 4 --strategy early \
    --load-in-4bit --save-frames --out outputs/v02_early
python evaluate.py --annotations data/R2_test.jsonl --videos data/videos \
    --selection-file samples/v02_stratified30.json \
    --frames 8 --strategy uniform --max-pixels 200704 \
    --load-in-4bit --save-frames --out outputs/v02_uniform8
```

两次 4 帧评估与等 token 预算 8 帧评估的 `selection.json` 中 `record_ids` 完全相同（30 个 ID，来自 `samples/v02_stratified30.json`）。

## 结果摘要

### 总体

| 指标 | uniform | early | uniform-8† |
| --- | --- | --- | --- |
| 策略 | uniform | early | uniform |
| 帧数 / 单帧像素上限 | 4 / 401408 | 4 / 401408 | 8 / 200704 |
| selected（选中） | 30 | 30 | 30 |
| processed（成功处理） | 30 | 30 | 30 |
| failed（处理失败） | 0 | 0 | 0 |
| parse_failed（解析失败，计为答错） | 2 | 3 | 1 |
| correct（答对） | 10 | 8 | 9 |
| accuracy_processed | 33.3% | 26.7% | 30.0% |
| accuracy_all_selected | 33.3% | 26.7% | 30.0% |
| 单题平均耗时（秒，含抽帧与生成） | 6.42 | 6.29 | 7.58 |
| 总处理耗时（秒） | 192.7 | 188.6 | 227.4 |
| 模型加载耗时（秒） | 18.2 | 19.7 | 25.3 |
| 峰值已分配显存（MB） | 3235.5 | 3235.5 | 3304.1 |
| load_in_4bit | True | True | True |

### 分题型（正确数 / 成功处理数，准确率）

| 题型 | 选中 | uniform 正确/处理 | uniform 准确率 | uniform 解析失败 | early 正确/处理 | early 准确率 | early 解析失败 | uniform-8† 正确/处理 | uniform-8† 准确率 | uniform-8† 解析失败 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U 基础理解 | 5 | 2/5 | 40.0% | 1 | 2/5 | 40.0% | 1 | 2/5 | 40.0% | 1 |
| A 事件归因 | 5 | 2/5 | 40.0% | 0 | 1/5 | 20.0% | 0 | 1/5 | 20.0% | 0 |
| F 事件预测 | 5 | 3/5 | 60.0% | 0 | 2/5 | 40.0% | 1 | 2/5 | 40.0% | 0 |
| R 逆向推理 | 5 | 1/5 | 20.0% | 0 | 1/5 | 20.0% | 0 | 1/5 | 20.0% | 0 |
| C 反事实推理 | 5 | 2/5 | 40.0% | 1 | 2/5 | 40.0% | 1 | 3/5 | 60.0% | 0 |
| I 事故反思 | 5 | 0/5 | 0.0% | 0 | 0/5 | 0.0% | 0 | 0/5 | 0.0% | 0 |

### 逐题对照

`gold` 为标准答案索引，`pred` 为解析后的预测索引；“无效”表示输出数字指向空候选、未通过解析（计入 `parse_failed`）。

| record_id | 题型 | gold | uniform pred | early pred | uniform-8† pred |
| --- | --- | --- | --- | --- | --- |
| 17732 | U | 1 | 1 ✓ | 1 ✓ | 1 ✓ |
| 10972 | U | 3 | 1 ✗ | 1 ✗ | 1 ✗ |
| 23769 | U | 3 | 2 ✗ | 2 ✗ | 2 ✗ |
| 5792 | U | 0 | 无效 | 无效 | 无效 |
| 9027 | U | 0 | 0 ✓ | 0 ✓ | 0 ✓ |
| 37485 | A | 0 | 1 ✗ | 1 ✗ | 1 ✗ |
| 27993 | A | 2 | 2 ✓ | 1 ✗ | 1 ✗ |
| 9253 | A | 3 | 1 ✗ | 1 ✗ | 0 ✗ |
| 10896 | A | 0 | 1 ✗ | 1 ✗ | 1 ✗ |
| 5080 | A | 1 | 1 ✓ | 1 ✓ | 1 ✓ |
| 41312 | F | 0 | 2 ✗ | 2 ✗ | 2 ✗ |
| 11638 | F | 2 | 2 ✓ | 2 ✓ | 2 ✓ |
| 229 | F | 3 | 3 ✓ | 无效 | 1 ✗ |
| 2659 | F | 2 | 3 ✗ | 3 ✗ | 3 ✗ |
| 15875 | F | 2 | 2 ✓ | 2 ✓ | 2 ✓ |
| 536 | R | 0 | 1 ✗ | 1 ✗ | 1 ✗ |
| 45715 | R | 3 | 1 ✗ | 2 ✗ | 1 ✗ |
| 32676 | R | 1 | 1 ✓ | 1 ✓ | 1 ✓ |
| 8379 | R | 0 | 2 ✗ | 2 ✗ | 2 ✗ |
| 9400 | R | 3 | 1 ✗ | 0 ✗ | 1 ✗ |
| 10724 | C | 3 | 0 ✗ | 0 ✗ | 0 ✗ |
| 2690 | C | 0 | 无效 | 无效 | 0 ✓ |
| 14564 | C | 1 | 1 ✓ | 1 ✓ | 1 ✓ |
| 15558 | C | 2 | 2 ✓ | 2 ✓ | 2 ✓ |
| 47686 | C | 3 | 1 ✗ | 2 ✗ | 2 ✗ |
| 14066 | I | 3 | 2 ✗ | 2 ✗ | 2 ✗ |
| 41357 | I | 0 | 1 ✗ | 1 ✗ | 1 ✗ |
| 6783 | I | 1 | 2 ✗ | 2 ✗ | 2 ✗ |
| 3255 | I | 2 | 1 ✗ | 1 ✗ | 1 ✗ |
| 360 | I | 3 | 1 ✗ | 1 ✗ | 1 ✗ |

## 统计口径

- `processed`：未抛出处理异常（视频读取、ffmpeg 抽帧、模型推理均成功）的题目数；`failed = selected - processed`。
- `parse_failed`：已成功处理但输出无法解析为有效非空选项索引的题目数；这些题目计为答错，同时留在 `processed` 与准确率分母中。
- `accuracy_processed = correct / processed`；`accuracy_all_selected = correct / selected`（处理失败也进入分母）。本轮 `failed = 0`，两种口径数值相同。
- 单题耗时包含抽帧、图像预处理与模型生成；模型加载耗时单独记录。峰值显存为 PyTorch `torch.cuda.max_memory_allocated()` 统计的已分配张量显存。
- 同一批 `record_ids` 由固定清单 `samples/v02_stratified30.json` 指定，规则为按标注顺序对六类题型各取前 5 条且视频文件名互不重复。

## 运行环境（写入各 `summary.json`）

Windows 11（10.0.26200）、NVIDIA GeForce RTX 5060 Laptop GPU（8 GB，CUDA 12.8）、Python 3.12.10、torch 2.11.0+cu128、torchvision 0.26.0+cu128、transformers 4.57.6、accelerate 1.16.0、bitsandbytes 0.51.0、qwen-vl-utils 0.0.14、gradio 6.17.3、Pillow 12.3.0、ffmpeg 9.1-essentials_build；模型 `Qwen/Qwen2.5-VL-3B-Instruct`（权重取自 ModelScope 镜像并做 SHA256 校验）。
