# 道路交通场景理解与风险感知：视频问答 v0.2

课程方向：02 图形图像及多模态。项目作者：李雨辰（SZ2607090）。

本版本以 **SUTD-TrafficQA 的视频四选一问答**为可复现任务。v0.1 完成了数据接口、抽帧、Qwen2.5-VL 调用、评估脚本与 Gradio Demo 的离线验证；**v0.2 首次在真实交通视频与标注上完成零样本基线实验**：固定 30 道分层样本（六类题型各 5 道、对应 30 段不同视频），用 `Qwen/Qwen2.5-VL-3B-Instruct` 比较 `uniform`（均匀抽帧）与 `early`（前段密集抽帧）两种 4 帧策略，并实际运行 Demo。数据集选择题正确率只反映事件理解题的答题表现，不能解释为真实事故发生概率。

## v0.2 新增

- **固定、分层选样**：[select_sample.py](select_sample.py) 与已提交的 [samples/v02_stratified30.json](samples/v02_stratified30.json)。按标注文件顺序，对 `U/A/F/R/C/I` 六类题型各取前 5 条，且同批样本的视频文件名互不重复；两种抽帧策略和后续实验共用同一批 `record_id`，不依赖"前 N 条匹配视频"的偶然顺序。
- **按需获取官方视频**：官方 `raw_videos.zip` 约 12.8 GB，[tools/fetch_from_official_zip.py](tools/fetch_from_official_zip.py) 通过 HTTP Range 请求只读取选样所需的 30 个 MP4（`compressed_videos/<vid_filename>`），无需下载整包。
- **更完整的评估记录**：[evaluate.py](evaluate.py) 新增 `--selection-file`（固定清单）、`--load-in-4bit`（bitsandbytes NF4，适配 8 GB 显存）、`--max-pixels`、`--save-frames`（保存送入模型的抽帧供案例核查）；`summary.json` 新增 `parse_failed`、逐题/平均耗时、显卡峰值显存与运行环境，`predictions.jsonl` 逐题记录耗时、帧时间点和原始回答。
- **实测结果与案例**：`docs/` 下保存 v0.2 的两次运行汇总、逐题回答、正确/错误案例抽帧图和 Demo 实际运行截图；课程报告同步更新。
- **离线测试由 6 项增至 11 项**：新增分层选样、选样清单读取、汇总统计（处理失败/解析失败口径）测试。

## 数据获取

1. **标注**：在 [Zenodo 记录 7431011](https://zenodo.org/records/7431011) 下载 `R2_test.jsonl`，放到 `data/R2_test.jsonl`。其格式为一行一个 JSON 数组，首行为 11 列表头，答案索引为 0–3（依据[官方示例](https://github.com/sutdcv/SUTD-TrafficQA/blob/master/examples/annotation_sample.jsonl)与[读取代码](https://github.com/sutdcv/SUTD-TrafficQA/blob/master/examples/jsonl_reader.py)）。该记录里的预提取 `.h5` 特征不能代替本项目需要的 MP4 视频帧。
2. **视频**：官方下载页（[项目主页](https://sutdcv.github.io/SUTD-TrafficQA/#/download)）的 Google Drive 文件夹提供 `raw_videos.zip`（约 12.8 GB，内含 `compressed_videos/<vid_filename>` 共 10,080 段 MP4）。完整解压后把所需 MP4 平铺放入 `data/videos/`；若只需固定选样的 30 段，可安装 `remotezip` 后运行按需抓取脚本：

   ```bash
   pip install remotezip
   python tools/fetch_from_official_zip.py --annotations data/R2_test.jsonl \
       --selection-file samples/v02_stratified30.json --out data/videos
   ```

   原始视频、权重与完整标注均**不包含**在本仓库中；数据仅限非商业科研使用，不得二次分发。
3. 预检：`python prepare.py --annotations data/R2_test.jsonl --videos data/videos`，保存 `outputs/preflight.json`。本机放入了选样的 30 段视频后，`questions_with_video = 62`（30 段视频对应 R2_test 中的 62 条问答）。

## 安装与运行

需要 Python 3.11/3.12、`ffmpeg`/`ffprobe`（含 HEVC 解码）与适合视觉语言模型的 GPU。v0.2 实测环境：Windows 11、NVIDIA GeForce RTX 5060 8 GB（驱动 591.86）、Python 3.12.10、PyTorch 2.11.0+cu128、`transformers` 4.x、`ffmpeg` 9.1；模型权重来自 ModelScope 的 `Qwen/Qwen2.5-VL-3B-Instruct` 镜像并做了 SHA256 校验。RTX 50 系列需要 CUDA 12.8 及以上的 PyTorch 轮子。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/WSL: source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # 按本机 CUDA 选择
pip install -r requirements.txt
python -m unittest discover -s tests -v     # 预期 Ran 11 tests / OK
```

`requirements.txt` 含 `torchvision`（`qwen_vl_utils` 图像处理需要）与 `bitsandbytes`。显存 8 GB 左右时使用 `--load-in-4bit`（bitsandbytes NF4 4-bit）；显存充足可省略该参数按默认 dtype 加载。若 `huggingface.co` 不可达，可先把模型下载到本地目录并用 `--model-id <本地目录>` 指定。

### 固定样本评估（两种抽帧策略）

```bash
# 生成/复核固定选样（仓库已提交 samples/v02_stratified30.json，结果应与之一致）
python select_sample.py --annotations data/R2_test.jsonl --per-type 5 --out samples/v02_stratified30.json

python evaluate.py --annotations data/R2_test.jsonl --videos data/videos \
    --selection-file samples/v02_stratified30.json --frames 4 --strategy uniform \
    --load-in-4bit --save-frames --out outputs/v02_uniform
python evaluate.py --annotations data/R2_test.jsonl --videos data/videos \
    --selection-file samples/v02_stratified30.json --frames 4 --strategy early \
    --load-in-4bit --save-frames --out outputs/v02_early
```

两个 `selection.json` 的 `record_ids` 相同才可作抽帧消融。`summary.json` 中 `accuracy_processed` 以成功处理的题目为分母，`accuracy_all_selected` 以全部选中题目为分母（处理失败也计入）；空输出或无法解析的回答计为答错并单列 `parse_failed`。`predictions.jsonl` 逐题保存 `timestamps`、`raw_response`、`predicted_index`、`elapsed_seconds` 与 `error`。

### 交互界面（Demo）

```bash
# 8 GB 显存示例；模型在默认缓存中可省略 TRAFFIC_VQA_MODEL
TRAFFIC_VQA_LOAD_IN_4BIT=1 python app.py
```

Windows PowerShell 用 `$env:TRAFFIC_VQA_LOAD_IN_4BIT="1"; python app.py`。`TRAFFIC_VQA_MODEL` 可指定本地模型目录。界面展示实际送入模型的画面与对应时间点；留空候选项可作开放问答，但官方基准评估只针对四选一问题。

## v0.2 实测结果

运行日期 2026-12-22。环境：Windows 11、NVIDIA GeForce RTX 5060 Laptop GPU（8 GB，CUDA 12.8）、Python 3.12.10、torch 2.11.0+cu128、transformers 4.57.6、bitsandbytes 0.51.0、gradio 6.17.3、ffmpeg 9.1；模型 `Qwen/Qwen2.5-VL-3B-Instruct`（4-bit NF4，确定性解码）；数据 `R2_test.jsonl`（Zenodo 记录 7431011）与官方 `raw_videos.zip` 中按需抓取的 30 个 MP4（约 41 MB）。完整汇总、逐题记录、案例抽帧图与 Demo 截图见 [docs/README.md](docs/README.md)。

| 指标 | uniform 4 帧 | early 4 帧 | uniform 8 帧† |
| --- | --- | --- | --- |
| selected / processed / failed | 30 / 30 / 0 | 30 / 30 / 0 | 30 / 30 / 0 |
| parse_failed | 2 | 3 | 1 |
| correct | 10 | 8 | 9 |
| accuracy_processed | 33.3% | 26.7% | 30.0% |
| accuracy_all_selected | 33.3% | 26.7% | 30.0% |
| 单题平均耗时（秒，含抽帧） | 6.42 | 6.29 | 7.58 |
| 模型加载耗时（秒） | 18.2 | 19.7 | 25.3 |
| 峰值已分配显存（MB） | 3235.5 | 3235.5 | 3304.1 |

† 8 帧为附加对照：`--frames 8 --max-pixels 200704`（256×28×28），与 4 帧 `max_pixels=401408` 的单题视觉 token 上限一致；先在默认分辨率（8 × 401408）上试跑，单题耗时升至约 57 秒、显存 7846/8151 MiB 并换页，已中止且未计入结果。

| 题型 | 选中 | uniform 4 帧 | early 4 帧 | uniform 8 帧† |
| --- | --- | --- | --- | --- |
| U 基础理解 | 5 | 2/5（40.0%） | 2/5（40.0%） | 2/5（40.0%） |
| A 事件归因 | 5 | 2/5（40.0%） | 1/5（20.0%） | 1/5（20.0%） |
| F 事件预测 | 5 | 3/5（60.0%） | 2/5（40.0%） | 2/5（40.0%） |
| R 逆向推理 | 5 | 1/5（20.0%） | 1/5（20.0%） | 1/5（20.0%） |
| C 反事实推理 | 5 | 2/5（40.0%） | 2/5（40.0%） | 3/5（60.0%） |
| I 事故反思 | 5 | 0/5（0.0%） | 0/5（0.0%） | 0/5（0.0%） |

要点：

- 三次运行共用同一批 30 个 `record_id`（`samples/v02_stratified30.json`，六类题型各 5 题、30 段不同视频）。
- `uniform` 与 `early` 对错不一致仅 2 题（27993、229），均为 uniform 答对；精确 McNemar 双侧 p = 0.5，样本量不足以判定策略优劣。案例核查显示差异来自模型输出/空选项索引不稳定，而不是 early 漏掉关键画面。
- 解析失败（uniform 2、early 3、8 帧 1）全部是模型输出指向标注中的空候选索引（例：5792 的有效选项为 0 与 2，模型输出 `<choice>1</choice>`）；按严格口径计为答错。
- 正确/失败案例抽帧图（每张为送入模型的全部抽帧，标注时间点）与 Demo 实际运行截图在 [docs/images/](docs/images/)，案例说明与“画面事实 / 推断”边界见报告第 5 节；Demo 运行记录见 [docs/demo_run.json](docs/demo_run.json)。
- 以上为 30 题分层固定样本的零样本基线，不代表全量测试集成绩，也不等同于真实事故概率；LoRA/指令微调、全量评估与公开在线 Demo 等本轮仍待开展（见报告 7.1 节）。

## 结构

- `traffic_vqa/dataset.py`：官方 R2 标注解析和视频匹配统计。
- `traffic_vqa/selection.py`：分层固定选样与选样清单读取。
- `traffic_vqa/video.py`：视频元数据、固定抽帧与图像提取。
- `traffic_vqa/model.py`：Qwen2.5-VL 模型调用、4-bit 加载选项与选择题输出解析。
- `traffic_vqa/evaluation.py`：逐题结果汇总统计与运行环境采集。
- `prepare.py`：数据预检；`select_sample.py`：生成固定选样；`evaluate.py`：固定样本评估；`app.py`：Web Demo。
- `samples/v02_stratified30.json`：v0.2 固定选样的 30 个 `record_id`（不含视频）。
- `tools/fetch_from_official_zip.py`：从官方 `raw_videos.zip` 按需抓取选样视频（可选）。
- `tests/`：标注、抽帧、模型输出格式、选样与统计口径的离线验证（11 项）。
- `docs/`：v0.2 实测汇总表、逐题结果、案例抽帧图与 Demo 截图。
- `SZ2607090-李雨辰-02-Multimodal.md`：v0.2 课程报告。

## 后续版本的可验证改进

| 版本 | 改动 | 固定对照 |
| --- | --- | --- |
| v0.2（已完成） | 真实官方视频 30 题分层固定样本；uniform / early 4 帧零样本基线；Demo 实测 | 同一批 `record_id`、同一模型与解码设置 |
| v0.3 | 扩大固定样本或全量 R2_test；比较 4/8 帧与关键事件附近采样 | 同一固定清单，按题型准确率、耗时与显存 |
| v0.4 | 用 R2_train 做小规模 LoRA/指令微调，测试集隔离 | 微调前后同一测试清单；记录算力、参数与训练数据 |
| 最终版 | 重点分析归因、预测、反事实题及画面证据；完善 Demo 与错误分析 | 样本级错误分析、人工核查依据质量 |

当前实现由本项目独立编写；模型与数据的出处已在上文列出。
