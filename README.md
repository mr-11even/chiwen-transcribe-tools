# 齿问转录工具集

口腔医学课程视频转录 + 术语纠错 + 字典维护工具。

## 文件说明

| 文件 | 作用 |
|------|------|
| `transcribe_video.py` | **Windows/Linux + NVIDIA GPU** — faster-whisper 转录 |
| `transcribe_video_mac.py` | **Mac Apple Silicon (M1/M2/M3/M4)** — mlx-whisper 转录 |
| `reprocess_raw.py` | 用最新字典重新处理已有的 `_raw.txt` 文件（不需要重跑 Whisper） |
| `scan_suspicious_words.py` | 扫描已转录文本，发现高频可疑错字 |
| `dental_corrections.json` | 纠错字典（核心数据，两端共用） |

## Mac 用户安装

```bash
pip install mlx-whisper jieba
# 国内下载模型慢的话设置镜像
export HF_ENDPOINT=https://hf-mirror.com
```

用法：
```bash
python transcribe_video_mac.py "/path/to/video.mp4"
python transcribe_video_mac.py "/path/to/courses/" -r
```

M1 Mac Mini 16GB 实测速度约 5-7x 实时（1 小时视频 9-12 分钟跑完）。

## 安装依赖

```bash
pip install faster-whisper jieba
# GPU 转录还需要：
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

需要 CUDA 12.x 和兼容的 NVIDIA GPU（推荐 8GB+ 显存）。

## 用法

### 1. 转录视频
```bash
# 转录单个文件
python transcribe_video.py "path/to/video.mp4"

# 递归转录整个目录
python transcribe_video.py "path/to/courses/" -r

# 跳过已有 txt 的视频
python transcribe_video.py "path/to/courses/" -r  # 默认跳过

# 强制重新转写
python transcribe_video.py "path/to/courses/" -r --no-skip
```

输出：每个视频生成 `.txt`（纯文本）、`.srt`（字幕）、`_raw.txt`（未纠正版本）

### 2. 用新字典重新处理已有转录
```bash
python reprocess_raw.py "path/to/courses/"
```
读取所有 `_raw.txt`，应用最新 `dental_corrections.json` 字典，覆盖对应的 `.txt` 文件。

### 3. 扫描可疑错字
```bash
python scan_suspicious_words.py
python scan_suspicious_words.py --min-freq 10 --top 100
```
输出 `suspicious_words_review.json`，列出疑似 Whisper 误识别的高频词，待人工审核后加入字典。

### 4. 维护字典
直接编辑 `dental_corrections.json`：

```json
{
  "corrections": [
    {"wrong": "随腔", "correct": "髓腔", "category": "anatomy"},
    {"wrong": "锥度", "correct": "锥度", "category": "general"}
  ]
}
```

`category` 可选值：`anatomy`（解剖）/ `material`（材料）/ `tool`（工具）/ `procedure`（操作）/ `general`（通用）

## 工作流程

```
新视频 → transcribe_video.py → .txt + _raw.txt
            ↓
   定期 scan_suspicious_words.py → 发现新错字
            ↓
   人工审核 → 编辑 dental_corrections.json
            ↓
   reprocess_raw.py → 修复所有已转录文件
```
