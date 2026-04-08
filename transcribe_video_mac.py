"""
齿问 - 口腔医学视频转写脚本（Mac Apple Silicon 版本）
使用 mlx-whisper (large-v3) 原生 Apple Silicon 加速

需要：M1/M2/M3/M4 芯片的 Mac
推荐配置：16GB 内存以上

安装依赖：
    pip install mlx-whisper jieba

用法：
    # 转写单个视频
    python transcribe_video_mac.py "/path/to/video.mp4"

    # 批量递归转写
    python transcribe_video_mac.py "/path/to/courses/" -r

    # 强制重新转写已有 txt 的视频
    python transcribe_video_mac.py "/path/to/courses/" -r --no-skip

输出：每个视频生成 .txt（纠正后）、_raw.txt（原始）、.srt（字幕）
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# 支持的视频/音频格式
SUPPORTED_FORMATS = {".mp4", ".avi", ".mkv", ".mov", ".flv", ".wmv", ".webm", ".mp3", ".wav", ".m4a", ".flac"}

# ============================================================
# 后处理替换词典：从外置 JSON 文件加载（与 transcribe_video.py 共用同一字典）
# 文件: dental_corrections.json
# ============================================================
CORRECTIONS_JSON_PATH = Path(__file__).parent / "dental_corrections.json"


def load_post_corrections(json_path: Path = CORRECTIONS_JSON_PATH):
    """从 JSON 文件加载纠错规则，返回 [(wrong, correct), ...] 列表"""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [(item["wrong"], item["correct"]) for item in data["corrections"]]
    except FileNotFoundError:
        print(f"❌ 错误: 找不到纠错字典文件 {json_path}", file=sys.stderr)
        return []
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        print(f"❌ 错误: 纠错字典文件格式无效 ({e})", file=sys.stderr)
        return []


POST_CORRECTIONS = load_post_corrections()


def post_process_text(text: str) -> str:
    """对转写文本进行口腔术语纠正"""
    for wrong, correct in POST_CORRECTIONS:
        text = text.replace(wrong, correct)
    return text


# ============================================================
# 口腔医学专业术语提示词（与 Windows 版共用，确保两端识别效果一致）
# ============================================================
DENTAL_PROMPT = """
口腔种植、牙体牙髓、牙周病学、口腔正畸、口腔颌面外科、口腔修复、儿童口腔医学。
种植体、基台、愈合基台、覆盖螺丝、种植导板、骨增量、骨劈开、骨挤压、上颌窦提升、
上颌窦外提升、上颌窦内提升、侧壁开窗、穿牙槽嵴顶、GBR、引导骨再生、Bio-Oss、
CGF、PRF、PRP、钛网、屏障膜、可吸收膜、不可吸收膜、胶原膜。
即刻种植、即刻修复、即刻负重、延期种植、早期种植、All-on-4、All-on-6、
穿颧种植、翼上颌种植、短种植体。
永久基台、临时基台、个性化基台、替代体、转移杆、印模帽、基台分离效应。
牙根盾牌术、位点保存术、囊肿摘除术、根尖外科手术。
唇系带修整术、舌系带修整术、前庭沟加深术、游离龈移植术。
冠延长手术、前牙美学冠延长、功能性冠延长术。
PAOO、正畸驱动的骨皮质切开术、手打结。
奥齿泰、Osstem、TS III、TS IV、诺贝尔、Nobel Active、Nobel Parallel、
士卓曼、Straumann、BLT、BLX、ITI、登腾、Dentium、Superline、Implantium、
百康特、ZDI、华西CDIC、威高、创英。
CBCT、口腔全景片、根尖片、头颅侧位片、口扫、数字化印模、3Shape、iTero。
根管治疗、根管预备、根管充填、热牙胶、冷侧压、根管再治疗、根尖手术、根尖周炎、
根尖屏障术、MTA、Biodentine、机用镍钛锉、ProTaper、WaveOne、Reciproc。
牙周基础治疗、龈下刮治、根面平整、牙周翻瓣术、牙周再生术、GTR、EMD、
牙龈移植、结缔组织移植、游离龈移植、牙冠延长术、膜龈手术、CTG。
全瓷冠、氧化锆、二硅酸锂、e.max、贴面、瓷贴面、嵌体、高嵌体、纤维桩、铸造桩核、
活动义齿、全口义齿、框架义齿、精密附着体、套筒冠、马里兰桥。
正畸、隐适美、时代天使、传统托槽、自锁托槽、舌侧矫治、种植支抗、微种植钉、
拔牙矫治、非拔牙矫治、扩弓、前方牵引。Bolton指数。
前覆𬌗、前覆盖、开𬌗、深覆𬌗、深覆盖、被动萌出、冠根比。
SLA、SA、亲水表面、喷砂酸蚀、TiUnite、初期稳定性、ISQ值、扭矩、Ncm、
骨结合、骨密度、D1、D2、D3、D4、剩余骨高度、RBH。
局部麻醉、阿替卡因、利多卡因、传导阻滞麻醉、浸润麻醉。
比色、A1、A2、A3、A3.5、B1、牙龈美学、粉白美学、红白美学、PES评分、WES评分。
DSD设计、数码摄影、数字化设计。
BOPT、垂直型预备、水平型预备、牙龈、龈沟、龈缘、龈乳头、游离龈、附着龈、角化龈、膜龈联合。
薄龈生物型、厚龈生物型、牙龈退缩、龈乳头、黑三角。
上颌结节、喙突、腭黏膜、结缔组织、刮匙、间断缝合。
牙槽嵴、牙槽骨、骨皮质、骨板、唇侧骨板。
生物学宽度、结合上皮、结缔组织、龈沟上皮、牙周膜、牙骨质、牙周膜愈合。
肩台、倒凹、冠方、根方、聚合度、就位道、预备体、牙体预备、牙体长轴。
解剖限度、轴向限度、𬌗向限度、龈向限度、预备量。
临时冠、最终冠、内冠、外冠、修复体、固定桥、全冠、PMMA临时冠。
穿龈角度、穿龈轮廓、龈下、龈上、龈缘下、龈缘上。
水门汀、临时水门汀、树脂水门汀、粘接剂、自凝树脂、光固化树脂、流体树脂。
磷酸酸蚀、粘接、邻接、石膏模型。
血凝块、翻瓣、愈合、术前、术中、术后、取模。
车针、红标车针、绿标车针、金刚砂车针、电马达、高速手机。
唇侧、舌侧、颊侧、邻面、近中、远中、切端。
备牙、备到、预备到、磨到、磨除、穿髓、失活。
加工厂、加工中心、技工所、义齿加工厂、加工单。
硅橡胶、轻体、重体、记录硅胶、印模材料。
探针、牙周探针、骨探测、抛光、抛光刷。
螺纹、种植体平台、透色、废用性萎缩。
"""


def _format_srt_time(seconds: float) -> str:
    """将秒数转换为 SRT 时间格式 HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def transcribe_file(model_path: str, audio_path: str, output_dir: str):
    """用 mlx-whisper 转写单个音视频文件"""
    import mlx_whisper

    file_name = Path(audio_path).stem
    print(f"\n{'='*60}")
    print(f"📄 正在转写: {Path(audio_path).name}")
    print(f"{'='*60}")

    start_time = time.time()

    # mlx-whisper 转录
    result = mlx_whisper.transcribe(
        audio_path,
        path_or_hf_repo=model_path,
        language="zh",
        initial_prompt=DENTAL_PROMPT,
        word_timestamps=False,
        verbose=False,
    )

    elapsed = time.time() - start_time
    segments = result.get("segments", [])
    duration = segments[-1]["end"] if segments else 0

    print(f"🔊 识别完成: {len(segments)} 个片段")
    print(f"⏱️  音频时长: {duration:.1f}秒 ({duration/60:.1f}分钟)")

    # 提取文本片段
    full_text_parts = [seg["text"].strip() for seg in segments]

    # 后处理：口腔术语纠正
    print(f"\n🔧 正在进行口腔术语纠正（{len(POST_CORRECTIONS)} 条替换规则）...")
    corrected_parts = [post_process_text(t) for t in full_text_parts]
    corrections_count = sum(
        1 for orig, corr in zip(full_text_parts, corrected_parts) if orig != corr
    )
    print(f"   纠正了 {corrections_count} 个片段")

    # 保存纯文本（纠正后）
    txt_path = os.path.join(output_dir, f"{file_name}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(corrected_parts))

    # 保存 SRT 字幕文件（纠正后，带时间戳）
    srt_path = os.path.join(output_dir, f"{file_name}.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            start_srt = _format_srt_time(seg["start"])
            end_srt = _format_srt_time(seg["end"])
            corrected_text = post_process_text(seg["text"].strip())
            f.write(f"{i}\n{start_srt} --> {end_srt}\n{corrected_text}\n\n")

    # 同时保存原始未纠正版本（方便后续用新字典重处理）
    raw_path = os.path.join(output_dir, f"{file_name}_raw.txt")
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write("\n".join(full_text_parts))

    print(f"\n✅ 转写完成!")
    print(f"   耗时: {elapsed:.1f}秒 (速度: {duration/elapsed:.1f}x 实时)" if elapsed > 0 else "")
    print(f"   纠正后文本: {txt_path}")
    print(f"   原始文本: {raw_path}")
    print(f"   字幕文件: {srt_path}")
    print(f"   总字数: {sum(len(t) for t in corrected_parts)}")

    return txt_path


# 跳过的文件名关键词（去重用）
SKIP_PATTERNS = ["加封面", "封面修改版"]


def collect_files_recursive(root_dir: str, skip_existing: bool = True) -> list:
    """递归收集所有需要转写的视频文件"""
    files = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for fname in sorted(filenames):
            if Path(fname).suffix.lower() not in SUPPORTED_FORMATS:
                continue
            if any(pat in fname for pat in SKIP_PATTERNS):
                continue
            full_path = os.path.join(dirpath, fname)
            txt_path = os.path.join(dirpath, Path(fname).stem + ".txt")
            if skip_existing and os.path.exists(txt_path):
                continue
            files.append(full_path)
    return files


def main():
    parser = argparse.ArgumentParser(description="齿问 - 口腔医学视频转写工具 (Mac Apple Silicon 版)")
    parser.add_argument("input", help="视频文件路径 或 包含视频的文件夹路径")
    parser.add_argument("--output", "-o", help="输出目录（默认：视频同目录）", default=None)
    parser.add_argument("--model", help="模型 (默认 mlx-community/whisper-large-v3-mlx)",
                        default="mlx-community/whisper-large-v3-mlx")
    parser.add_argument("--no-skip", action="store_true", help="不跳过已有txt的视频，强制重新转写")
    parser.add_argument("--recursive", "-r", action="store_true", help="递归扫描子目录")
    args = parser.parse_args()

    input_path = os.path.abspath(args.input)

    if os.path.isfile(input_path):
        files = [input_path]
        default_output = os.path.dirname(input_path)
    elif os.path.isdir(input_path):
        if args.recursive:
            files = collect_files_recursive(input_path, skip_existing=not args.no_skip)
        else:
            files = [
                os.path.join(input_path, f)
                for f in sorted(os.listdir(input_path))
                if Path(f).suffix.lower() in SUPPORTED_FORMATS
            ]
        default_output = input_path
    else:
        print(f"❌ 路径不存在: {input_path}")
        sys.exit(1)

    if not files:
        print(f"❌ 未找到需要转写的文件（可能都已有字幕，用 --no-skip 强制重新转写）")
        sys.exit(1)

    output_root = os.path.abspath(args.output) if args.output else default_output

    print(f"🦷 齿问视频转写工具 (Mac MLX 版)")
    print(f"   找到 {len(files)} 个文件待处理")
    print(f"   输出根目录: {output_root}")
    print(f"   模型: {args.model}")
    print()

    for i, f in enumerate(files, 1):
        size_mb = os.path.getsize(f) / (1024 * 1024)
        print(f"   {i:3d}. [{size_mb:7.1f}MB] {os.path.relpath(f, input_path) if os.path.isdir(input_path) else os.path.basename(f)}")

    print(f"\n⏳ 首次运行会从 HuggingFace 下载模型（约 3GB），请耐心等待...")
    print(f"   国内访问慢可设置镜像: export HF_ENDPOINT=https://hf-mirror.com\n")

    # 逐个转写
    results = []
    total_start = time.time()
    for i, file_path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}]")

        if args.output and os.path.isdir(input_path):
            rel_dir = os.path.relpath(os.path.dirname(file_path), input_path)
            out_dir = os.path.join(output_root, rel_dir)
        elif args.output:
            out_dir = output_root
        else:
            out_dir = os.path.dirname(file_path)

        os.makedirs(out_dir, exist_ok=True)
        try:
            txt_path = transcribe_file(args.model, file_path, out_dir)
            results.append(txt_path)
        except Exception as e:
            print(f"❌ 转写失败: {e}")

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"🎉 全部完成! 共转写 {len(results)}/{len(files)} 个文件，总耗时 {total_elapsed/60:.1f} 分钟")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
