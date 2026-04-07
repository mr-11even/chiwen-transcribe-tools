"""
齿问 - 可疑错字扫描工具

扫描 H:/线上课/ 下所有转录 .txt 文件（排除 _raw.txt），用 jieba 分词后
找出可能是 Whisper 误识别的可疑词，输出待人工审核的 JSON 列表。

判定可疑的条件：
  - 出现频率 >= min_freq（默认 5）
  - 词长 2-4 字，包含至少一个中文字符
  - 不在已有 POST_CORRECTIONS 字典的"正字"里
  - 不是 jieba 默认词典里的常用词（或包含口腔相关字根）

用法：
  python scan_suspicious_words.py
  python scan_suspicious_words.py --min-freq 10
  python scan_suspicious_words.py --top 100
"""

import argparse
import io
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

# Windows 控制台 UTF-8
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# ---- 导入 transcribe_video.py 中的 POST_CORRECTIONS ----
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
try:
    from transcribe_video import POST_CORRECTIONS
except Exception as e:
    print(f"[警告] 无法导入 POST_CORRECTIONS: {e}")
    POST_CORRECTIONS = []

KNOWN_CORRECT = {correct for _, correct in POST_CORRECTIONS}
KNOWN_WRONG = {wrong for wrong, _ in POST_CORRECTIONS}

# ---- 尝试 jieba ----
USE_JIEBA = False
try:
    import jieba
    jieba.setLogLevel(60)  # 静默
    USE_JIEBA = True
    # 把 POST_CORRECTIONS 的正字加入 jieba 词典，避免被切碎
    for w in KNOWN_CORRECT:
        if 2 <= len(w) <= 6:
            jieba.add_word(w, freq=1000)
except ImportError:
    pass

# ---- 口腔相关字根 ----
DENTAL_ROOTS = set("牙龈腔髓骨根冠颌龋瓷锆釉颊唇舌腭咬合龈窝沟嵴翼槽桩窦颞髁颏颌龈颞")
# 添加几个常用且不容易识别的字
DENTAL_ROOTS |= set("肩台倒凹种植基台桩冠托槽橡皮障刮匙螺纹缝合龈乳头排龈")

# ---- jieba 默认词典加载 ----
JIEBA_DICT = set()
if USE_JIEBA:
    try:
        # 触发加载
        list(jieba.cut("初始化"))
        # 直接读 jieba 自带词典文件
        import jieba as _j
        dict_path = Path(_j.__file__).parent / "dict.txt"
        if dict_path.exists():
            with open(dict_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        JIEBA_DICT.add(parts[0])
    except Exception as e:
        print(f"[警告] 加载 jieba 词典失败: {e}")

CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")
ALL_CHINESE_RE = re.compile(r"^[\u4e00-\u9fff]+$")


def tokenize(text: str):
    """分词。优先 jieba，否则用 2-4 字滑窗。"""
    if USE_JIEBA:
        for w in jieba.cut(text):
            yield w
    else:
        # 简单滑窗：抽取连续中文段，然后 2/3/4 字窗口
        for seg in re.findall(r"[\u4e00-\u9fff]+", text):
            for size in (2, 3, 4):
                for i in range(len(seg) - size + 1):
                    yield seg[i:i + size]


def is_candidate(word: str) -> bool:
    """是否是潜在可疑词：长度 2-4，全中文。"""
    if not (2 <= len(word) <= 4):
        return False
    if not ALL_CHINESE_RE.match(word):
        return False
    return True


def has_dental_root(word: str) -> bool:
    return any(c in DENTAL_ROOTS for c in word)


def find_context(text: str, word: str, span: int = 12) -> str:
    idx = text.find(word)
    if idx < 0:
        return ""
    start = max(0, idx - span)
    end = min(len(text), idx + len(word) + span)
    return "..." + text[start:end].replace("\n", " ") + "..."


def diff_corrections(raw_text: str, corrected_text: str):
    """对比 raw 和 corrected，找出已被替换的对应关系。"""
    pairs = []
    for wrong, correct in POST_CORRECTIONS:
        if wrong in raw_text and correct in corrected_text:
            pairs.append((wrong, correct))
    return pairs


def scan(root: Path, min_freq: int, top_n: int):
    print(f"[*] 扫描根目录: {root}")
    print(f"[*] 分词器: {'jieba' if USE_JIEBA else '滑窗(2-4字)'}")
    print(f"[*] 已知正字数: {len(KNOWN_CORRECT)}, jieba 词典词数: {len(JIEBA_DICT)}")

    txt_files = []
    for p in root.rglob("*.txt"):
        if p.name.endswith("_raw.txt"):
            continue
        txt_files.append(p)
    print(f"[*] 找到 {len(txt_files)} 个转录 txt 文件")

    word_freq = Counter()
    word_files = defaultdict(set)
    word_context = {}
    raw_to_corrected = Counter()  # (raw_word -> chosen replacement) cross-file

    for i, txt_path in enumerate(txt_files, 1):
        if i % 20 == 0 or i == len(txt_files):
            print(f"  [{i}/{len(txt_files)}] {txt_path.name}")
        try:
            text = txt_path.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            print(f"  [!] 读取失败 {txt_path}: {e}")
            continue

        # 短路径
        try:
            rel = txt_path.relative_to(root).as_posix()
        except ValueError:
            rel = txt_path.as_posix()

        seen_in_file = set()
        for w in tokenize(text):
            if not is_candidate(w):
                continue
            word_freq[w] += 1
            if w not in seen_in_file:
                word_files[w].add(rel)
                seen_in_file.add(w)
            if w not in word_context:
                ctx = find_context(text, w)
                if ctx:
                    word_context[w] = ctx

    print(f"[*] 累计独立候选词: {len(word_freq)}, 总词次: {sum(word_freq.values())}")

    # 筛选可疑
    suspicious = []
    for word, freq in word_freq.most_common():
        if freq < min_freq:
            break  # most_common 已排序
        if word in KNOWN_CORRECT:
            continue
        in_jieba = word in JIEBA_DICT
        dental = has_dental_root(word)
        # 核心标准：必须不在 jieba 词典（OOV 才有可能是误识别）
        if in_jieba:
            continue
        # 过滤掉已知"错字"（已在字典里会被替换掉）
        if word in KNOWN_WRONG:
            continue
        # 必须满足之一才算"可疑"，否则大概率是普通口语词：
        #   1) 含口腔字根
        #   2) 含已知错字映射中出现过的字符（Whisper 常见同音误识别字）
        has_known_wrong_char = any(c in CHAR_HINTS for c in word)
        if not (dental or has_known_wrong_char):
            continue
        suspicious.append({
            "word": word,
            "frequency": freq,
            "in_jieba_dict": in_jieba,
            "has_dental_root": dental,
            "files_appeared": sorted(word_files[word])[:5],
            "files_count": len(word_files[word]),
            "context_examples": [word_context.get(word, "")],
            "suggested_corrections": suggest_corrections(word),
            "confidence": "high" if dental and not in_jieba else ("medium" if dental or not in_jieba else "low"),
        })

    suspicious.sort(key=lambda x: (-x["frequency"], x["word"]))
    suspicious = suspicious[:top_n]

    return {
        "scanned_at": date.today().isoformat(),
        "root": str(root),
        "tokenizer": "jieba" if USE_JIEBA else "sliding-window",
        "total_files": len(txt_files),
        "total_words": sum(word_freq.values()),
        "min_freq": min_freq,
        "suspicious_words": suspicious,
    }


# ---- 简单的纠正候选生成 ----
# 同音/形近：基于 POST_CORRECTIONS 已知的"错->正"模式做字级映射
CHAR_HINTS = defaultdict(set)
for wrong, correct in POST_CORRECTIONS:
    if len(wrong) == len(correct):
        for cw, cc in zip(wrong, correct):
            if cw != cc:
                CHAR_HINTS[cw].add(cc)


def suggest_corrections(word: str):
    """基于已知错->正字符映射生成候选。"""
    candidates = set()
    chars = list(word)
    for i, ch in enumerate(chars):
        if ch in CHAR_HINTS:
            for repl in CHAR_HINTS[ch]:
                cand = "".join(chars[:i] + [repl] + chars[i+1:])
                candidates.add(cand)
    # 优先返回包含口腔字根的候选
    ranked = sorted(candidates, key=lambda c: (not has_dental_root(c), c))
    return ranked[:5]


def main():
    ap = argparse.ArgumentParser(description="扫描转录文件中的可疑错字")
    ap.add_argument("--root", default="H:/线上课", help="转录文件根目录")
    ap.add_argument("--min-freq", type=int, default=5, help="最小出现频率")
    ap.add_argument("--top", type=int, default=200, help="最多输出多少条")
    ap.add_argument("--output", default=str(SCRIPT_DIR / "suspicious_words_review.json"))
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[!] 根目录不存在: {root}")
        sys.exit(1)

    result = scan(root, args.min_freq, args.top)

    out = Path(args.output)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] 已写入: {out}")
    print(f"     可疑词数(已截断): {len(result['suspicious_words'])}")
    print("\nTop 20:")
    for i, w in enumerate(result["suspicious_words"][:20], 1):
        sug = ", ".join(w["suggested_corrections"]) or "-"
        print(f"  {i:2}. {w['word']}  freq={w['frequency']:<4} conf={w['confidence']:<6} 建议: {sug}")


if __name__ == "__main__":
    main()
