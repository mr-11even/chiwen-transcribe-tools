"""
用最新的 POST_CORRECTIONS 词典重新处理所有 _raw.txt 文件
生成新的纠正后文本，无需重新跑 Whisper

用法:
    python reprocess_raw.py "H:/线上课/张林课程输出/"
"""

import os
import sys
from pathlib import Path

# 导入转写脚本中的后处理函数和词典
from transcribe_video import post_process_text, POST_CORRECTIONS


def reprocess_directory(root_dir: str):
    """递归查找所有 _raw.txt 并用最新词典重新处理"""
    raw_files = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.endswith("_raw.txt"):
                raw_files.append(os.path.join(dirpath, fname))

    if not raw_files:
        print(f"未找到 _raw.txt 文件: {root_dir}")
        return

    print(f"找到 {len(raw_files)} 个 _raw.txt 文件")
    print(f"当前词典共 {len(POST_CORRECTIONS)} 条替换规则\n")

    updated_count = 0
    for i, raw_path in enumerate(sorted(raw_files), 1):
        # 读取原始文本
        with open(raw_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        # 应用最新后处理
        corrected_text = post_process_text(raw_text)

        # 输出到同目录下（去掉 _raw 后缀）
        base_name = os.path.basename(raw_path).replace("_raw.txt", ".txt")
        corrected_path = os.path.join(os.path.dirname(raw_path), base_name)

        # 检查是否有变化
        if os.path.exists(corrected_path):
            with open(corrected_path, "r", encoding="utf-8") as f:
                old_corrected = f.read()
            if old_corrected == corrected_text:
                print(f"  {i:3d}. [无变化] {base_name}")
                continue

        with open(corrected_path, "w", encoding="utf-8") as f:
            f.write(corrected_text)

        # 统计纠正数
        diff_count = sum(1 for a, b in zip(raw_text.split("\n"), corrected_text.split("\n")) if a != b)
        print(f"  {i:3d}. [已更新] {base_name} ({diff_count} 行有变化)")
        updated_count += 1

    print(f"\n完成! 更新了 {updated_count}/{len(raw_files)} 个文件")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python reprocess_raw.py <目录路径>")
        sys.exit(1)
    reprocess_directory(sys.argv[1])
