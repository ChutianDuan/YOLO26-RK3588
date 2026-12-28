#!/usr/bin/python3
"""2026 年 10 月固定目录的汇总器已经归档。当前实验使用统一 CLI。"""
import sys


if __name__ == "__main__":
    print(__doc__)
    print("bash scripts/dev.sh lab history")
    print("bash scripts/dev.sh lab export RUN_ID --format md --output report.md")
    if not any(arg in {"-h", "--help"} for arg in sys.argv[1:]):
        sys.exit("本命令未生成报告。请在项目根目录按上面的命令选择实验。")
