import argparse
import os
import sys
from pathlib import Path

# 允许相对导入模块包（将当前脚本目录加入 sys.path）
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from 模型搭建.无监督学习.模块化代码.main_two_stage import main as run_main

def parse_args():
    parser = argparse.ArgumentParser(description="Run GNN clustering pipeline")
    default_file = BASE_DIR / "模型搭建" / "合并数据编码.xlsx"
    parser.add_argument('-FilePath', type=str, default=str(default_file), help='Excel data file path (.xlsx)')
    parser.add_argument('-Seed', type=int, default=42, help='Random seed')
    parser.add_argument('-NoGridSearch', action='store_true', help='Disable graph param grid search')
    return parser.parse_args()


def main():
    args = parse_args()
    use_grid = not args.NoGridSearch

    # 规范化路径并检查文件存在性，给出更友好的错误信息
    file_path = Path(args.FilePath).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(f"数据文件不存在: {file_path}\n请确认路径是否正确，或使用 -FilePath 指定实际文件。")

    # 将命令行参数传递给主流程
    # - 当 use_grid == False 时, 表示用户希望禁用阶段1的网格搜索 (等同于 run_stage1=False)
    run_main(
        file_path=str(file_path),
        random_state=args.Seed,
        run_stage1=use_grid,
        run_stage2=True,
        output_dir=str(BASE_DIR / 'results')
    )


if __name__ == '__main__':
    main()
