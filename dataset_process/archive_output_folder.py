from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

try:
    from dataset_process.settings import ARCHIVE_ROOT_DIR, ARCHIVE_SOURCE_DIR, find_latest_directory
except ImportError:
    from settings import ARCHIVE_ROOT_DIR, ARCHIVE_SOURCE_DIR, find_latest_directory


def resolve_default_source_dir() -> Path:
    if ARCHIVE_SOURCE_DIR is not None:
        return ARCHIVE_SOURCE_DIR

    latest_dir = find_latest_directory(ARCHIVE_ROOT_DIR)
    if latest_dir is None:
        raise FileNotFoundError(f"在默认输出目录下没有找到可压缩的文件夹：{ARCHIVE_ROOT_DIR}")
    return latest_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将指定输出文件夹压缩为 zip，便于从 Colab 下载。")
    parser.add_argument("--src", type=Path, default=None, help="要压缩的输出文件夹。默认压缩 output 下最近更新的目录。")
    parser.add_argument("--output", type=Path, default=None, help="输出 zip 路径，默认与源目录同级。")
    return parser.parse_args()


def archive_output_folder(src: Path | None = None, output: Path | None = None) -> Path:
    src = src or resolve_default_source_dir()
    if not src.exists() or not src.is_dir():
        raise ValueError(f"待压缩目录不存在或不是文件夹：{src}")

    output_path = output or src.with_suffix(".zip")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                # 压缩包内保留顶层目录名，下载后解压更直观。
                arcname = Path(src.name) / path.relative_to(src)
                zf.write(path, arcname=arcname.as_posix())

    print(f"压缩完成：{output_path.resolve()}")
    return output_path


def main() -> None:
    args = parse_args()
    archive_output_folder(src=args.src, output=args.output)


if __name__ == "__main__":
    main()
