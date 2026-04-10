import argparse
import os
import re
from typing import List, Tuple

import numpy as np
import tifffile as tiff

# ========== 使用者可在此設定預設路徑（不想每次打參數時，可直接改這兩行） ==========
# 輸入資料夾（放多張 .tif 切片）
DEFAULT_INPUT_DIR = r"c:\Users\walter\OneDrive\桌面\中興碩士\計畫\3dimage\Cys-06_w2X-light-476-35 EM594 LP"
# 輸出 3D multi-page TIFF（含完整檔名，留空字串則自動以資料夾名加 _stack.tif）
DEFAULT_OUTPUT = ""
# ======================================================================================


def extract_suffix_num(filename: str) -> int:
    base = os.path.basename(filename)
    m = re.search(r"(\d+)(?=\.[Tt][Ii][Ff]{1,2}$)", base)
    return int(m.group(1)) if m else 10**12


def find_tifs_sorted(input_dir: str) -> List[str]:
    files = [os.path.join(input_dir, n) for n in os.listdir(input_dir) if n.lower().endswith((".tif", ".tiff"))]
    files.sort(key=extract_suffix_num)
    return files


def to_grayscale_2d(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        rgb = arr[..., :3].astype(np.float32)
        gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(arr.dtype)
        return gray
    raise ValueError(f"Unsupported image shape: {arr.shape}")


def ensure_same_shape(files: List[str]) -> Tuple[Tuple[int, ...], List[Tuple[str, Tuple[int, ...]]]]:
    if not files:
        raise ValueError("No .tif found.")
    first = tiff.imread(files[0])
    first = to_grayscale_2d(first)
    target_shape = first.shape
    mismatches = []
    for f in files[1:]:
        arr = tiff.imread(f)
        arr = to_grayscale_2d(arr)
        if arr.shape != target_shape:
            mismatches.append((f, arr.shape))
    return target_shape, mismatches


def load_stack(files: List[str]) -> np.ndarray:
    slices = []
    for f in files:
        arr = tiff.imread(f)
        arr = to_grayscale_2d(arr)
        slices.append(arr)
    volume = np.stack(slices, axis=0)
    return volume


def save_volume_and_mip(volume: np.ndarray, out_path: str):
    tiff.imwrite(out_path, volume, photometric='minisblack')
    mip = volume.max(axis=0)
    base, ext = os.path.splitext(out_path)
    mip_path = f"{base}_mip{ext}"
    tiff.imwrite(mip_path, mip, photometric='minisblack')
    print(f"Saved stack: {out_path}")
    print(f"Saved MIP: {mip_path}")


def main():
    parser = argparse.ArgumentParser(description="Stack TIFs to 3D by numeric suffix and export 3D TIFF and MIP.")
    parser.add_argument("--input-dir", required=False, default=DEFAULT_INPUT_DIR, help="Directory containing slice .tif files")
    parser.add_argument("--output", required=False, default=DEFAULT_OUTPUT, help="Output 3D TIFF path (filename included)")
    args = parser.parse_args()

    # 若參數沒提供，改用程式內預設。若兩者都為空，再提示輸入。
    input_dir = args.input_dir or DEFAULT_INPUT_DIR
    output_path_cli = args.output or DEFAULT_OUTPUT

    if not input_dir:
        input_dir = input("請輸入切片資料夾路徑: ").strip().strip('"')

    if not os.path.isdir(input_dir):
        raise SystemExit(f"Input dir not found: {input_dir}")

    files = find_tifs_sorted(input_dir)
    if not files:
        raise SystemExit("No .tif in dir.")

    print(f"Found {len(files)} images.")
    print(f"First(sorted): {os.path.basename(files[0])}")
    print(f"Last(sorted): {os.path.basename(files[-1])}")

    _, mismatches = ensure_same_shape(files)
    if mismatches:
        print("Mismatched shapes vs first:")
        for f, sh in mismatches:
            print(f" - {os.path.basename(f)} -> {sh}")
        raise SystemExit("Please fix size mismatch.")

    volume = load_stack(files)
    print(f"Volume shape: {volume.shape}, dtype: {volume.dtype}")

    if output_path_cli:
        out_path = output_path_cli
    else:
        folder_name = os.path.basename(os.path.normpath(input_dir))
        parent = os.path.dirname(os.path.normpath(input_dir))
        out_path = os.path.join(parent, f"{folder_name}_stack.tif")

    save_volume_and_mip(volume, out_path)


if __name__ == "__main__":
    main()