#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stack multiple 2D TIFF images into a 3D volume with optional in-plane alignment.
Features:
- File discovery and numeric-suffix sorting
- Grayscale conversion for RGB/Multichannel inputs
- Phase correlation alignment (integer-pixel) with zero-padding
- Optional running-reference alignment to reduce drift
- Optional max-shift rejection guard
- Save 3D volume TIFF and three-direction MIPs (XY/Z, XZ, YZ)
- Optional export of per-slice shifts to CSV

Dependencies: numpy, tifffile (no extra deps required)
Optional (not used by default): scikit-image / scipy for sub-pixel warping
"""

import os
import re
import csv
import argparse
from typing import List, Tuple, Sequence, Optional

import numpy as np
import tifffile as tiff


# --------------------------
# Defaults
# --------------------------
DEFAULT_INPUT_DIR = r"C:\Users\walter\OneDrive\桌面\中興碩士\計畫\3dimage\Cys-21_w2X-light-513-17 EM594 LP"
DEFAULT_OUTPUT = None  # if None, derive from input folder name


# --------------------------
# Utilities: file finding & sorting
# --------------------------
_NUM_RE = re.compile(r"(\d+)(?!.*\d)")  # last number in the string (numeric suffix)


def _numeric_suffix_or_none(name: str) -> Optional[int]:
    m = _NUM_RE.search(name)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def find_tifs_sorted(input_dir: str) -> List[str]:
    """
    Find .tif/.tiff files in input_dir and sort by numeric suffix if present,
    otherwise lexicographically. Returns absolute paths.
    """
    exts = {".tif", ".tiff"}
    files = []
    for fn in os.listdir(input_dir):
        ext = os.path.splitext(fn)[1].lower()
        if ext in exts:
            files.append(os.path.join(input_dir, fn))
    if not files:
        raise FileNotFoundError(f"No TIF/TIFF files found in: {input_dir}")

    def sort_key(p: str):
        base = os.path.basename(p)
        num = _numeric_suffix_or_none(base)
        # Sort by (has_num, num, base)
        # has_num False -> 1; True -> 0 so that with number comes first
        return (0 if num is not None else 1, num if num is not None else 0, base.lower())

    files.sort(key=sort_key)
    return files


# --------------------------
# Image preprocessing
# --------------------------
def to_grayscale_2d(arr: np.ndarray) -> np.ndarray:
    """
    Convert various image shapes to 2D grayscale:
    - (H, W): already 2D, return as-is
    - (H, W, C): convert with luminance weights if C>=3, else mean
    - (Z, H, W) or (H, W, Z): if a multipage image sneaks in, take the first plane
    """
    if arr.ndim == 2:
        return arr

    if arr.ndim == 3:
        # Heuristics: if channels last with small C (<=4)
        h, w, c = arr.shape
        if c <= 4 and min(h, w) > c:
            # channels-last
            if c >= 3:
                # RGB to gray (ITU-R BT.601 weights)
                r = arr[..., 0].astype(np.float32)
                g = arr[..., 1].astype(np.float32)
                b = arr[..., 2].astype(np.float32)
                y = 0.2989 * r + 0.5870 * g + 0.1140 * b
                return y.astype(arr.dtype)
            else:
                # 1 or 2 channels → mean
                return np.mean(arr, axis=-1).astype(arr.dtype)
        else:
            # Likely (Z, H, W) or (H, W, Z) multipage; take first page-like axis
            # Prefer shape (Z, H, W)
            if h < w and h < arr.shape[-1]:
                # Assume first dim is Z
                return arr[0, ...]
            # Else assume last dim is Z
            return arr[..., 0]

    # Fallback: squeeze to 2D if possible
    squeezed = np.squeeze(arr)
    if squeezed.ndim == 2:
        return squeezed
    raise ValueError(f"Unsupported image shape for grayscale conversion: {arr.shape}")


# --------------------------
# Alignment: phase correlation (integer-pixel)
# --------------------------
def phase_correlation_shift(ref: np.ndarray, img: np.ndarray) -> Tuple[int, int]:
    """
    Estimate integer-pixel (dy, dx) shift aligning img to ref using phase correlation.
    Return shift such that: aligned = shift_with_padding(img, dy, dx)
    """
    a = ref.astype(np.float32)
    b = img.astype(np.float32)
    a -= a.mean()
    b -= b.mean()

    # 2D FFT (use rfft2 since inputs are real)
    Fa = np.fft.rfft2(a)
    Fb = np.fft.rfft2(b)
    R = Fa * np.conj(Fb)
    denom = np.abs(R)
    denom[denom == 0] = 1e-12
    R /= denom
    r = np.fft.irfft2(R, s=a.shape)

    # Peak location
    peak = np.unravel_index(np.argmax(r), r.shape)
    peak_y, peak_x = int(peak[0]), int(peak[1])

    # Convert to signed shift
    H, W = a.shape
    if peak_y > H // 2:
        peak_y -= H
    if peak_x > W // 2:
        peak_x -= W

    dy, dx = peak_y, peak_x
    return dy, dx


def _parabolic_offset(v_minus: float, v_0: float, v_plus: float) -> float:
    """Compute subpixel peak offset using 3-point parabolic interpolation.
    Returns delta in [-0.5, 0.5] where final peak position = 0 + delta.
    """
    denom = (v_minus - 2 * v_0 + v_plus)
    if denom == 0:
        return 0.0
    delta = 0.5 * (v_minus - v_plus) / denom
    # Clamp to a reasonable range to avoid crazy values when surface is flat/noisy
    if delta > 0.5:
        delta = 0.5
    elif delta < -0.5:
        delta = -0.5
    return float(delta)


def phase_correlation_shift_subpixel(ref: np.ndarray, img: np.ndarray) -> Tuple[int, int, float, float]:
    """
    Estimate integer-pixel shift and subpixel-refined shift aligning img to ref using phase correlation.
    Returns (dy_int, dx_int, dy_float, dx_float), where dy_float/dx_float are the refined
    alignment shifts in pixels (can be fractional), and dy_int/dx_int are the integer shifts
    actually used for padding-based alignment.
    """
    a = ref.astype(np.float32)
    b = img.astype(np.float32)
    a -= a.mean()
    b -= b.mean()

    Fa = np.fft.rfft2(a)
    Fb = np.fft.rfft2(b)
    R = Fa * np.conj(Fb)
    denom = np.abs(R)
    denom[denom == 0] = 1e-12
    R /= denom
    r = np.fft.irfft2(R, s=a.shape)

    H, W = a.shape
    peak = np.unravel_index(np.argmax(r), r.shape)
    py, px = int(peak[0]), int(peak[1])

    # Integer signed shifts
    dy_int, dx_int = py, px
    if dy_int > H // 2:
        dy_int -= H
    if dx_int > W // 2:
        dx_int -= W

    # Subpixel refinement via parabolic fit around the peak (independently in y and x)
    # Guard edges: if on border, fallback to 0.0
    if 0 < py < H - 1:
        v_y_minus = r[py - 1, px]
        v_y_0 = r[py, px]
        v_y_plus = r[py + 1, px]
        dy_delta = _parabolic_offset(v_y_minus, v_y_0, v_y_plus)
    else:
        dy_delta = 0.0

    if 0 < px < W - 1:
        v_x_minus = r[py, px - 1]
        v_x_0 = r[py, px]
        v_x_plus = r[py, px + 1]
        dx_delta = _parabolic_offset(v_x_minus, v_x_0, v_x_plus)
    else:
        dx_delta = 0.0

    dy_float = float(dy_int) + dy_delta
    dx_float = float(dx_int) + dx_delta
    return dy_int, dx_int, dy_float, dx_float


def shift_with_padding(img: np.ndarray, dy: int, dx: int, fill_value=0) -> np.ndarray:
    """
    Shift image by integer (dy, dx) with constant padding (no wrap-around).
    Positive dy => shift down; positive dx => shift right.
    """
    H, W = img.shape
    out = np.full((H, W), fill_value, dtype=img.dtype)

    # Source region
    src_y0 = max(0, -dy)
    src_y1 = min(H, H - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(W, W - dx)

    # Destination region
    dst_y0 = max(0, dy)
    dst_y1 = min(H, H + dy)
    dst_x0 = max(0, dx)
    dst_x1 = min(W, W + dx)

    if src_y0 < src_y1 and src_x0 < src_x1:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
    return out


def shift_subpixel(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """
    Apply subpixel shift (dy, dx) to image using scipy.ndimage.shift if available,
    otherwise try OpenCV warpAffine; finally fall back to integer padding shift.
    Positive dy => shift down; positive dx => shift right.
    """
    # Try SciPy first
    try:
        import scipy.ndimage as ndi  # type: ignore
        arr = img.astype(np.float32, copy=False)
        shifted = ndi.shift(arr, shift=(dy, dx), order=1, mode="constant", cval=0.0, prefilter=True)
        if np.issubdtype(img.dtype, np.integer):
            info = np.iinfo(img.dtype)
            shifted = np.clip(shifted, info.min, info.max).astype(img.dtype, copy=False)
        else:
            shifted = shifted.astype(img.dtype, copy=False)
        return shifted
    except Exception:
        pass

    # Try OpenCV
    try:
        import cv2  # type: ignore
        H, W = img.shape
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return shifted
    except Exception:
        pass

    # Fallback to integer shift
    return shift_with_padding(img, int(round(dy)), int(round(dx)))


def align_slices(
    slices: List[np.ndarray],
    ref_index: int = 0,
    running_ref: bool = False,
    max_shift: int = 0,
    use_subpixel: bool = False,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]], List[Tuple[float, float]]]:
    """
    Align list of 2D images to a reference using phase correlation.
    If running_ref=True, each slice aligns to the previous aligned slice (helps with drift).
    If max_shift>0 and estimated |dy| or |dx| exceeds it, the integer shift is rejected and (0,0) is used.

    Returns:
        aligned_slices: List[np.ndarray]
        shifts: List[Tuple[int, int]] where shifts[i] = (dy_applied, dx_applied) for slice i
        subpixel_estimates: List[Tuple[float, float]] where entry is the subpixel-refined alignment
            shift estimate (dy_float, dx_float). This is NOT clipped by max_shift and may be fractional.
    """
    assert len(slices) > 0
    aligned = [None] * len(slices)  # type: ignore
    shifts: List[Tuple[int, int]] = [(0, 0)] * len(slices)
    subpixel_estimates: List[Tuple[float, float]] = [(0.0, 0.0)] * len(slices)

    ref = slices[ref_index]
    aligned[ref_index] = ref.copy()

    # Align slices before ref
    prev = aligned[ref_index]
    for i in range(ref_index - 1, -1, -1):
        if use_subpixel:
            dy_i, dx_i, dy_f, dx_f = phase_correlation_shift_subpixel(prev if running_ref else ref, slices[i])
        else:
            dy_i, dx_i = phase_correlation_shift(prev if running_ref else ref, slices[i])
            dy_f, dx_f = float(dy_i), float(dx_i)
        # Record subpixel estimate (alignment shift, fractional allowed)
        subpixel_estimates[i] = (dy_f, dx_f)
        # Apply max shift gating on integer shift only
        if max_shift > 0 and (abs(dy_i) > max_shift or abs(dx_i) > max_shift):
            dy_i, dx_i = 0, 0
            aligned[i] = slices[i].copy()
        else:
            if use_subpixel:
                aligned[i] = shift_subpixel(slices[i], dy_f, dx_f)
            else:
                aligned[i] = shift_with_padding(slices[i], dy_i, dx_i)
        shifts[i] = (dy_i, dx_i)
        prev = aligned[i] if running_ref else prev

    # Align slices after ref
    prev = aligned[ref_index]
    for i in range(ref_index + 1, len(slices)):
        if use_subpixel:
            dy_i, dx_i, dy_f, dx_f = phase_correlation_shift_subpixel(prev if running_ref else ref, slices[i])
        else:
            dy_i, dx_i = phase_correlation_shift(prev if running_ref else ref, slices[i])
            dy_f, dx_f = float(dy_i), float(dx_i)
        subpixel_estimates[i] = (dy_f, dx_f)
        if max_shift > 0 and (abs(dy_i) > max_shift or abs(dx_i) > max_shift):
            dy_i, dx_i = 0, 0
            aligned[i] = slices[i].copy()
        else:
            if use_subpixel:
                aligned[i] = shift_subpixel(slices[i], dy_f, dx_f)
            else:
                aligned[i] = shift_with_padding(slices[i], dy_i, dx_i)
        shifts[i] = (dy_i, dx_i)
        prev = aligned[i] if running_ref else prev

    # type: ignore for mypy; we ensured every entry is filled
    return aligned, shifts, subpixel_estimates


def save_shifts_csv(shifts: List[Tuple[int, int]], out_csv_path: str, filenames: List[str],
                    subpixel_estimates: Optional[List[Tuple[float, float]]] = None):
    """
    Save per-slice drift and applied alignment shift.
    dy, dx columns represent the slice's original drift relative to the reference (positive = down/right).
    dy_applied, dx_applied columns represent the shift actually applied to align the slice (integers).
    dy_sub, dx_sub columns represent subpixel-refined drift estimates (floats), positive = original below/right.
    """
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "filename", "dy", "dx", "dy_applied", "dx_applied", "dy_sub", "dx_sub"])
        for i, (dy_applied, dx_applied) in enumerate(shifts):
            dy_drift = -dy_applied
            dx_drift = -dx_applied
            if subpixel_estimates is not None:
                dy_f_align, dx_f_align = subpixel_estimates[i]
                dy_sub = -dy_f_align
                dx_sub = -dx_f_align
            else:
                dy_sub = ""
                dx_sub = ""
            w.writerow([i, os.path.basename(filenames[i]), dy_drift, dx_drift, dy_applied, dx_applied, dy_sub, dx_sub])


# --------------------------
# Saving: volume & MIPs
# --------------------------
def save_volume_and_mips(volume: np.ndarray, out_path: str, save_mips: bool = False):
    """
    Save 3D volume to TIFF and also save three MIPs: XY (Z-projection), XZ, YZ.
    The MIP files share the same base name with suffixes: _mip_xy.tif, _mip_xz.tif, _mip_yz.tif
    """
    base, ext = os.path.splitext(out_path)
    if ext == "":
        out_path = base + ".tif"

    # Save 3D volume
    tiff.imwrite(out_path, volume, photometric="minisblack", compression="zlib")
    print(f"[OK] Saved volume: {out_path} (shape={volume.shape}, dtype={volume.dtype})")

    if not save_mips:
        return

    # MIPs
    # XY: max projection along Z (axis=0) → (H, W)
    mip_xy = np.max(volume, axis=0)

    # XZ: max along Y (axis=1) → (Z, W)
    mip_xz = np.max(volume, axis=1)  # result shape: (Z, W)

    # YZ: max along W (axis=2) after swapping axes to (Z, H) or do directly:
    mip_yz = np.max(volume, axis=2)  # result shape: (Z, H)

    tiff.imwrite(base + "_mip_xy.tif", mip_xy, photometric="minisblack", compression="zlib")
    tiff.imwrite(base + "_mip_xz.tif", mip_xz, photometric="minisblack", compression="zlib")
    tiff.imwrite(base + "_mip_yz.tif", mip_yz, photometric="minisblack", compression="zlib")
    print(f"[OK] Saved MIPs: {base + '_mip_xy.tif'}, {base + '_mip_xz.tif'}, {base + '_mip_yz.tif'}")


# --------------------------
# Main
# --------------------------
def main():
    parser = argparse.ArgumentParser(description="Stack TIFs to 3D by numeric suffix and export 3D TIFF and MIPs.")
    parser.add_argument("--input-dir", required=False, default=DEFAULT_INPUT_DIR,
                        help="Directory containing 2D slice .tif/.tiff files")
    parser.add_argument("--output", required=False, default=DEFAULT_OUTPUT,
                        help="Output 3D TIFF path (filename included). If omitted, derive from input folder name.")
    # Alignment options
    # Default: alignment ON; use --no-align to disable
    parser.add_argument("--align", dest="align", action="store_true", default=True,
                        help="Enable in-plane alignment via phase correlation (integer-pixel) [default]")
    parser.add_argument("--no-align", dest="align", action="store_false",
                        help="Disable in-plane alignment")
    # Subpixel estimation options
    # Default: subpixel ON; use --no-subpixel to disable
    parser.add_argument("--subpixel", dest="subpixel", action="store_true", default=True,
                        help="Enable subpixel drift estimation and apply subpixel alignment (dy_sub, dx_sub) [default]")
    parser.add_argument("--no-subpixel", dest="subpixel", action="store_false",
                        help="Disable subpixel drift estimation")
    parser.add_argument("--ref-index", type=int, default=0,
                        help="Reference slice index (0-based); slices align to this slice")
    parser.add_argument("--running-ref", action="store_true",
                        help="Use previous aligned slice as the reference for the next one (reduces drift)")
    parser.add_argument("--max-shift", type=int, default=0,
                        help="Reject |dy| or |dx| > max_shift (0 = no limit, accept all)")
    parser.add_argument("--save-shifts", dest="save_shifts", action="store_true", default=True,
                        help="Save per-slice drift CSV (dy, dx; positive means slice originally below/right of reference), applied integer shifts (dy_applied, dx_applied), and subpixel drift estimates (dy_sub, dx_sub) [default]")
    parser.add_argument("--no-save-shifts", dest="save_shifts", action="store_false",
                        help="Do not save shifts CSV")
    # MIPs saving option (default OFF)
    parser.add_argument("--save-mips", dest="save_mips", action="store_true", default=False,
                        help="Save three MIPs: _mip_xy.tif, _mip_xz.tif, _mip_yz.tif [default: OFF]")

    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    files = find_tifs_sorted(input_dir)
    print(f"Found {len(files)} files.")

    # Derive output path if not provided
    if args.output is None:
        folder_name = os.path.basename(os.path.normpath(input_dir))
        parent = os.path.dirname(os.path.normpath(input_dir))
        out_path = os.path.join(parent, f"{folder_name}_stack.tif")
    else:
        out_path = os.path.abspath(args.output)

    # Load as grayscale 2D slices
    slices: List[np.ndarray] = []
    for f in files:
        arr = tiff.imread(f)
        arr = to_grayscale_2d(arr)
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        slices.append(arr)
    print(f"Loaded {len(slices)} slices. Each slice shape={slices[0].shape}, dtype={slices[0].dtype}")

    # Alignment (optional)
    shifts: List[Tuple[int, int]] = [(0, 0)] * len(slices)
    if args.align:
        ref_idx = max(0, min(args.ref_index, len(slices) - 1))
        print(f"Running alignment: reference index={ref_idx}, running_ref={args.running_ref}, max_shift={args.max_shift}")
        slices, shifts, subpix = align_slices(
            slices,
            ref_index=ref_idx,
            running_ref=args.running_ref,
            max_shift=args.max_shift,
            use_subpixel=args.subpixel,
        )
        print("Alignment completed.")
        if args.save_shifts:
            base, _ = os.path.splitext(out_path)
            csv_path = base + "_shifts.csv"
            save_shifts_csv(shifts, csv_path, files, subpixel_estimates=subpix)
            print(f"[OK] Saved shifts CSV: {csv_path}")

    # Stack into volume: (Z, H, W)
    # Optionally, you can cast to a uniform dtype (e.g., uint16) if required by downstream tools.
    # Here we preserve the dtype of the inputs.
    volume = np.stack(slices, axis=0)

    # Save
    save_volume_and_mips(volume, out_path, save_mips=args.save_mips)


if __name__ == "__main__":
    main()
