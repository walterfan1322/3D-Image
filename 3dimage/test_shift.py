import os
import tifffile as tiff
import numpy as np
from stack_to_3D_with_correlation import shift_with_padding

# === Step 1: Load one of your slices ===
img_path = r"C:\Users\walter\OneDrive\桌面\中興碩士\計畫\3dimage\Cys-06_w1X-light-390-18 EM582-75\Cys-06_w1X-light-390-18 EM582-7502.tif"
img = tiff.imread(img_path)
print("Original shape:", img.shape)

# === Step 2: Make a shifted copy ===
dy, dx = 10, 20   # shift down 10 px, right 20 px
shifted = shift_with_padding(img, dy, dx, fill_value=0)

# === Step 3: Save original + shifted into a temp folder ===
out_dir = "test_shift_slices"
os.makedirs(out_dir, exist_ok=True)

tiff.imwrite(os.path.join(out_dir, "slice1.tif"), img)
tiff.imwrite(os.path.join(out_dir, "slice2_shifted.tif"), shifted)

print(f"Saved two test images in {out_dir}")

print("\nNext step:")
print(f"Run: python stack_to_3D_with_correlation.py --input-dir {out_dir} --align --save-shifts")
