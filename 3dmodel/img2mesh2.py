#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
img2mesh.py - 將 RGB 圖像轉換為 3D 網格模型（多視角 + 後處理強化）

使用 OpenAI 的 Shap-E image→shape（image300M）、shape→mesh（transmitter）模型，
並結合多視角合成、Karras diffusion 參數微調，以及 Open3D 點雲濾波與平滑重建。
"""

import argparse
import os
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch
import trimesh
import open3d as o3d
from PIL import Image
from rembg import remove

from shap_e.models.download import load_model, load_config
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.diffusion.sample import sample_latents
from shap_e.util.notebooks import decode_latent_mesh


def setup_args():
    parser = argparse.ArgumentParser(description="Multi-view 3D mesh generation from RGB images")
    parser.add_argument("--views", nargs="+", required=True,
                        help="多視角輸入圖像路徑，例如: --views view1.jpg view2.jpg view3.jpg")
    parser.add_argument("--cuda", action="store_true",
                        help="使用 CUDA 加速（如果可用）")
    parser.add_argument("--out", default="output", help="輸出檔名前綴")
    return parser.parse_args()


def remove_background(path: str) -> Image.Image:
    """用 rembg 嘗試自動去背，失敗後 fallback 到 OpenCV GrabCut。"""
    try:
        return remove(Image.open(path))
    except Exception:
        img = cv2.imread(path)
        mask = np.zeros(img.shape[:2], np.uint8)
        h, w = img.shape[:2]
        rect = (w//4, h//4, w//2, h//2)
        bgd = np.zeros((1,65), np.float64)
        fgd = np.zeros((1,65), np.float64)
        cv2.grabCut(img, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')
        result = img * mask2[:,:,None]
        return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))


def preprocess_image(img: Image.Image, size=(256, 256)) -> Image.Image:
    """將輸入圖像 resize 為指定大小，回傳 PIL.Image。"""
    return img.resize(size, Image.LANCZOS)


def generate_latents_for_view(img_pil: Image.Image, image_model, diffusion, device, use_fp16):
    """對單張視角執行 sample_latents，回傳一組 latent。"""
    latents = sample_latents(
        batch_size=1,
        model=image_model,
        diffusion=diffusion,
        guidance_scale=8.0,          # 強化條件對齊
        model_kwargs={"images": [img_pil]},
        progress=True,
        clip_denoised=True,
        use_fp16=use_fp16,
        use_karras=True,
        karras_steps=512,            # 增加步數提升細節
        sigma_min=1e-4,              # 更細粒度去噪
        sigma_max=100,               # 適中最大噪聲
        s_churn=40,                  # 中等隨機擾動
        device=device,
    )
    return latents[0]


def merge_and_process_point_clouds(latent_list, transmitter, device):
    """Decode 多組 latent → 合併點雲 → Open3D 後處理 → 回傳 Trimesh。"""
    # 1. decode → raw point clouds
    pcs = []
    for latent in latent_list:
        # 使用官方 decode_latent_mesh 取得 mesh
        mesh = decode_latent_mesh(transmitter, latent)
        verts = np.asarray(mesh.verts.cpu())
        pcs.append(verts)
    combined = np.vstack(pcs)

    # 2. Open3D point cloud 濾波
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(combined))
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    # 3. Alpha-shape 重建 mesh
    mesh_o3d = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha=0.03)
    mesh_o3d = mesh_o3d.filter_smooth_laplacian(number_of_iterations=10)

    # 4. 回轉成 Trimesh
    verts = np.asarray(mesh_o3d.vertices)
    faces = np.asarray(mesh_o3d.triangles)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def export_mesh(mesh: trimesh.Trimesh, prefix: str):
    obj_path = f"{prefix}.obj"
    mesh.export(obj_path)
    print(f"✅ Mesh exported to: {obj_path}")


def main():
    args = setup_args()
    device = torch.device("cuda") if args.cuda and torch.cuda.is_available() else torch.device("cpu")
    use_fp16 = (device.type == "cuda")
    print(f"Device: {device}")

    # 下載並載入模型
    _ = load_model("transmitter", device=device)
    _ = load_model("image300M",   device=device)
    transmitter = load_model("transmitter", device=device)
    image_model = load_model("image300M",   device=device)
    diffusion   = diffusion_from_config(load_config("diffusion"))

    # 多視角處理
    latents = []
    for view_path in args.views:
        print(f"Processing view: {view_path}")
        img = remove_background(view_path)
        tensor = preprocess_image(img)
        lat = generate_latents_for_view(tensor, image_model, diffusion, device, use_fp16)
        latents.append(lat)

    # 合併點雲並後處理
    mesh = merge_and_process_point_clouds(latents, transmitter, device)

    # 匯出
    export_mesh(mesh, prefix=args.out)


if __name__ == "__main__":
    main()
