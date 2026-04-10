#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
img2mesh.py - 將 RGB 圖像轉換為 3D 網格模型

使用 OpenAI 的 Shap-E image→shape（image300M）、
shape→mesh（transmitter + decoder）模型，
並依賴 Shap-E 預設快取，自動下載並使用預訓練權重，
同時能生成旋轉預覽 GIF。
"""

import argparse
import os

import numpy as np
import torch
import trimesh
import imageio
import cv2
from rembg import remove
from PIL import Image

from shap_e.models.download import load_model, load_config
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.diffusion.sample import sample_latents
from shap_e.util.notebooks import decode_latent_mesh


def setup_args():
    parser = argparse.ArgumentParser(
        description="將 RGB 圖像轉換為 3D 網格模型"
    )
    parser.add_argument(
        "--img", type=str, required=True, help="輸入圖像的路徑"
    )
    parser.add_argument(
        "--cuda", action="store_true",
        help="使用 CUDA 加速（如果可用）"
    )
    return parser.parse_args()


def remove_background(path: str) -> Image.Image:
    """嘗試用 rembg 移除背景，失敗後用 OpenCV GrabCut。"""
    try:
        return remove(Image.open(path))
    except Exception:
        img = cv2.imread(path)
        mask = np.zeros(img.shape[:2], np.uint8)
        rect = (
            img.shape[1] // 4,
            img.shape[0] // 4,
            img.shape[1] // 2,
            img.shape[0] // 2,
        )
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(img, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")
        result = img * mask2[:, :, np.newaxis]
        return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))


def preprocess_image(img: Image.Image, size=(256, 256)) -> Image.Image:
    """重新調整輸入圖像為指定大小。"""
    return img.resize(size, Image.LANCZOS)


def generate_3d_mesh(img: Image.Image, use_cuda: bool) -> trimesh.Trimesh:
    """呼叫 Shap-E 模型將一張 PIL 圖像轉為 trimesh.Trimesh。"""
    device = torch.device("cuda") if use_cuda and torch.cuda.is_available() else torch.device("cpu")
    print(f"使用 {'CUDA' if device.type=='cuda' else 'CPU'} 進行模型推理")

    # shape→mesh 解碼器
    xm      = load_model("transmitter", device=device)
    decoder = load_model("decoder",     device=device)
    # image→shape 模型 + diffusion sampler
    image_model = load_model("image300M", device=device)
    diffusion   = diffusion_from_config(load_config("diffusion"))

    # sample_latents 產生 latent
    with torch.no_grad():
        latents = sample_latents(
            batch_size=1,
            model=image_model,
            diffusion=diffusion,
            guidance_scale=4.0,
            model_kwargs={"images": [img]},
            progress=True,
            clip_denoised=True,
            use_fp16=(device.type == "cuda"),
            use_karras=True,
            karras_steps=256,
            sigma_min=1e-3,
            sigma_max=160,
            s_churn=0,
            device=device,
        )
    latent = latents[0]

    # Decode latent → mesh
    mesh = decode_latent_mesh(xm, latent).tri_mesh()
    return mesh


def export_mesh(mesh, prefix="output"):
    """
    將 shap_e 的 TriMesh 轉成 trimesh.Trimesh，再匯出 OBJ & MTL。
    """
    # 讀頂點
    if hasattr(mesh, "vertices"):
        verts = mesh.vertices
    elif hasattr(mesh, "verts"):
        verts = mesh.verts
    else:
        raise AttributeError("找不到 mesh.vertices 或 mesh.verts")
    # 讀面
    if hasattr(mesh, "faces"):
        faces = mesh.faces
    elif hasattr(mesh, "faces_list"):
        faces = mesh.faces_list
    else:
        raise AttributeError("找不到 mesh.faces 或 mesh.faces_list")
    # 顏色資訊
    kwargs = {"vertex_colors": mesh.vertex_colors} if hasattr(mesh, "vertex_colors") else {}

    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False, **kwargs)
    obj_path = f"{prefix}.obj"
    tm.export(obj_path)  # 自動生成 .mtl
    print(f"網格已匯出為 {obj_path} 及其對應的 .mtl")
    return obj_path


def render_turntable(mesh, out="preview.gif", fps=24, duration=1.0):
    """用 pyrender 渲染 360° 旋轉 GIF（先匯出再讀回）。"""
    print("生成旋轉預覽 GIF…")
    try:
        import pyrender
        import matplotlib.pyplot as plt
    except ImportError:
        print("缺少 pyrender 或 matplotlib，跳過 GIF 生成功能")
        return

    # 1. 暫存 OBJ
    tmp_obj = "__tmp_for_gif.obj"
    try:
        # 若不是標準 trimesh，先透過 export_mesh 轉檔
        if isinstance(mesh, trimesh.Trimesh):
            mesh.export(tmp_obj)
        else:
            export_mesh(mesh, prefix="__tmp_for_gif")
            tmp_obj = "__tmp_for_gif.obj"
    except Exception:
        print("匯出暫存 OBJ 失敗，跳過 GIF。")
        return

    # 2. 讀回標準 trimesh
    try:
        tm = trimesh.load(tmp_obj)
    except Exception:
        print("讀取暫存 OBJ 失敗，跳過 GIF。")
        return

    scene = pyrender.Scene()
    mesh_pyr = pyrender.Mesh.from_trimesh(tm, smooth=False)
    scene.add(mesh_pyr)
    cam = pyrender.PerspectiveCamera(yfov=np.pi / 3)
    cam_node = scene.add(cam, pose=np.eye(4))
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
    scene.add(light, pose=np.eye(4))

    frames = []
    total = int(fps * duration)
    for i in range(total):
        angle = 2 * np.pi * i / total
        pose = np.array([
            [ np.cos(angle), 0, np.sin(angle), 1.5 ],
            [ 0,             1, 0,             0.7 ],
            [ -np.sin(angle),0, np.cos(angle), 1.5 ],
            [ 0,             0, 0,             1   ],
        ])
        scene.set_pose(cam_node, pose=pose)
        r = pyrender.OffscreenRenderer(512, 512)
        color, _ = r.render(scene)
        frames.append(color)
        r.delete()

    imageio.mimsave(out, frames, fps=fps)
    print(f"旋轉預覽 GIF 已保存至 {out}")

    # 清理暫存
    for f in ("__tmp_for_gif.obj", "__tmp_for_gif.mtl"):
        try: os.remove(f)
        except OSError: pass


def render_six_views(mesh, out_dir=".", size=512):
    """渲染六個正交視角（前、後、左、右、上、下）並分別保存為PNG。"""
    try:
        import pyrender
    except ImportError:
        print("缺少 pyrender，跳過六面圖生成功能")
        return

    # 1. 暫存 OBJ
    tmp_obj = "__tmp_for_six.obj"
    try:
        if isinstance(mesh, trimesh.Trimesh):
            mesh.export(tmp_obj)
        else:
            export_mesh(mesh, prefix="__tmp_for_six")
            tmp_obj = "__tmp_for_six.obj"
    except Exception:
        print("匯出暫存 OBJ 失敗，跳過六面圖。")
        return

    try:
        tm = trimesh.load(tmp_obj)
    except Exception:
        print("讀取暫存 OBJ 失敗，跳過六面圖。")
        return

    scene = pyrender.Scene()
    mesh_pyr = pyrender.Mesh.from_trimesh(tm, smooth=False)
    scene.add(mesh_pyr)
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
    scene.add(light, pose=np.eye(4))

    # 六個視角的相機位置與對應檔名
    views = [
        (np.array([[1,0,0,0],[0,1,0,0],[0,0,1,2.5],[0,0,0,1]]), "front.png"),   # 前
        (np.array([[-1,0,0,0],[0,1,0,0],[0,0,-1,2.5],[0,0,0,1]]), "back.png"),   # 後
        (np.array([[0,0,-1,0],[0,1,0,0],[1,0,0,2.5],[0,0,0,1]]), "left.png"),   # 左
        (np.array([[0,0,1,0],[0,1,0,0],[-1,0,0,2.5],[0,0,0,1]]), "right.png"),  # 右
        (np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,2.5],[0,0,0,1]]), "top.png"),    # 上
        (np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,2.5],[0,0,0,1]]), "bottom.png")  # 下
    ]
    cam = pyrender.OrthographicCamera(xmag=1.2, ymag=1.2)
    cam_node = scene.add(cam, pose=np.eye(4))
    r = pyrender.OffscreenRenderer(size, size)
    for pose, fname in views:
        scene.set_pose(cam_node, pose=pose)
        color, _ = r.render(scene)
        imageio.imwrite(os.path.join(out_dir, fname), color)
        print(f"已輸出 {fname}")
    r.delete()
    for f in ("__tmp_for_six.obj", "__tmp_for_six.mtl"):
        try: os.remove(f)
        except OSError: pass


def main():
    args = setup_args()
    print(f"輸入圖像: {args.img}")
    print(f"使用 CUDA: {args.cuda}")

    img_nb = remove_background(args.img)
    img_p  = preprocess_image(img_nb)
    mesh   = generate_3d_mesh(img_p, use_cuda=args.cuda)
    export_mesh(mesh, prefix="output")
    # render_turntable(mesh, out="preview.gif")
    render_six_views(mesh, out_dir=".")
    print("全部完成！")


if __name__ == "__main__":
    main()
