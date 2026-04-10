# 圖像轉3D網格工具 (img2mesh)

這個工具可以將單個RGB圖像轉換為帶紋理的3D網格模型（OBJ + MTL格式），並生成旋轉預覽GIF。

## 功能特點

- 自動移除圖像背景
- 使用OpenAI的Shap-E模型生成3D網格
- 支持GPU加速（可選）
- 生成標準OBJ和MTL文件
- 創建360度旋轉預覽GIF

## 安裝

1. 確保您已安裝Python 3.11
2. 安裝所需依賴：

```bash
pip install -r requirements.txt
```

## 使用方法

基本用法：

```bash
python img2mesh.py --img 圖像路徑.jpg
```

使用GPU加速（如果可用）：

```bash
python img2mesh.py --img cat.jpg --cuda
```

## 輸出文件

- `output.obj` - 3D網格模型（OBJ格式）
- `output.mtl` - 材質文件
- `preview.gif` - 360度旋轉預覽GIF

## 已知限制

- **複雜背景**：雖然腳本嘗試自動移除背景，但對於複雜背景的圖像，背景移除效果可能不理想。最好使用簡單背景的圖像。
- **細長結構**：Shap-E模型對於細長結構（如動物尾巴、細長的肢體等）的重建效果可能不佳。
- **紋理細節**：生成的紋理可能無法完全捕捉原始圖像中的細節。
- **記憶體需求**：處理高解析度圖像或使用GPU時可能需要較大的記憶體。如果遇到記憶體不足，腳本會嘗試切換到CPU處理。
- **處理時間**：在CPU上運行時，處理時間可能較長，特別是在生成3D網格和渲染GIF階段。

## 環境要求

- Python 3.11
- CUDA 11.8（可選，用於GPU加速）
- 詳細依賴請參見`requirements.txt`