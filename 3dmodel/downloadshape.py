from pathlib import Path
from shap_e.models.download import load_model

# 建立本地資料夾只是為了存放其他東西，
# Shap-E 的模型檔還是會跑到預設路徑。
cache_dir = Path("model_cache")
cache_dir.mkdir(exist_ok=True)

# 只下載模型，不執行推理
load_model("transmitter", device="cpu")
load_model("image300M",   device="cpu")

print("✅ 所有預訓練模型已下載至預設快取目錄")
