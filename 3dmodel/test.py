# test_shap_e.py
import shap_e, pathlib, sys
print("shap_e path =", pathlib.Path(shap_e.__file__).parent)

from shap_e.models import load_model      # <── 這裡不該再報錯
m = load_model("transmitter", device="cpu")
print("load_model OK →", type(m))
