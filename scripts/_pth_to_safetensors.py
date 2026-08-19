"""把 convert_lit_checkpoint 产出的 model.pth 转成 model.safetensors，供 vLLM 加载。"""
import sys
import torch
from safetensors.torch import save_file

hf_dir = sys.argv[1]
print(f"Loading {hf_dir}/model.pth ...")
state = torch.load(f"{hf_dir}/model.pth", map_location="cpu")
print(f"Saving {hf_dir}/model.safetensors ...")
save_file(state, f"{hf_dir}/model.safetensors")
print("Done.")
