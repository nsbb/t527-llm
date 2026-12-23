"""보드 이미지 인코더 확인용: home1~6 pixel_values(float32 raw [1,196,1536]) + PC FP32 출력(ref [1,49,1280]). usage: RES=224 python make_vis_test.py MODEL_DIR IMG_DIR OUT_DIR"""
import sys, os, torch, numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
MD, ID, OUT = sys.argv[1:4]; R = int(os.environ.get("RES", "224")); os.makedirs(OUT, exist_ok=True)
proc = AutoProcessor.from_pretrained(MD, trust_remote_code=True); ip = proc.image_processor; ip.size = {"shortest_edge": R * R, "longest_edge": R * R}
model = AutoModelForImageTextToText.from_pretrained(MD, trust_remote_code=True, dtype=torch.float32).eval()
for i in range(1, 7):
    pi = ip(images=[Image.open(f"{ID}/home{i}.jpg").convert("RGB").resize((R, R), Image.BICUBIC)], return_tensors="pt")
    with torch.no_grad():
        y = model.model.get_image_features(pi["pixel_values"].float(), pi["image_grid_thw"]); y = y[0] if isinstance(y, (tuple, list)) else y
    pi["pixel_values"].float().numpy().astype(np.float32).tofile(f"{OUT}/home{i}_in.f32"); y.float().numpy().astype(np.float32).tofile(f"{OUT}/home{i}_ref.f32")
    print(i, tuple(pi["pixel_values"].shape), tuple(y.shape))
