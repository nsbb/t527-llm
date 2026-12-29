"""이미지 인코더 Acuity calib: 테스트(home1~6)와 겹치지 않는 COCO 사진 → pixel_values npy + dataset.txt. usage: RES=224 python make_vis_calib.py MODEL_DIR IMG_DIR OUT_DIR"""
import sys, os, glob, numpy as np
from PIL import Image
from transformers import AutoProcessor
MD, ID, OUT = sys.argv[1:4]; R = int(os.environ.get("RES", "224")); os.makedirs(OUT, exist_ok=True)
ip = AutoProcessor.from_pretrained(MD, trust_remote_code=True).image_processor; ip.size = {"shortest_edge": R * R, "longest_edge": R * R}
L = []
for f in sorted(glob.glob(f"{ID}/*.jpg")):
    pv = ip(images=[Image.open(f).convert("RGB").resize((R, R), Image.BICUBIC)], return_tensors="pt")["pixel_values"].numpy().astype(np.float32)[None]
    p = os.path.abspath(f"{OUT}/{os.path.basename(f)[:-4]}.npy"); np.save(p, pv); L.append(p)
open(f"{OUT}/dataset.txt", "w").write("\n".join(L) + "\n"); print(len(L), pv.shape)
