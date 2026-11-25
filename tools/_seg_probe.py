import os, time
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

NAME = "nvidia/segformer-b0-finetuned-ade-512-512"
t0 = time.time()
proc = AutoImageProcessor.from_pretrained(NAME)
model = SegformerForSemanticSegmentation.from_pretrained(NAME).to("cuda").eval()
print("loaded", NAME, "in", round(time.time()-t0, 1), "s")
labels = model.config.id2label
keys = ("person", "dog", "cat", "grass", "tree", "sky", "wall", "floor", "earth", "fence", "building", "road", "plant", "mountain", "water", "clothing")
print({i: n for i, n in labels.items() if any(k in n.lower() for k in keys)})

for path in ["tests/real/shirt.jpg", "tests/real/family6.jpg", "tests/real/tshirt.jpg"]:
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to("cuda")
    with torch.no_grad():
        logits = model(**inputs).logits
    up = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    pred = up.argmax(1)[0].cpu().numpy()
    subj_ids = [i for i, n in labels.items() if n.lower() in {"person", "dog", "cat", "horse", "sheep", "cow", "bird"}]
    mask = np.isin(pred, subj_ids).astype(np.uint8)
    print(path, "subject px", int(mask.sum()), "classes", {labels[i]: int((pred == i).sum()) for i in np.unique(pred) if (pred == i).mean() > 0.01})
    overlay = bgr.copy()
    overlay[mask > 0] = (0.45 * overlay[mask > 0] + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
    h, w = bgr.shape[:2]
    s = min(1.0, 900 / max(h, w))
    cv2.imwrite(f".tmp_seg_{os.path.basename(path).split('.')[0]}.png", cv2.resize(overlay, None, fx=s, fy=s))
