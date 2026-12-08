import numpy as np
from PIL import Image


def _shift(img, dy, dx):
    """Move the picture by dy, dx pixels without wrapping around the edges."""
    h, w = img.shape
    out = np.zeros_like(img)
    out[max(dy, 0):min(h, h + dy), max(dx, 0):min(w, w + dx)] = \
        img[max(-dy, 0):min(h, h - dy), max(-dx, 0):min(w, w - dx)]
    return out


def preprocess(canvas_rgba, box=20, threshold=0.1):
    """canvas_rgba: 280x280x4 array from the drawing pad.
    Returns a 28x28 float image (0-1), or None if nothing was drawn.
    box = how big the character is inside the 28x28 frame."""
    img = canvas_rgba[:, :, :3].astype(np.float32).mean(axis=2) / 255.0

    ys, xs = np.where(img > threshold)
    if len(ys) == 0:
        return None
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]   # 1. crop tightly

    h, w = img.shape
    scale = box / max(h, w)                                    # 2. shrink, keep shape
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    small = Image.fromarray((img * 255).astype(np.uint8)).resize((new_w, new_h), Image.BILINEAR)
    small = np.asarray(small, dtype=np.float32) / 255.0

    out = np.zeros((28, 28), dtype=np.float32)                 # 3. put in the middle
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    out[top:top + new_h, left:left + new_w] = small

    total = out.sum()                                          # 4. center of weight
    cy = (out.sum(axis=1) * np.arange(28)).sum() / total
    cx = (out.sum(axis=0) * np.arange(28)).sum() / total
    return _shift(out, int(round(13.5 - cy)), int(round(13.5 - cx)))