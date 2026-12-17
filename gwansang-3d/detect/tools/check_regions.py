"""부위 나누기 확인 그림: 사진 위에 부위를 색칠하고 이름을 적어요.
실행: .venv/bin/python tools/check_regions.py 사진1.png 사진2.png ... -o diagnostics/regions.png
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from face import landmarks  # noqa: E402
from regions import REGION_KEYS, REGIONS, anchors, palette, region_map  # noqa: E402

FONT = "/Library/Fonts/Arial Unicode.ttf"  # 한글과 한자가 모두 있는 글꼴


def draw(rgb, lm, show_anchors=True):
    rmap, ipd, _ = region_map(lm, rgb.shape)
    pal = palette()
    over = rgb.copy()
    inside = rmap >= 0
    over[inside] = (0.55 * rgb[inside] + 0.45 * pal[rmap[inside]]).astype(np.uint8)
    # 부위 경계선
    edges = cv2.Canny((rmap + 1).astype(np.uint8), 0, 0) > 0
    over[edges] = (255, 255, 255)
    img = Image.fromarray(over)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, max(12, rgb.shape[1] // 70))
    for k in np.unique(rmap[inside]):
        ys, xs = np.nonzero(rmap == k)
        name = REGIONS[REGION_KEYS[k]].hanja
        d.text((xs.mean(), ys.mean()), name, fill=(0, 0, 0), font=font, anchor="mm", stroke_width=2, stroke_fill=(255, 255, 255))
    if show_anchors:
        for _, p in anchors(lm)[0]:
            d.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=(255, 0, 0))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("-o", "--out", default="diagnostics/regions.png")
    ap.add_argument("--size", type=int, default=700)
    a = ap.parse_args()
    tiles = []
    for p in a.images:
        rgb = np.array(Image.open(p).convert("RGB"))
        lm = landmarks(rgb)
        if lm is None:
            print("얼굴 없음:", p)
            continue
        tiles.append(draw(rgb, lm).resize((a.size, a.size)))
    W = Image.new("RGB", (a.size * len(tiles), a.size), "white")
    for i, t in enumerate(tiles):
        W.paste(t, (i * a.size, 0))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    W.save(a.out)
    print("저장:", a.out)


if __name__ == "__main__":
    main()
