"""얼굴 사진 한 장 → 주름·점 찾기 → 관상 부위로 바꾸기 → 그림과 보고서.

실행: .venv/bin/python detect.py 사진.jpg
      (선택) --wrinkle-model runs/wrinkle_r34/best.pt  --mole-model runs/mole/best.pt
결과: results/<사진이름>/figure.png, report.json, summary.txt

순서
1. 사진을 FFHQ 방식으로 돌리고 잘라 1024×1024로 맞춰요 (face.align). 모델이 학습한 얼굴 크기와 같게.
2. 얼굴 점 478개로 부위 지도를 만들어요 (regions.region_map).
3. 머리카락·눈·눈썹·입술·콧구멍은 빼요. 머리카락 가닥, 눈썹 털, 입술 경계, 콧구멍 그림자가
   주름·점으로 잘못 잡히기 쉬워서예요.
4. 주름: U-Net이 칠한 픽셀을 덩어리로 묶고, 덩어리마다 길이(mm)·방향(가로/세로/사선)·부위를 재요.
5. 점: 점 모델이 있으면 그 모델로, 없으면 '규칙 기반 후보'(주변보다 어둡고 둥근 작은 반점)로 찾아요.
   규칙 기반 후보는 학습한 게 아니고 정확도를 아직 재지 못했어요.
관상 풀이 문장은 만들지 않아요. 부위·개수·크기만 내요.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from face import align, hair_mask, iris_mm_per_px
from regions import L_BROW, L_EYE, LIPS, R_BROW, R_EYE, REGION_KEYS, REGIONS, region_map

HERE = Path(__file__).resolve().parent
FONT = "/Library/Fonts/Arial Unicode.ttf"
MIN_WRINKLE_MM = 3.0           # 이보다 짧은 주름 덩어리는 버려요 (잡티·털과 구분)
MOLE_MM = (0.8, 6.0)           # 점 모델이 내는 점 지름 범위
RULE_MOLE_MM = (1.5, 6.0)      # 규칙 기반 후보는 더 엄격하게 (모공·털·주근깨를 줄이려고)
RULE_CONTRAST = 22             # 주변보다 이만큼 어두워야 해요 (L*, 0~255 눈금)
RULE_CIRC = 0.65               # 둥근 정도 (1=완전한 원)
ORIENT_COLOR = {"가로": (0, 220, 255), "세로": (255, 0, 200), "사선": (255, 220, 0)}


# ───────────────────────── 준비 ─────────────────────────
def load_photo(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # 휴대폰 사진의 회전 정보 반영
    return np.array(im)


def load_model(path):
    import segmentation_models_pytorch as smp
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = smp.Unet(encoder_name=ck["encoder"], encoder_weights=None, classes=1)
    m.load_state_dict(ck["model"])
    thr_file = Path(path).with_name("threshold.json")
    thr = json.loads(thr_file.read_text())["threshold"] if thr_file.exists() else 0.5
    from train import device
    dev = device()
    return m.to(dev).eval(), dev, thr


def poly_mask(shape, pts, grow_px=0):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
    if grow_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1))
        m = cv2.dilate(m, k)
    return m.astype(bool)


def exclusion(img, lm, ipd, extra=1.0):
    """주름·점을 찾지 않을 곳. extra>1 이면 더 넓게 (점 찾기용)."""
    g = lambda f: int(round(f * ipd * extra))
    ex = hair_mask(img)
    for idx in (R_EYE, L_EYE):
        ex |= poly_mask(img.shape, lm[idx], g(0.03))
    for idx in (R_BROW, L_BROW):
        ex |= poly_mask(img.shape, lm[idx], g(0.03))
    ex |= poly_mask(img.shape, lm[LIPS], g(0.02))
    ex_u8 = ex.astype(np.uint8)
    for ala in (129, 358):                                   # 콧구멍: 코 밑(2)과 콧방울 사이
        c = (lm[2] + lm[ala]) / 2
        cv2.circle(ex_u8, tuple(int(v) for v in np.round(c)), g(0.09), 1, -1)
    return ex_u8.astype(bool)


def face_axes(up):
    right_img = np.array([-up[1], up[0]])  # up을 시계 방향으로 90° 돌린 것 = 사진 오른쪽
    return up, right_img


def region_share(rmap, mask):
    ks, cnt = np.unique(rmap[mask & (rmap >= 0)], return_counts=True)
    if len(ks) == 0:
        return "other", {}
    share = {REGION_KEYS[k]: c / cnt.sum() for k, c in zip(ks, cnt)}
    return REGION_KEYS[ks[np.argmax(cnt)]], {k: round(float(v), 2) for k, v in share.items() if v >= 0.2}


# ───────────────────────── 주름 ─────────────────────────
def find_wrinkles(prob, thr, valid, rmap, up, mm_px):
    m = ((prob >= thr) & valid).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(m, connectivity=8)
    skel = cv2.ximgproc.thinning(m * 255) > 0
    upv, rightv = face_axes(up)
    out = []
    for i in range(1, n):
        comp = lab == i
        length_mm = float(skel[comp].sum()) * mm_px * 1.08   # 대각선 걸음을 감안한 대략의 보정
        if length_mm < MIN_WRINKLE_MM:
            continue
        ys, xs = np.nonzero(comp)
        pts = np.c_[xs, ys].astype(np.float64)
        v = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][0]   # 가장 길게 뻗은 방향
        ang = float(np.degrees(np.arctan2(abs(v @ upv), abs(v @ rightv))))  # 0=얼굴 가로, 90=얼굴 세로
        orient = "가로" if ang < 30 else "세로" if ang > 60 else "사선"
        main, share = region_share(rmap, comp)
        out.append({"id": len(out) + 1, "region": main, "regions_share": share, "length_mm": round(length_mm, 1),
                    "angle_deg": round(ang), "orientation": orient,
                    "mean_prob": round(float(prob[comp].mean()), 2),
                    "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], "_mask": comp})
    return out


# ───────────────────────── 점 ─────────────────────────
def find_moles_rule(img, valid, rmap, mm_px):
    """규칙 기반 점 후보: 주변(약 8mm 창의 중앙값)보다 RULE_CONTRAST 이상 어둡고, 지름 1.5~6mm, 둥근 것."""
    L = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.int16)
    win = int(round(8 / mm_px)) | 1
    bg = cv2.medianBlur(L.astype(np.uint8), min(win, 255)).astype(np.int16)
    diff = bg - L
    cand = ((diff > RULE_CONTRAST * 0.6) & valid).astype(np.uint8)   # 가장자리까지 포함하려고 문턱을 낮춰 묶고
    n, lab, stats, cent = cv2.connectedComponentsWithStats(cand, connectivity=8)
    out = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        d_mm = 2 * np.sqrt(area / np.pi) * mm_px
        if not (RULE_MOLE_MM[0] <= d_mm <= RULE_MOLE_MM[1]):
            continue
        comp = (lab == i).astype(np.uint8)
        if diff[comp.astype(bool)].max() < RULE_CONTRAST:            # 가운데는 충분히 어두워야 해요
            continue
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = cv2.arcLength(cnts[0], True)
        circ = 4 * np.pi * area / max(per * per, 1)
        if circ < RULE_CIRC:
            continue
        main, _ = region_share(rmap, comp.astype(bool))
        out.append({"center": [round(float(c), 1) for c in cent[i]], "diameter_mm": round(float(d_mm), 1),
                    "contrast": round(float(diff[comp.astype(bool)].mean()), 1), "circularity": round(float(circ), 2),
                    "region": main, "source": "rule"})
    return out


def find_moles_model(prob, thr, valid, rmap, mm_px):
    m = ((prob >= thr) & valid).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        d_mm = 2 * np.sqrt(stats[i, cv2.CC_STAT_AREA] / np.pi) * mm_px
        if d_mm < MOLE_MM[0]:
            continue
        comp = lab == i
        main, _ = region_share(rmap, comp)
        out.append({"center": [round(float(c), 1) for c in cent[i]], "diameter_mm": round(float(d_mm), 1),
                    "mean_prob": round(float(prob[comp].mean()), 2), "region": main, "source": "model"})
    return out


# ───────────────────────── 요약·그림 ─────────────────────────
def region_label(key):
    r = REGIONS[key]
    return f"{r.hanja} ({r.hangul})" if r.hanja not in ("-",) else r.hangul


def summarize(wrinkles, moles):
    by = defaultdict(lambda: {"wr": defaultdict(list), "mo": []})
    for w in wrinkles:
        by[w["region"]]["wr"][w["orientation"]].append(w["length_mm"])
    for m in moles:
        by[m["region"]]["mo"].append(m["diameter_mm"])
    lines = []
    for key in REGION_KEYS:
        if key not in by:
            continue
        parts = []
        for o in ("가로", "세로", "사선"):
            L = sorted(by[key]["wr"].get(o, []), reverse=True)
            if L:
                parts.append(f"{o} 주름 {len(L)}개 (길이 {', '.join(f'{x:.0f}' for x in L)}mm)")
        if by[key]["mo"]:
            D = by[key]["mo"]
            parts.append(f"점 {len(D)}개 (지름 {', '.join(f'{x:.1f}' for x in D)}mm)")
        lines.append(f"{region_label(key)}: " + ", ".join(parts))
    return lines


def figure(img, rmap, wrinkles, moles, lines, notes, out_path):
    H, W = img.shape[:2]
    vis = img.copy()
    edges = cv2.Canny((rmap + 1).astype(np.uint8), 0, 0) > 0
    vis[edges] = (0.5 * vis[edges] + 0.5 * 255).astype(np.uint8)          # 부위 경계(흐리게)
    for w in wrinkles:
        vis[w["_mask"]] = ORIENT_COLOR[w["orientation"]]
    pil = Image.fromarray(vis)
    d = ImageDraw.Draw(pil)
    f_small = ImageFont.truetype(FONT, 18)
    for w in wrinkles:
        x0, y0, _, _ = w["bbox"]
        d.text((x0, y0 - 20), str(w["id"]), fill=ORIENT_COLOR[w["orientation"]], font=f_small, stroke_width=2, stroke_fill=(0, 0, 0))
    for j, m in enumerate(moles, 1):
        (cx, cy), r = m["center"], max(8, m["diameter_mm"] / 2 / notes["mm_per_px"] + 6)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 40, 40), width=3)
        d.text((cx + r + 2, cy - r), f"점{j}", fill=(255, 40, 40), font=f_small, stroke_width=2, stroke_fill=(255, 255, 255))
    panel_w = 760
    canvas = Image.new("RGB", (W + panel_w, H), "white")
    canvas.paste(pil, (0, 0))
    d = ImageDraw.Draw(canvas)
    f = ImageFont.truetype(FONT, 22)
    f_b = ImageFont.truetype(FONT, 26)
    y = 20
    d.text((W + 20, y), "부위별 주름·점", fill=(0, 0, 0), font=f_b); y += 44
    for o, c in ORIENT_COLOR.items():
        d.rectangle([W + 20, y + 4, W + 40, y + 20], fill=c); d.text((W + 48, y), f"{o} 주름", fill=(0, 0, 0), font=f); y += 30
    d.ellipse([W + 20, y + 2, W + 40, y + 22], outline=(255, 40, 40), width=3); d.text((W + 48, y), f"점 ({notes['mole_method']})", fill=(0, 0, 0), font=f); y += 44
    for ln in lines or ["찾은 것 없음"]:
        for chunk in _wrap(ln, 0, f):
            d.text((W + 20, y), chunk, fill=(0, 0, 0), font=f); y += 30
        y += 6
    y = max(y + 20, H - 30 * len(notes["warnings"]) - 40)
    for wmsg in notes["warnings"]:
        for chunk in _wrap("※ " + wmsg, 0, ImageFont.truetype(FONT, 19)):
            d.text((W + 20, y), chunk, fill=(150, 60, 0), font=ImageFont.truetype(FONT, 19)); y += 26
    canvas.save(out_path)


def _wrap(s, n, font=None, width=720):
    """글자 폭(픽셀)으로 줄바꿈. 쉼표·빈칸에서 끊어요."""
    font = font or ImageFont.truetype(FONT, 22)
    out, cur = [], ""
    for tok in s.replace(", ", ",\0").replace(" ", " \0").split("\0"):
        if cur and font.getlength(cur + tok) > width:
            out.append(cur.rstrip()); cur = "  " + tok
        else:
            cur += tok
    return out + [cur] if cur else out or [""]


# ───────────────────────── 실행 ─────────────────────────
def mole_context(img, lm):
    """점을 찾을 때 쓰는 부위 지도, mm/픽셀, 찾아도 되는 곳(머리카락·눈·입술 등 제외)."""
    rmap, ipd, _ = region_map(lm, img.shape)
    return rmap, iris_mm_per_px(lm), (rmap >= 0) & ~exclusion(img, lm, ipd, extra=1.6)


def mole_candidates(img, lm, model=None):
    """정렬된 사진에서 점 찾기. model = load_model(...)의 결과, 없으면 규칙 기반 후보.
    evaluate_moles.py 도 이 함수를 써서, 그림과 정확도 재기가 같은 코드를 거쳐요."""
    rmap, mm_px, valid = mole_context(img, lm)
    if model is not None:
        from train import predict_full
        m, dev, thr = model
        return find_moles_model(predict_full(m, img, dev), thr, valid, rmap, mm_px)
    return find_moles_rule(img, valid, rmap, mm_px)


def run(photo, wrinkle_model=None, mole_model=None, out_dir=None):
    rgb = load_photo(photo)
    img, lm, src_ratio = align(rgb)
    mm_px = iris_mm_per_px(lm)
    rmap, ipd, up = region_map(lm, img.shape)
    face = rmap >= 0
    warnings = []
    if src_ratio < 0.9:
        warnings.append(f"원본 해상도가 학습 사진(FFHQ)보다 낮아요 (원본 1픽셀 = 정렬 사진 {1 / src_ratio:.1f}픽셀). 가는 주름과 작은 점은 놓칠 수 있어요.")
    warnings.append("길이·지름(mm)은 홍채 지름을 11.7mm로 가정한 대략값이에요.")
    warnings.append("부위 경계는 얼굴 점에서 계산한 근사예요. 天中·日角·月角·魚尾·淚堂·法令은 위치를 추정했어요.")

    wrinkles, mole_method = [], "규칙 기반 후보, 정확도 미측정"
    if wrinkle_model and Path(wrinkle_model).exists():
        m, dev, thr = load_model(wrinkle_model)
        from train import predict_full
        prob = predict_full(m, img, dev)
        wrinkles = find_wrinkles(prob, thr, face & ~exclusion(img, lm, ipd), rmap, up, mm_px)
    else:
        warnings.append("주름 모델이 없어서 주름은 찾지 않았어요.")
    if mole_model and Path(mole_model).exists():
        moles = mole_candidates(img, lm, load_model(mole_model))
        mole_method = "점 모델"
    else:
        moles = mole_candidates(img, lm, None)
        warnings.append("점은 학습한 모델이 아니라 '주변보다 어둡고 둥근 반점' 규칙으로 찾은 후보예요. 여드름·잡티·그림자도 섞일 수 있어요.")

    lines = summarize(wrinkles, moles)
    out_dir = Path(out_dir or HERE / "results" / Path(photo).stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    notes = {"mm_per_px": mm_px, "mole_method": mole_method, "warnings": warnings}
    figure(img, rmap, wrinkles, moles, lines, notes, out_dir / "figure.png")
    report = {
        "photo": str(photo), "aligned_size": img.shape[:2], "source_px_per_aligned_px": round(float(src_ratio), 3),
        "mm_per_px_approx": round(float(mm_px), 4), "ipd_px": round(float(ipd), 1),
        "wrinkle_model": str(wrinkle_model) if wrinkle_model else None, "mole_method": mole_method,
        "summary": lines,
        "wrinkles": [{k: v for k, v in w.items() if not k.startswith("_")} | {"region_name": region_label(w["region"])} for w in wrinkles],
        "moles": [m | {"region_name": region_label(m["region"])} for m in moles],
        "warnings": warnings,
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    (out_dir / "summary.txt").write_text("\n".join(lines + [""] + ["※ " + w for w in warnings]) + "\n")
    Image.fromarray(img).save(out_dir / "aligned.png")
    return report, out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--wrinkle-model", default=str(HERE / "runs/wrinkle_r34/best.pt"))
    ap.add_argument("--mole-model", default=str(HERE / "runs/mole/best.pt"))
    ap.add_argument("--out")
    a = ap.parse_args()
    report, out = run(a.photo, a.wrinkle_model, a.mole_model, a.out)
    print("\n".join(report["summary"]) or "찾은 것 없음")
    print("\n".join("※ " + w for w in report["warnings"]))
    print("저장:", out)


if __name__ == "__main__":
    main()
