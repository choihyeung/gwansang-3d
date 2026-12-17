"""점 찾기 정확도: 사람이 표시한 점(시험 사진)과 '개수'로 비교해요.

맞음(TP) : 찾은 점의 가운데가 사람이 그린 네모(사방 3픽셀 여유) 안에 있음. 네모 하나에 하나만 짝지어요.
틀림(FP) : 짝이 없는 찾은 점 ('헷갈림' 네모 안이면 세지 않아요)
놓침(FN) : 짝이 없는 사람 표시 점
정밀도 = TP/(TP+FP), 재현율 = TP/(TP+FN), F1 = 둘의 조화평균

실행: .venv/bin/python evaluate_moles.py [--model runs/mole/best.pt] [--split mole_test]
규칙 기반 후보와 모델을 같은 사진으로 함께 재요.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from data import DATA, read_split
from detect import find_moles_model, find_moles_rule, load_model, mole_context
from face import landmarks

HERE = Path(__file__).resolve().parent
PAD = 3


def match(preds, gts, ignores):
    used, tp = set(), 0
    fp = 0
    for p in sorted(preds, key=lambda m: -m.get("mean_prob", m.get("contrast", 0))):
        cx, cy = p["center"]
        best, bd = None, 1e9
        for j, (x0, y0, x1, y1) in enumerate(gts):
            if j in used or not (x0 - PAD <= cx <= x1 + PAD and y0 - PAD <= cy <= y1 + PAD):
                continue
            d = np.hypot(cx - (x0 + x1) / 2, cy - (y0 + y1) / 2)
            if d < bd:
                best, bd = j, d
        if best is not None:
            used.add(best); tp += 1
        elif not any(x0 - PAD <= cx <= x1 + PAD and y0 - PAD <= cy <= y1 + PAD for x0, y0, x1, y1 in ignores):
            fp += 1
    return tp, fp, len(gts) - len(used)


def score(tp, fp, fn):
    p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"TP": tp, "FP": fp, "FN": fn, "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / max(1e-9, p + r), 3)}


THRESHOLDS = [round(t, 2) for t in np.arange(0.2, 0.96, 0.05)]


def run(ids, boxes, model):
    """규칙 방식, 그리고 (있으면) 모델의 문턱값별 [맞힘, 잘못 찾음, 놓침] 합계."""
    from train import predict_full
    tot = {"rule": [0, 0, 0]}
    if model is not None:
        tot |= {t: [0, 0, 0] for t in THRESHOLDS}
    for sid in ids:
        img = cv2.cvtColor(cv2.imread(str(DATA / "images" / f"{sid}.png")), cv2.COLOR_BGR2RGB)
        lm = landmarks(img)          # FFHQ 사진은 이미 정렬돼 있어서 바로 써요
        if lm is None:
            print("얼굴을 못 찾음:", sid)
            continue
        gts = [b["box"] for b in boxes[sid] if b["label"] == "점"]
        ign = [b["box"] for b in boxes[sid] if b["label"] != "점"]
        rmap, mm_px, valid = mole_context(img, lm)
        tot["rule"] = [u + v for u, v in zip(tot["rule"], match(find_moles_rule(img, valid, rmap, mm_px), gts, ign))]
        if model is not None:
            m, dev, _ = model
            prob = predict_full(m, img, dev)
            for t in THRESHOLDS:
                tot[t] = [u + v for u, v in zip(tot[t], match(find_moles_model(prob, t, valid, rmap, mm_px), gts, ign))]
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "runs/mole/best.pt"), help="없으면 규칙 방식만 재요")
    ap.add_argument("--split", default="mole_test")
    a = ap.parse_args()
    boxes = json.loads((DATA / "mole_boxes.json").read_text())
    model = load_model(a.model) if Path(a.model).exists() else None
    res = {"split": a.split, "n_images": len(read_split(a.split))}
    if model is not None:
        # 1) 문턱값은 검증 사진에서만 골라요 (시험 사진은 마지막에 한 번만)
        val = run(read_split("mole_val"), boxes, model)
        sweep = {t: score(*val[t])["f1"] for t in THRESHOLDS}
        thr = max(sweep, key=sweep.get)
        Path(a.model).with_name("threshold.json").write_text(json.dumps(
            {"threshold": thr, "chosen_on": "mole_val (개수 F1)", "sweep": sweep}, ensure_ascii=False, indent=1))
        res["threshold"] = thr
        res["val_model"] = score(*val[thr])
        res["val_rule"] = score(*val["rule"])
    tot = run(read_split(a.split), boxes, model)
    res["rule"] = score(*tot["rule"])
    if model is not None:
        res["model"] = score(*tot[res["threshold"]])
    agree = DATA / "mole_label_agreement.json"
    if agree.exists():
        res["label_self_agreement"] = json.loads(agree.read_text())
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"mole_eval_{a.split}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
