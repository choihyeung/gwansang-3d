"""주름 모델 정확도 재기.

1. 검증 사진(90장)으로 문턱값(확률이 몇 이상이면 주름으로 볼지)을 골라 threshold.json 에 저장해요.
   F1(set)이 가장 높은 값을 골라요. 시험 사진은 이 고르기에 쓰지 않아요.
2. 시험 사진(논문과 같은 99장)으로 딱 한 번 재요 → results/wrinkle_test_metrics.json
3. 관상 부위별로도 재요(2픽셀 허용 정밀도·재현율). 이마·法令·魚尾 등 어디서 잘 되고
   어디서 안 되는지 보려고요. 부위는 시험 사진의 얼굴 점으로 정해요.

실행: .venv/bin/python evaluate_wrinkles.py runs/wrinkle_r34/best.pt
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from data import load_pair, read_split
from detect import load_model
from face import landmarks
from metrics import Meter
from regions import REGION_KEYS, REGIONS, region_map
from train import predict_full

HERE = Path(__file__).resolve().parent
THRS = [round(t, 2) for t in np.arange(0.2, 0.96, 0.05)]


def group_of(key):
    """왼쪽·오른쪽을 합친 부위 이름."""
    r = REGIONS[key]
    return "기타" if r.hanja == "-" else r.hanja


def main(ckpt):
    model, dev, _ = load_model(ckpt)
    # 1) 검증으로 문턱값 고르기
    probs_val = {}
    meters = {t: Meter() for t in THRS}
    for sid in read_split("val"):
        img, gt = load_pair(sid)
        p = predict_full(model, img, dev)
        for t in THRS:
            meters[t].add(p >= t, gt)
    val = {t: m.result() for t, m in meters.items()}
    best_t = max(THRS, key=lambda t: val[t]["f1_set"])
    Path(ckpt).with_name("threshold.json").write_text(json.dumps(
        {"threshold": best_t, "chosen_on": "val (90장)", "val_f1_set": val[best_t]["f1_set"],
         "sweep": {str(t): round(val[t]["f1_set"], 4) for t in THRS}}, indent=1))
    print(f"문턱값 {best_t} (검증 F1 {val[best_t]['f1_set']:.4f})")

    # 2) 시험 + 3) 부위별
    test = Meter()
    reg = defaultdict(lambda: Meter())
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for sid in read_split("test"):
        img, gt = load_pair(sid)
        pred = predict_full(model, img, dev) >= best_t
        test.add(pred, gt)
        lm = landmarks(img)
        if lm is None:
            continue
        rmap, _, _ = region_map(lm, img.shape)
        groups = defaultdict(lambda: np.zeros(gt.shape, bool))
        for i, key in enumerate(REGION_KEYS):
            groups[group_of(key)] |= rmap == i
        for g, gm in groups.items():
            if gm.any():
                reg[g].add(pred & gm, gt.astype(bool) & gm)
    res = {"checkpoint": str(ckpt), "threshold": best_t, "test": test.result(),
           "paper_unet_rgb_no_pretrain": {"jsi": 0.4638, "f1": 0.6278, "note": "논문 Table 3·4, 학습 800장"},
           "by_region_tol2px": {}}
    for g, m in sorted(reg.items(), key=lambda x: -x[1].n_r):
        r = m.result()
        res["by_region_tol2px"][g] = {"label_px": m.n_r, "pred_px": m.n_p, "precision": round(r["precision_tol2px"], 3),
                                       "recall": round(r["recall_tol2px"], 3), "f1": round(r["f1_tol2px"], 3)}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "wrinkle_test_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res["test"], indent=1))
    for g, r in res["by_region_tol2px"].items():
        print(f"  {g:8s} 정답 {r['label_px']:7d}px  정밀도 {r['precision']:.3f}  재현율 {r['recall']:.3f}  F1 {r['f1']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
