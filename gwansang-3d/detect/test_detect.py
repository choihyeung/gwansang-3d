"""detect/ 자동 시험. 실행: .venv/bin/python -m pytest -q test_detect.py  (또는 .venv/bin/python test_detect.py)"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from evaluate_moles import match, score  # noqa: E402
from metrics import Meter  # noqa: E402
from regions import REGION_KEYS, region_map  # noqa: E402


def test_meter_strict_and_tolerant():
    gt = np.zeros((20, 20), bool); gt[10, 2:18] = True          # 가로선 16픽셀
    pred = np.zeros_like(gt); pred[11, 2:18] = True             # 1픽셀 아래로 어긋남
    m = Meter(tol=2); m.add(pred, gt); r = m.result()
    assert r["jsi_set"] == 0.0                                  # 엄격하면 하나도 안 맞음
    assert r["f1_tol2px"] == 1.0                                # 2픽셀 허용이면 다 맞음
    m = Meter(); m.add(gt, gt)
    assert m.result()["f1_set"] == 1.0


def test_mole_matching():
    gts = [[10, 10, 20, 20], [50, 50, 60, 60]]
    preds = [{"center": [15, 15], "contrast": 30}, {"center": [16, 14], "contrast": 20},  # 같은 네모에 둘 → 하나는 FP
             {"center": [100, 100], "contrast": 25}, {"center": [205, 205], "contrast": 25}]
    tp, fp, fn = match(preds, gts, ignores=[[200, 200, 210, 210]])  # 205,205는 '헷갈림' 안 → 세지 않음
    assert (tp, fp, fn) == (1, 2, 1)
    assert score(tp, fp, fn)["precision"] == round(1 / 3, 3)


def test_region_sides_on_ffhq():
    """사진 속 사람의 오른쪽(月角, 廷尉)이 사진의 왼쪽에 와야 해요."""
    img_path = HERE / "data" / "images" / "00048.png"
    if not img_path.exists():
        return
    from PIL import Image
    from face import landmarks
    img = np.array(Image.open(img_path).convert("RGB"))
    lm = landmarks(img)
    rmap, ipd, _ = region_map(lm, img.shape)
    cx = lambda key: np.nonzero(rmap == REGION_KEYS.index(key))[1].mean()
    mid = lm[168, 0]
    assert cx("yuejiao") < mid < cx("rijiao")
    assert cx("tingwei_R") < mid < cx("lantai_L")
    assert cx("faling_R") < mid < cx("faling_L")
    ys = lambda key: np.nonzero(rmap == REGION_KEYS.index(key))[0].mean()
    assert ys("tianting") < ys("zhongzheng") < ys("yintang") < ys("shangen") < ys("zhuntou") < ys("renzhong") < ys("dige")


def test_labels_to_masks_roundtrip(tmp_path=None):
    import cv2
    import tools.labels_to_masks as L
    tmp = Path(tmp_path or tempfile.mkdtemp())
    export = [{"file_upload": "ab12cd-00048.jpg", "data": {}, "annotations": [{"result": [
        {"type": "rectanglelabels", "original_width": 1024, "original_height": 1024,
         "value": {"x": 10, "y": 20, "width": 1, "height": 1, "rectanglelabels": ["점"]}},
        {"type": "rectanglelabels", "original_width": 1024, "original_height": 1024,
         "value": {"x": 50, "y": 50, "width": 1, "height": 1, "rectanglelabels": ["헷갈림"]}}]}]}]
    (tmp / "export.json").write_text(json.dumps(export, ensure_ascii=False))
    old_data, old_splits = L.DATA, L.SPLITS
    try:
        L.DATA, L.SPLITS = tmp, tmp
        L.read_split = lambda split: ["00048"] if split == "test" else []
        L.main(tmp / "export.json")
        m = cv2.imread(str(tmp / "mole_masks" / "00048.png"), cv2.IMREAD_GRAYSCALE)
        ys, xs = np.nonzero(m == 255)
        assert abs(xs.mean() - 107.5) < 2 and abs(ys.mean() - 209.9) < 2   # 10%+0.5% 지점, 20%+0.5% 지점
        assert m[517, 517] == 128                                          # '헷갈림'은 회색(무시)
        assert set(np.unique(m)) == {0, 128, 255}
        boxes = json.loads((tmp / "mole_boxes.json").read_text())
        assert [b["label"] for b in boxes["00048"]] == ["점", "헷갈림"]
        assert (tmp / "mole_test.txt").read_text().split() == ["00048"]
    finally:
        L.DATA, L.SPLITS = old_data, old_splits


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("통과:", name)
