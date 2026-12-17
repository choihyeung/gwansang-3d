"""Label Studio에서 내보낸 JSON → 점 학습용 마스크.

Label Studio: 프로젝트 → Export → "JSON" 으로 받은 파일을 넣어요.
실행: .venv/bin/python tools/labels_to_masks.py label/export.json

만드는 것
- data/mole_masks/<id>.png : 네모 안에 꼭 맞는 타원을 칠한 마스크 (점이 없는 사진은 빈 마스크 = '점 없음'도 배워요)
- data/mole_boxes.json     : 사진마다 네모 목록 (픽셀). 점 개수로 정확도를 잴 때 써요
- splits/mole_{train,val,test}.txt : 주름 데이터와 같은 나누기
'헷갈림' 네모는 마스크에 칠하지 않고, 정확도를 잴 때도 맞혀도 틀려도 세지 않아요.
"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from data import DATA, SPLITS, read_split  # noqa: E402


def main(export_path):
    tasks = json.loads(Path(export_path).read_text())
    out = DATA / "mole_masks"
    out.mkdir(parents=True, exist_ok=True)
    boxes, n_pos, again = {}, 0, []
    for t in sorted(tasks, key=lambda t: t.get("id", 0)):
        name = t.get("file_upload") or t["data"].get("image", "")
        m = re.findall(r"(\d{5})\.(?:jpg|png)", name)
        if not m:
            print("사진 번호를 못 읽음:", name)
            continue
        sid = m[-1]
        anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            continue                                     # 아직 표시 안 한 사진은 건너뛰어요
        res = anns[-1]["result"]
        if sid in boxes:
            # 같은 사진이 두 번 올라가 두 번 표시된 경우: 처음 것만 쓰고, 두 번째 것은 표시 일관성 검사에만 써요
            again.append((sid, res))
            continue
        mask = np.zeros((1024, 1024), np.uint8)
        items = []
        for r in res:
            if r.get("type") != "rectanglelabels":
                continue
            v = r["value"]
            W, H = r["original_width"], r["original_height"]
            x, y, w, h = v["x"] / 100 * W, v["y"] / 100 * H, v["width"] / 100 * W, v["height"] / 100 * H
            sx, sy = 1024 / W, 1024 / H
            x, y, w, h = x * sx, y * sy, w * sx, h * sy
            lab = v["rectanglelabels"][0]
            items.append({"box": [round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)], "label": lab})
            n_pos += lab == "점"
        # 네모 안을 채운 타원: 점 = 흰색(255), 헷갈림 = 회색(128, 학습·채점에서 무시). 점이 헷갈림 위에 오게 나중에 그려요
        for lab, val in (("헷갈림", 128), ("점", 255)):
            for it in items:
                if it["label"] != lab:
                    continue
                x0, y0, x1, y1 = it["box"]
                cv2.ellipse(mask, (int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2))),
                            (max(1, int(round((x1 - x0) / 2))), max(1, int(round((y1 - y0) / 2)))), 0, 0, 360, val, -1)
        cv2.imwrite(str(out / f"{sid}.png"), mask)
        boxes[sid] = items
    if again:
        report_agreement(boxes, again)
    (DATA / "mole_boxes.json").write_text(json.dumps(boxes, ensure_ascii=False, indent=1))
    for split in ("train", "val", "test"):
        ids = sorted(set(read_split(split)) & set(boxes))
        (SPLITS / f"mole_{split}.txt").write_text("\n".join(ids) + "\n")
        print(f"점 {split}: {len(ids)}장")
    print(f"표시된 사진 {len(boxes)}장, 점 {n_pos}개")


def report_agreement(boxes, again):
    """같은 사진을 두 번 표시한 것끼리 비교해요. 사람(같은 표시자)이 스스로 얼마나 일관된지 보여 줘요."""
    from evaluate_moles import match, score
    tp = fp = fn = 0
    for sid, res in again:
        second = []
        for r in res:
            if r.get("type") == "rectanglelabels" and r["value"]["rectanglelabels"][0] == "점":
                v, W, H = r["value"], r["original_width"], r["original_height"]
                cx = (v["x"] + v["width"] / 2) / 100 * W * 1024 / W
                cy = (v["y"] + v["height"] / 2) / 100 * H * 1024 / H
                second.append({"center": (cx, cy)})
        first = [b["box"] for b in boxes[sid] if b["label"] == "점"]
        ign = [b["box"] for b in boxes[sid] if b["label"] != "점"]
        a, b, c = match(second, first, ign)
        tp, fp, fn = tp + a, fp + b, fn + c
    s = score(tp, fp, fn)
    s["photos"] = [sid for sid, _ in again]
    (DATA / "mole_label_agreement.json").write_text(json.dumps(s, ensure_ascii=False, indent=1))
    print(f"두 번 표시된 사진 {len(again)}장: 처음 것만 썼어요. 두 표시가 겹친 정도 F1 {s['f1']}"
          f" (같은 점 {tp}개, 한쪽에만 있는 점 {fp + fn}개)")


if __name__ == "__main__":
    main(sys.argv[1])
