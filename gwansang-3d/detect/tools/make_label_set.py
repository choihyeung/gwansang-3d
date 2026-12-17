"""점(痣) 표시용 사진 고르기와 Label Studio 설정 만들기.

- 주름 데이터와 같은 나누기를 따라요: 학습 100장, 검증 20장, 시험 30장 (seed 1, 무작위).
  그래서 점 모델의 시험 사진도 학습에 한 번도 안 쓴 사진이에요.
- 고른 사진을 label/to_label/ 에 JPEG(품질 95)로 복사해요. Label Studio에 끌어다 놓기 쉽게요.
- label/label_config.xml: Label Studio 프로젝트 설정(점 하나하나에 네모를 그려요).
실행: .venv/bin/python tools/make_label_set.py
"""
import random
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from data import DATA, read_split  # noqa: E402

COUNTS = {"train": 100, "val": 20, "test": 30}
CONFIG = """<View>
  <Header value="점(痣·黑子)마다 네모를 꼭 맞게 그려 주세요. 점이 없으면 아무것도 그리지 말고 Submit."/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="label" toName="image" strokeWidth="1">
    <Label value="점" background="#ff2020"/>
    <Label value="헷갈림" background="#ffaa00"/>
  </RectangleLabels>
</View>
"""


def main():
    out = HERE / "label" / "to_label"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1)
    chosen = []
    for split, n in COUNTS.items():
        ids = read_split(split)
        chosen += sorted(rng.sample(ids, n))
    for sid in chosen:
        dst = out / f"{sid}.jpg"
        if not dst.exists():
            Image.open(DATA / "images" / f"{sid}.png").convert("RGB").save(dst, quality=95)
    (HERE / "label" / "chosen.txt").write_text("\n".join(chosen) + "\n")
    (HERE / "label" / "label_config.xml").write_text(CONFIG)
    print(f"{len(chosen)}장 → {out}")


if __name__ == "__main__":
    main()
