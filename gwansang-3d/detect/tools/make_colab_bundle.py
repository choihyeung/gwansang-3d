"""Colab에 올릴 묶음(zip) 만들기 → detect/colab/gwansang-detect.zip

들어가는 것 (약 10MB)
- detect/ 의 코드(.py), 나누기 목록(splits/), 안내 문서
- 주름 표시 1,000장 (data/manual_wrinkle_masks, 5MB) 와 사진 출처 목록 (data/attribution.csv)
- 점 표시가 있으면 함께 (data/mole_masks, data/mole_boxes.json)
- MediaPipe 모델 2개 (../models/face_landmarker.task, hair_segmenter.tflite) — 부위별 점수 계산용
안 들어가는 것: 사진(Colab에서 직접 받아요), 가상환경, 학습 결과, 내 얼굴 사진

실행: .venv/bin/python tools/make_colab_bundle.py
"""
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # detect/
ROOT = HERE.parent                                      # gwansang-3d/


def main():
    out = HERE / "colab" / "gwansang-detect.zip"
    out.parent.mkdir(exist_ok=True)
    files = []
    files += sorted(HERE.glob("*.py")) + sorted((HERE / "tools").glob("*.py")) + sorted((HERE / "splits").glob("*.txt"))
    files += [HERE / "README.md", HERE / "colab_train.ipynb", HERE / "label" / "LABELING.md", HERE / "label" / "label_config.xml"]
    files += sorted((HERE / "data" / "manual_wrinkle_masks").glob("*.png")) + [HERE / "data" / "attribution.csv"]
    files += sorted((HERE / "data" / "mole_masks").glob("*.png")) + [HERE / "data" / "mole_boxes.json", HERE / "data" / "mole_label_agreement.json"]
    files += [ROOT / "models" / "face_landmarker.task", ROOT / "models" / "hair_segmenter.tflite"]
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.exists():
                z.write(f, f.relative_to(ROOT))
                n += 1
    print(f"{n}개 파일 → {out} ({out.stat().st_size / 1e6:.1f}MB)")
    print("이 파일을 Google Drive의 '내 드라이브/gwansang-detect/' 폴더에 올려 주세요.")


if __name__ == "__main__":
    main()
