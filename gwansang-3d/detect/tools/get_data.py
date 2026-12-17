"""FFHQ-Wrinkle 주름 표시(1,000장)와 짝이 되는 FFHQ 얼굴 사진을 내려받아요.

받는 것
- 주름 표시: FFHQ-Wrinkle (labhai/ffhq-wrinkle-dataset, CC BY-NC-SA 4.0), Google Drive
- 얼굴 사진: FFHQ (NVlabs/ffhq-dataset, CC BY-NC-SA 4.0) 중 주름 표시가 있는 1,000장만
  - 공식 배포처는 Google Drive에 7만 장(89GB)이 한꺼번에 있어서, 한 장씩 올려 둔
    Hugging Face 미러(marcosv/ffhq-dataset)에서 받아요.
  - 미러는 공식이 아니라서, NVIDIA 공식 목록(ffhq-dataset-v2.json)의 MD5와 한 장씩 맞춰 봐요.
    다르면 공식 Google Drive 주소에서 다시 받아요. 그래도 다르면 그 사진은 빼요.
- 사진마다 원작자·라이선스를 data/attribution.csv에 적어요 (CC BY는 출처 표시가 필요해요).

실행: detect/.venv/bin/python detect/tools/get_data.py
"""
import argparse
import csv
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import gdown

HERE = Path(__file__).resolve().parent.parent  # detect/
DATA = HERE / "data"
MASKS_ZIP_ID = "1vzbx847hq1hgKjMtMmxLzmzLrYb4t0QX"  # download_ffhq_wrinkle.sh 의 manual_wrinkle_masks.zip
META_JSON_ID = "16N0RV4fHI6joBuKbQAoG34V_cQk7vxSA"  # NVlabs download_ffhq.py 의 json_spec
META_JSON_MD5 = "425ae20f06a4da1d4dc0f46d40ba5fd6"
MD5_LIST = HERE / "splits" / "ffhq_md5.txt"  # 공식 목록에서 뽑은 1,000장의 MD5 (Colab용, 40KB)
MIRROR = "https://huggingface.co/datasets/marcosv/ffhq-dataset/resolve/main/Part{part}/{id}.png"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_masks() -> Path:
    out = DATA / "manual_wrinkle_masks"
    if out.exists() and len(list(out.glob("*.png"))) >= 1000:
        return out
    DATA.mkdir(parents=True, exist_ok=True)
    zpath = DATA / "manual_wrinkle_masks.zip"
    gdown.download(id=MASKS_ZIP_ID, output=str(zpath), quiet=False)
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():  # 압축 안의 경로가 밖으로 나가지 않게 이름만 써요
            if name.endswith(".png") and not name.startswith("__MACOSX"):
                out.mkdir(exist_ok=True)
                (out / Path(name).name).write_bytes(z.read(name))
    zpath.unlink()
    return out


def get_meta(tmp_dir: Path) -> dict:
    path = tmp_dir / "ffhq-dataset-v2.json"
    if not (path.exists() and md5(path) == META_JSON_MD5):
        gdown.download(id=META_JSON_ID, output=str(path), quiet=False)
        if md5(path) != META_JSON_MD5:
            sys.exit("공식 목록 파일의 MD5가 맞지 않아요. 다시 실행해 주세요.")
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", default=str(DATA / "_meta"), help="공식 목록(255MB)을 둘 곳")
    ap.add_argument("--keep-meta", action="store_true", help="끝나고 공식 목록을 지우지 않아요")
    ap.add_argument("--workers", type=int, default=8, help="한 번에 받는 장 수")
    ap.add_argument("--official", action="store_true",
                    help="MD5 목록(splits/ffhq_md5.txt)이 있어도 공식 목록(255MB)으로 확인하고 출처 목록도 새로 만들어요")
    args = ap.parse_args()

    masks = get_masks()
    ids = sorted(p.stem for p in masks.glob("*.png"))
    print(f"주름 표시 {len(ids)}장")

    # 확인 기준: 공식 목록(255MB, Google Drive) 또는 그 목록에서 뽑아 둔 1,000장의 MD5 (splits/ffhq_md5.txt)
    meta = None
    if MD5_LIST.exists() and not args.official:
        want_md5 = dict(line.split() for line in MD5_LIST.read_text().splitlines() if line.strip())
        print(f"MD5 목록 사용: {MD5_LIST.name} ({len(want_md5)}장, 공식 목록에서 뽑은 값)")
    else:
        meta_dir = Path(args.meta_dir)
        meta_dir.mkdir(parents=True, exist_ok=True)
        meta = get_meta(meta_dir)
        want_md5 = {sid: meta[str(int(sid))]["image"]["file_md5"] for sid in ids}

    img_dir = DATA / "images"
    img_dir.mkdir(exist_ok=True)

    def fetch(sid):
        """한 장 받기. 공식 MD5와 맞으면 True."""
        want = want_md5[sid]
        dst = img_dir / f"{sid}.png"
        if dst.exists() and md5(dst) == want:
            return True
        tmp = dst.with_suffix(".part")
        try:
            urllib.request.urlretrieve(MIRROR.format(part=int(sid) // 10000 + 1, id=sid), tmp)
        except Exception as e:  # 미러에 없으면 공식 주소로
            print(f"  {sid}: 미러 실패 ({e})")
        if (not tmp.exists() or md5(tmp) != want) and meta is not None:
            print(f"  {sid}: 미러 파일이 공식과 달라서 공식 주소에서 다시 받아요")
            gdown.download(meta[str(int(sid))]["image"]["file_url"], str(tmp), quiet=True)
        if tmp.exists() and md5(tmp) == want:
            tmp.rename(dst)
            return True
        tmp.unlink(missing_ok=True)
        return False

    from concurrent.futures import ThreadPoolExecutor
    rows, bad = [], []
    with ThreadPoolExecutor(args.workers) as ex:
        for i, (sid, ok) in enumerate(zip(ids, ex.map(fetch, ids))):
            if not ok:
                bad.append(sid)
                continue
            if meta is not None:
                md = meta[str(int(sid))]["metadata"]
                rows.append([sid, md.get("author"), md.get("license"), md.get("license_url"), md.get("photo_url")])
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(ids)}", flush=True)

    if meta is not None:
        with open(DATA / "attribution.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ffhq_id", "author", "license", "license_url", "photo_url"])
            w.writerows(rows)
        MD5_LIST.write_text("".join(f"{sid} {want_md5[sid]}\n" for sid in ids))
    print(f"사진 {len(ids) - len(bad)}장 확인 완료(공식 MD5 일치), 실패 {len(bad)}장: {bad}")
    if bad and meta is None:
        print("실패한 사진은 --official 로 다시 실행하면 공식 주소에서 받아 봐요.")
    if meta is not None and not args.keep_meta:
        (Path(args.meta_dir) / "ffhq-dataset-v2.json").unlink(missing_ok=True)
        print("공식 목록 파일을 지웠어요.")


if __name__ == "__main__":
    main()
