"""학습·검증·시험 나누기와 학습용 사진 읽기.

나누기 (정확도를 공정하게 재려고 이렇게 정했어요)
- 시험(test): FFHQ-Wrinkle 저장소의 test_file_lists.txt 99장. 논문과 같은 사진으로 비교하려고요.
  시험 사진은 학습에도, 설정 고르기에도 쓰지 않고 마지막에 한 번만 재요.
- 검증(val): 나머지 901장에서 무작위(seed 0)로 90장. 가장 좋은 학습 시점과 문턱값을 고를 때 써요.
- 학습(train): 남은 811장.
"""
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SPLITS = HERE / "splits"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # ImageNet 평균 (사전학습 인코더에 맞춤)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def make_splits(n_val=90, seed=0):
    have = {p.stem for p in (DATA / "images").glob("*.png")} & {p.stem for p in (DATA / "manual_wrinkle_masks").glob("*.png")}
    paper_test = [s.strip() for s in (SPLITS / "paper_test_ids.txt").read_text().split() if s.strip()]
    test = sorted(s for s in paper_test if s in have)
    rest = sorted(have - set(test))
    random.Random(seed).shuffle(rest)
    val, train = sorted(rest[:n_val]), sorted(rest[n_val:])
    for name, ids in (("train", train), ("val", val), ("test", test)):
        (SPLITS / f"{name}.txt").write_text("\n".join(ids) + "\n")
    return train, val, test


def read_split(name):
    return [s for s in (SPLITS / f"{name}.txt").read_text().split() if s]


def load_pair(sid, mask_dir="manual_wrinkle_masks"):
    img = cv2.cvtColor(cv2.imread(str(DATA / "images" / f"{sid}.png")), cv2.COLOR_BGR2RGB)
    m = cv2.imread(str(DATA / mask_dir / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
    return img, (m > 200).astype(np.uint8)


def load_ignore(sid, mask_dir="manual_wrinkle_masks"):
    """정답 그림에서 회색(128) = '헷갈림'으로 표시한 곳. 학습 손실과 채점에서 빼요. 주름 정답에는 없어요."""
    m = cv2.imread(str(DATA / mask_dir / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
    return (m > 64) & (m <= 200)


def raw_mask(sid, mask_dir):
    return cv2.imread(str(DATA / mask_dir / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)


def to_tensor(img):
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class CropDataset(Dataset):
    """1024 사진을 줄이지 않고 crop×crop 조각을 잘라 학습해요 (줄이면 가는 주름이 사라져요).
    조각의 70%는 표시된 주름 픽셀 하나를 가운데 근처에 두고 잘라서, 주름을 자주 보게 해요."""

    def __init__(self, ids, mask_dir="manual_wrinkle_masks", crop=512, pos_frac=0.7, repeats=1):
        self.ids = list(ids) * repeats
        self.mask_dir, self.crop, self.pos_frac = mask_dir, crop, pos_frac

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img, _ = load_pair(self.ids[i], self.mask_dir)
        m = raw_mask(self.ids[i], self.mask_dir)          # 0 배경, 128 무시(헷갈림), 255 정답
        H, W = m.shape
        c = self.crop
        # 크기·회전 바꾸기: 조각 가운데를 정하고, 그 둘레를 돌리고 키운 뒤 잘라요
        scale = random.uniform(0.85, 1.15)
        ang = random.uniform(-10, 10)
        ys, xs = np.nonzero(m > 200)
        if len(xs) and random.random() < self.pos_frac:
            j = random.randrange(len(xs))
            cx, cy = xs[j] + random.uniform(-c / 4, c / 4), ys[j] + random.uniform(-c / 4, c / 4)
        else:
            cx, cy = random.uniform(c / 2, W - c / 2), random.uniform(c / 2, H - c / 2)
        M = cv2.getRotationMatrix2D((cx, cy), ang, scale)
        M[:, 2] += (c / 2 - cx, c / 2 - cy)
        img = cv2.warpAffine(img, M, (c, c), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m = cv2.warpAffine(m, M, (c, c), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        if random.random() < 0.5:   # 좌우 뒤집기
            img, m = img[:, ::-1], m[:, ::-1]
        img = self._color(img)
        # 정답은 0~1로 줘요: 0 배경, 0.5 무시, 1 정답 (train.py가 0.5를 '무시'로 읽어요)
        return to_tensor(img), torch.from_numpy((np.round(m[None] / 127.5) / 2).astype(np.float32).copy())

    @staticmethod
    def _color(img):
        """밝기·대비·채도·감마를 조금씩 바꾸고, 가끔 살짝 흐리게 해요(휴대폰 사진 대비)."""
        x = img.astype(np.float32) / 255.0
        x = x * random.uniform(0.8, 1.2) + random.uniform(-0.08, 0.08)
        mean = x.mean()
        x = (x - mean) * random.uniform(0.8, 1.2) + mean
        gray = x.mean(2, keepdims=True)
        x = gray + (x - gray) * random.uniform(0.7, 1.3)
        x = np.clip(x, 0, 1) ** random.uniform(0.85, 1.15)
        x = (x * 255).astype(np.uint8)
        if random.random() < 0.2:
            x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.5, 1.0))
        if random.random() < 0.2:
            x = cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, random.randint(60, 95)])[1], 1)
        return x
