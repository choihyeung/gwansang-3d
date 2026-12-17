"""정확도 재기.

1) 엄격한 픽셀 점수 (논문 FFHQ-Wrinkle과 같은 정의, Sec 5.2)
   JSI(=IoU) = TP / (TP + FP + FN),  F1(=Dice) = 2TP / (2TP + FP + FN)
   - 'set'  : 시험 사진 전체의 픽셀을 한데 모아서 계산
   - 'image': 사진마다 계산해서 평균
   논문은 둘 중 어느 쪽인지 적지 않아서 둘 다 내요.
2) 너그러운 점수 (tol 픽셀 허용)
   주름은 사람이 그린 선이라 1~2픽셀만 어긋나도 엄격한 점수에선 '틀림'이 돼요.
   (논문에서 표시자 3명끼리의 Jaccard도 평균 0.29였어요.)
   - 정밀도: 모델이 칠한 픽셀 중, tol 픽셀 안에 정답 주름이 있는 비율
   - 재현율: 정답 주름 픽셀 중, tol 픽셀 안에 모델이 칠한 곳이 있는 비율
"""
import cv2
import numpy as np


class Meter:
    def __init__(self, tol=2):
        self.tol = tol
        self.tp = self.fp = self.fn = 0
        self.per_image = []
        self.tp_p = self.n_p = self.tp_r = self.n_r = 0   # 너그러운 점수용

    def add(self, pred: np.ndarray, gt: np.ndarray):
        pred, gt = pred.astype(bool), gt.astype(bool)
        tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
        self.tp += tp; self.fp += fp; self.fn += fn
        self.per_image.append((tp / max(1, tp + fp + fn), 2 * tp / max(1, 2 * tp + fp + fn)))
        if self.tol > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.tol + 1, 2 * self.tol + 1))
            gt_d = cv2.dilate(gt.astype(np.uint8), k).astype(bool)
            pr_d = cv2.dilate(pred.astype(np.uint8), k).astype(bool)
            self.tp_p += int((pred & gt_d).sum()); self.n_p += int(pred.sum())
            self.tp_r += int((gt & pr_d).sum()); self.n_r += int(gt.sum())

    def result(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        pi = np.array(self.per_image) if self.per_image else np.zeros((1, 2))
        p_tol = self.tp_p / max(1, self.n_p)
        r_tol = self.tp_r / max(1, self.n_r)
        return {
            "jsi_set": tp / max(1, tp + fp + fn),
            "f1_set": 2 * tp / max(1, 2 * tp + fp + fn),
            "jsi_image_mean": float(pi[:, 0].mean()),
            "f1_image_mean": float(pi[:, 1].mean()),
            "precision_set": tp / max(1, tp + fp),
            "recall_set": tp / max(1, tp + fn),
            f"precision_tol{self.tol}px": p_tol,
            f"recall_tol{self.tol}px": r_tol,
            f"f1_tol{self.tol}px": 2 * p_tol * r_tol / max(1e-9, p_tol + r_tol),
            "n_images": len(self.per_image),
        }
