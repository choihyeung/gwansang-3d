"""얼굴 점 찾기(MediaPipe)와 FFHQ 방식 얼굴 정렬.

학습 데이터(FFHQ)는 눈·입 위치로 얼굴을 돌리고 잘라 1024×1024로 맞춘 사진이에요.
모델은 그 크기의 주름만 봤으니, 휴대폰 사진도 같은 방식으로 잘라야 주름 굵기가 비슷해져요.
정렬 계산은 NVlabs/ffhq-dataset 의 recreate_aligned_images (dlib 68점용)를 따라 했고,
dlib 대신 MediaPipe 점을 써요: 눈 = 눈 윤곽 평균, 입꼬리 = 61·291번.
"""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from regions import L_EYE, R_EYE

MODEL = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
_landmarker = None


def landmarks(rgb: np.ndarray):
    """(478, 2) 픽셀 좌표, 얼굴이 없으면 None."""
    global _landmarker
    if _landmarker is None:
        # headscan.py 와 같이 파일 내용을 넘겨요 (Windows에서 한글 경로 문제 피하기)
        opt = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()), num_faces=1)
        _landmarker = vision.FaceLandmarker.create_from_options(opt)
    r = _landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not r.face_landmarks:
        return None
    h, w = rgb.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in r.face_landmarks[0]], dtype=np.float64)


HAIR_MODEL = MODEL.parent / "hair_segmenter.tflite"   # MediaPipe Hair Segmenter (Apache 2.0)
_hair = None


def hair_mask(rgb: np.ndarray) -> np.ndarray:
    """머리카락 픽셀 (True). headscan.py 와 같은 기준(확률 > 0.5)."""
    global _hair
    if not HAIR_MODEL.exists():
        return np.zeros(rgb.shape[:2], bool)
    if _hair is None:
        opts = vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_buffer=HAIR_MODEL.read_bytes()),
                                            output_confidence_masks=True, output_category_mask=False)
        _hair = vision.ImageSegmenter.create_from_options(opts)
    conf = _hair.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).confidence_masks[1]
    c = conf.numpy_view()
    c = c[:, :, 0] if c.ndim == 3 else c
    if c.shape != rgb.shape[:2]:
        c = cv2.resize(c, (rgb.shape[1], rgb.shape[0]))
    return c > 0.5


def ffhq_quad(lm: np.ndarray):
    """FFHQ 정렬 사각형 (4점, 원본 픽셀 좌표). 사진 속 사람의 오른눈이 사진의 왼쪽."""
    eye_left = lm[R_EYE].mean(0)    # 사진의 왼쪽 눈 (dlib의 eye_left와 같은 쪽)
    eye_right = lm[L_EYE].mean(0)
    mouth_left, mouth_right = lm[61], lm[291]
    eye_avg = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left
    mouth_avg = (mouth_left + mouth_right) * 0.5
    eye_to_mouth = mouth_avg - eye_avg
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    return np.stack([c - x - y, c - x + y, c + x + y, c + x - y])


def align(rgb: np.ndarray, size=1024):
    """돌려주는 것: 정렬된 사진(size×size), 정렬 사진의 얼굴 점, 원본 픽셀 / 정렬 픽셀 배율.
    배율이 1보다 작으면 원본이 FFHQ보다 해상도가 낮다는 뜻이에요 (주름이 흐려져요)."""
    lm = landmarks(rgb)
    if lm is None:
        raise ValueError("얼굴을 찾지 못했어요")
    quad = ffhq_quad(lm)
    # 사각형의 왼위, 왼아래, 오른아래 → 출력의 (0,0), (0,size), (size,size)
    src = quad[:3].astype(np.float32)
    dst = np.float32([[0, 0], [0, size], [size, size]])
    M = cv2.getAffineTransform(src, dst)
    out = cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_AREA if np.hypot(*(quad[3] - quad[0])) > size else cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT)
    src_px_per_out_px = np.hypot(*(quad[3] - quad[0])) / size
    lm2 = landmarks(out)  # 정렬 사진에서 다시 찾는 게 변환보다 정확해요
    if lm2 is None:
        lm2 = (np.c_[lm, np.ones(len(lm))] @ M.T)
    return out, lm2, src_px_per_out_px


def iris_mm_per_px(lm: np.ndarray, iris_mm=11.7):
    """눈동자(홍채) 지름을 11.7mm로 가정한 대략의 mm/픽셀. 사람마다 ±0.5mm 정도 달라요."""
    d = []
    for c0 in (468, 473):
        ring = lm[c0 + 1:c0 + 5]
        d.append(np.linalg.norm(ring[0] - ring[2]))
        d.append(np.linalg.norm(ring[1] - ring[3]))
    return iris_mm / float(np.mean(d))
