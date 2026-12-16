"""얼굴 모양 제약 맞추기(fit.py) 시험.

'정답 얼굴' = MediaPipe가 짐작하는 평범한 얼굴에서 일부러 코를 6mm 높이고 얼굴 전체를 15% 깊게 만든 것.
MediaPipe의 짐작(평범한 얼굴)을 출발점이자 모양 제약으로 주고, 사진에서 정답 쪽으로 되살아나는지 본다.
고개를 좌우로 ±50° 돌리는 영상, 1.2px 흔들림, 5% 엉뚱한 점, 얼굴 옆선 점이 윤곽을 따라 미끄러지는 것까지 흉내 낸다.
"""
import sys
import numpy as np
import geom, moving, fit
from test_geom import rot

rng = np.random.default_rng(3)


def generic_face():
    """실제 사진 한 장에서 MediaPipe가 짐작한 얼굴(mm, x=옆, y=위, z=앞)."""
    import json, mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    import headscan
    pr = json.load(open('scans/personC-recent/process.json'))
    name = [f for f in pr['frames'] if f.get('front')][0]['name']
    with vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(headscan.MODEL)), num_faces=1)) as lm:
        r = lm.detect(mp.Image.create_from_file(f'scans/personC-recent/images/{name}'))
    Q = np.array([[p.x * pr['W'], -p.y * pr['H'], -p.z * pr['W']] for p in r.face_landmarks[0]])
    Q = (Q - Q[[234, 454]].mean(0)) * geom.iris_scale(Q)
    return Q


G = generic_face()
T = G.copy()
T[:, 2] *= 1.15                                                   # 얼굴 전체가 15% 깊음
d = np.linalg.norm(T - T[4], axis=1)
T[:, 2] += 6 * np.clip(1 - d / 28, 0, 1)                           # 코 둘레가 6mm 더 나옴

W_, H_, FOV = 1280, 720, 30.0
K = moving.K_of(FOV, W_, H_)
cam = lambda P: P * np.array([1, -1, -1])                          # 머리 좌표(y위 z앞) → 카메라 좌표(y아래 z먼 쪽)
_, _, oval = fit.mesh()
obs, rot_mp, yaws = [], [], []
for yaw in np.linspace(-50, 50, 60):
    R = rot('y', yaw) @ rot('x', rng.normal(0, 5)) @ rot('z', rng.normal(0, 3))
    p = cam(T @ R.T) + np.array([rng.normal(0, 15), rng.normal(0, 10), 1500.0])
    uv = (p @ K.T)[:, :2] / p[:, 2:]
    uv[oval, 0] += 10 * np.sin(np.radians(yaw)) * K[0, 0] / 1500  # 옆선 점이 윤곽을 따라 10mm쯤 미끄러짐
    uv += rng.normal(0, 1.2, uv.shape)
    bad = rng.random(478) < 0.05
    uv[bad] += rng.normal(0, 20, (bad.sum(), 2))
    obs.append(uv)
    C = np.diag([1, -1, -1])
    rot_mp.append(C @ (rot('y', yaw * 0.92 + rng.normal(0, 3)) @ rot('x', rng.normal(0, 3))) @ C)  # MediaPipe 방향 짐작: 8% 덜 돌았다고 봄 + 3° 흔들림
    yaws.append(yaw)
obs, rot_mp = np.array(obs), np.array(rot_mp)
ref = int(np.argmin(np.abs(yaws)))
rot_rel = np.array([R @ rot_mp[ref].T for R in rot_mp])
init = cam(G) * 3.0                                                 # MediaPipe 짐작, 단위도 다름


def score(X, name):
    s, R, t = fit.similarity(X, cam(T))
    A = s * X @ R.T + t
    rms = np.sqrt(np.nanmean(np.sum((A[:468] - cam(T)[:468]) ** 2, 1)))
    Hd = geom.to_head(X, *geom.head_frame(X), geom.iris_scale(X))
    m = geom.measure(Hd)
    w = abs(Hd[454, 0] - Hd[234, 0]); dep = Hd[1, 2] - (Hd[234, 2] + Hd[454, 2]) / 2
    print(f'{name:<22} 모양 오차 {rms:5.2f}mm  깊이/폭 {dep / w:.3f}  콧대 {m["nose_bridge_height_mm"]:5.1f}  코끝 {m["nose_projection_mm"]:5.1f}  광대 {m["cheek_forward_mm"]:5.1f}')
    return rms


Ht = geom.to_head(cam(T), *geom.head_frame(cam(T)), geom.iris_scale(cam(T)))
mt = geom.measure(Ht)
wt = abs(Ht[454, 0] - Ht[234, 0]); dt = Ht[1, 2] - (Ht[234, 2] + Ht[454, 2]) / 2
print(f'{"정답":<22} 모양 오차  0.00mm  깊이/폭 {dt / wt:.3f}  콧대 {mt["nose_bridge_height_mm"]:5.1f}  코끝 {mt["nose_projection_mm"]:5.1f}  광대 {mt["cheek_forward_mm"]:5.1f}')
score(cam(G), 'MediaPipe 짐작(출발)')
info = {}
X0, Ps0, err0, _ = moving.reconstruct(obs, init, W_, H_, FOV, rot_rel=rot_rel, info=info)
r_old = score(X0, '예전: 점마다 따로')
keep = info['keep']
import os
X1, Ps1, errs, h = fit.fit(obs[keep], K, X0, Ps0, init, rot_rel[keep], verbose="-v" in sys.argv, shape_weight=float(os.environ.get("SHAPE_W", 0.5)), iters=12)
r_new = score(X1, '새로: 모양 제약 맞추기')
print(f'오차 중간값 {err0:.2f}px → {np.nanmedian(errs):.2f}px, 사진 {len(keep)}장')
ok = r_new < r_old * 0.7
print('통과: 모양 오차가 30% 넘게 줄었어요' if ok else '실패: 모양 오차가 충분히 줄지 않았어요')
sys.exit(0 if ok else 1)
