"""가짜 머리로 확인: 카메라는 고정, 머리가 좌우로 돌고 끄덕일 때도 3D 측정이 맞는가."""
import numpy as np
import geom, moving
from test_geom import fake_head, rot, truth

rng = np.random.default_rng(1)
W, H, FOV = 1920, 1080, 30.0          # 포토월처럼 조금 당겨 찍은 화면
K = moving.K_of(FOV, W, H)
H0 = fake_head()

obs = []
for yaw in np.linspace(-35, 35, 50):   # 고개를 좌우로 35도씩
    R = rot('y', yaw) @ rot('x', rng.normal(0, 6)) @ rot('z', rng.normal(0, 4)) @ rot('y', 180)
    p = H0 @ R.T + np.array([rng.normal(0, 20), rng.normal(0, 10), 900.0])   # 90cm 앞
    uv = (p @ K.T)[:, :2] / p[:, 2:]
    uv += rng.normal(0, 1.0, uv.shape)
    bad = rng.random(478) < 0.05
    uv[bad] += rng.normal(0, 25, (bad.sum(), 2))
    obs.append(uv)
obs = np.array(obs)

# MediaPipe가 한 장에서 짐작한 3D 흉내: 깊이를 20% 틀리게, 점마다 3mm 흔들림
init = (H0 @ rot('y', 180).T) * np.array([1, 1, 0.8]) + rng.normal(0, 3, H0.shape)
init = init * 4.2  # 단위도 다름(픽셀 단위)

fov, (X, Ps, err, yaw_range) = moving.best_fov(obs, init, W, H)
s = geom.iris_scale(X)
O, R = geom.head_frame(X)
m = geom.measure(geom.to_head(X, O, R, s))

print(f'고른 화각 {fov}도 (실제 {FOV}), 재투영 오차 {err:.2f}px, 머리 회전 범위 {yaw_range:.0f}도')
print(f"{'항목':<34}{'실제':>9}{'되살림':>9}")
for k in truth:
    a, b = np.atleast_1d(truth[k]), np.atleast_1d(m[k])
    for i in range(len(a)):
        print(f"{geom.LABELS[k][:30]:<34}{a[i]:>9.2f}{b[i]:>9.2f}")
