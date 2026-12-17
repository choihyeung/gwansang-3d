"""가짜 머리로 확인: 3D 계산이 맞는지, 고개를 기울여 찍어도 측정값이 같은지."""
import numpy as np
import geom
from geom import L

rng = np.random.default_rng(0)


def fake_head():
    """mm 단위 가짜 머리. x=옆, y=위, z=앞."""
    t = rng.uniform(-1.3, 1.3, 478); p = rng.uniform(-1.0, 1.0, 478)
    H = np.stack([75 * np.sin(t) * np.cos(p), 100 * np.sin(p), 95 * np.cos(t) * np.cos(p)], 1)
    pts = dict(forehead=(0, 62, 82), glabella=(0, 28, 96), nasion=(0, 18, 95), bridge=(0, 5, 100),
               nose_tip=(0, -22, 118), subnasale=(0, -32, 102), chin=(0, -95, 82),
               lip_top=(0, -42, 100), lip_bottom=(0, -58, 98), mouth_l=(-25, -48, 88), mouth_r=(25, -48, 88),
               side_l=(-70, 0, 20), side_r=(70, 0, 20), under_eye_l=(-32, -6, 78), under_eye_r=(32, -6, 78),
               eye_out_l=(-45, 2, 72), eye_in_l=(-17, 2, 82), eye_in_r=(17, 2, 82), eye_out_r=(45, 2, 72),
               upper_lid_l=(-31, 8, 80), upper_lid_r=(31, 8, 80), brow_l=(-31, 20, 86), brow_r=(31, 20, 86),
               cheek_l=(-48, -18, 72), cheek_r=(48, -18, 72), ala_l=(-17, -28, 100), ala_r=(17, -28, 100))
    for k, v in pts.items():
        H[L[k]] = v
    for i, k in enumerate(L['brow_band']):            # 눈썹 띠: 눈썹 높이(20) 둘레에 흩어 둠
        side = -1 if i < 10 else 1
        H[k] = (side * (18 + 4 * (i % 5)), 20 + (2 if i % 10 < 5 else -2), 86)
    for c, (a, b) in ((-31, L['iris_l']), (31, L['iris_r'])):
        H[a] = (c - 5.85, 3, 81); H[b] = (c + 5.85, 3, 81)
    return H


def rot(ax, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return {'x': np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            'y': np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            'z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[ax]


def scan(W, noise_px=1.0, outliers=0.05, f=1000.0):
    """세계 좌표의 머리 W를 반원으로 돌며 찍은 것처럼 만들고 3D로 되살림."""
    center = W.mean(0)
    radius = 2.6 * np.ptp(W[:, 0])  # 머리 크기에 맞춘 촬영 거리(약 35~40cm)
    Ps, Cs, obs = [], [], []
    for yaw in np.linspace(-80, 80, 40):
        C = center + rot('y', yaw) @ np.array([0, 0, radius])
        z = (center - C) / np.linalg.norm(center - C)
        x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
        R = np.stack([x, y, z]); t = -R @ C
        P = np.hstack([R, t[:, None]])
        p = (W @ R.T + t); uv = p[:, :2] / p[:, 2:]
        uv += rng.normal(0, noise_px / f, uv.shape)
        bad = rng.random(478) < outliers           # MediaPipe가 가끔 엉뚱하게 찍는 점 흉내
        uv[bad] += rng.normal(0, 30 / f, (bad.sum(), 2))
        Ps.append(P); Cs.append(C); obs.append(uv)
    X, used = geom.triangulate_all(np.array(Ps), np.array(Cs), np.array(obs), f)
    s = geom.iris_scale(X)
    O, R = geom.head_frame(X)
    return geom.to_head(X, O, R, s), geom.measure(geom.to_head(X, O, R, s))


def flat(m):
    return np.array([x for v in m.values() for x in (v if isinstance(v, list) else [v])])


H0 = fake_head()
truth = geom.measure(geom.to_head(H0, *geom.head_frame(H0), 1.0))

# 1) 똑바로 찍은 경우: 3D로 되살린 값이 실제 값과 맞는가
_, m1 = scan(H0)
# 2) 고개를 숙이고(20도) 갸웃(15도) 돌린(10도) 채로, 다른 단위(×0.37)와 위치에서 찍은 경우
W = (H0 @ (rot('x', 20) @ rot('z', 15) @ rot('y', 10)).T) * 0.37 + np.array([5, -3, 2])
_, m2 = scan(W)

print(f"{'항목':<34}{'실제':>9}{'똑바로':>9}{'기울임':>9}")
for k in truth:
    a, b, c = (np.atleast_1d(m[k]) for m in (truth, m1, m2))
    for i in range(len(a)):
        print(f"{geom.LABELS[k][:30]:<34}{a[i]:>9.2f}{b[i]:>9.2f}{c[i]:>9.2f}")

ABS_MM = ('mouth_corner_lift_mm', 'brow_ridge_mm', 'brow_lr_height_mm')   # 차이 값이라 % 대신 mm로 비교


def check(m):
    """길이는 실제 대비 %, 비율·각도는 그대로 비교."""
    worst = {}
    for k in truth:
        a, b = np.atleast_1d(truth[k]), np.atleast_1d(m[k])
        if k.endswith('_mm') and k not in ABS_MM:
            worst[k] = (np.abs(b - a) / np.abs(a)).max() * 100
        else:
            worst[k] = np.abs(b - a).max()
    return worst

for name, m in (('똑바로', m1), ('기울여 찍음', m2)):
    w = check(m)
    big = {k: v for k, v in w.items() if (k.endswith('_mm') and v > 3) or (not k.endswith('_mm') and v > (1.0 if 'deg' in k else 0.05)) or (k in ABS_MM and v > 0.6)}
    print(f"{name}: 길이 최대 오차 {max(v for k, v in w.items() if k.endswith('_mm') and k not in ABS_MM):.1f}%, "
          f"이마 각도 오차 {w['forehead_slope_deg']:.2f}도, 비율 오차 {max(w['samjeong_ratio'], w['eye_gap_ratio']):.3f}")
    assert not big, f'{name} 오차 큼: {big}'
print('통과: 고개를 숙이고 갸웃해서 찍어도 같은 기준으로 측정됨 (길이 오차는 주로 홍채 자에서 나옴)')
