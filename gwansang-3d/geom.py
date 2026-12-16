"""3D 얼굴 점 계산과 측정 (numpy만 사용).

흐름: 여러 사진의 2D 얼굴 점 + 카메라 위치 → 삼각측량으로 3D 점 → 홍채로 mm 맞추기
→ 머리 기준 좌표로 돌려 세우기 → 항목별 측정.
머리 기준 좌표로 돌려 세우기 때문에, 찍을 때 고개를 숙이거나 기울여도 측정값이 같아야 한다.
"""
import numpy as np

IRIS_MM = 11.7  # 성인 홍채 가로 지름 평균(대략 일정)

# MediaPipe Face Mesh 점 번호 (얼굴 점 478개 중 측정에 쓰는 것)
L = dict(
    forehead=10, glabella=9, nasion=168, bridge=6, nose_tip=1, subnasale=2, chin=152,
    lip_top=0, lip_bottom=17, mouth_l=61, mouth_r=291,
    side_l=234, side_r=454,               # 얼굴 옆선(대략 귀 앞, 눈 높이)
    under_eye_l=145, under_eye_r=374,     # 아래 눈꺼풀 가운데(눈 아래 뼈 대신 쓰는 근사)
    eye_out_l=33, eye_in_l=133, eye_in_r=362, eye_out_r=263,
    upper_lid_l=159, upper_lid_r=386, brow_l=105, brow_r=334,
    cheek_l=116, cheek_r=345, ala_l=129, ala_r=358,
    iris_l=(469, 471), iris_r=(474, 476),
)


def unit(v):
    return v / np.linalg.norm(v)


def triangulate_point(Ps, xs):
    """Ps: (k,3,4) 카메라 [R|t], xs: (k,2) 정규화 좌표 → 3D 점 (DLT)."""
    A = []
    for P, (x, y) in zip(Ps, xs):
        A.append(x * P[2] - P[0])
        A.append(y * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.asarray(A))
    X = vt[-1]
    return X[:3] / X[3]


def reproj_err(P, X, x):
    p = P @ np.append(X, 1.0)
    if p[2] <= 1e-9:
        return np.inf
    return np.linalg.norm(p[:2] / p[2] - x)


def triangulate_all(Ps, centers, obs, focal, px_thresh=6.0, max_angle_deg=75.0):
    """여러 사진에서 찾은 얼굴 점을 3D로.

    Ps: (n,3,4) 카메라 [R|t], centers: (n,3) 카메라 위치,
    obs: (n,478,2) 정규화 좌표 (얼굴을 못 찾은 사진은 NaN),
    focal: 픽셀 오차를 정규화 단위로 바꾸는 초점거리(px).
    반환: (478,3) 3D 점, (478,) 쓴 사진 수
    """
    n, m, _ = obs.shape
    thr = px_thresh / focal
    X = np.full((m, 3), np.nan)
    used = np.zeros(m, int)
    ok_view = ~np.isnan(obs[..., 0])
    # 1차: 모든 사진으로 삼각측량 후 오차 큰 사진 빼기
    for j in range(m):
        idx = np.where(ok_view[:, j])[0]
        if len(idx) < 3:
            continue
        for _ in range(3):
            Xj = triangulate_point(Ps[idx], obs[idx, j])
            e = np.array([reproj_err(Ps[i], Xj, obs[i, j]) for i in idx])
            keep = idx[e < max(thr, np.median(e) * 2.5)]
            if len(keep) == len(idx) or len(keep) < 3:
                break
            idx = keep
        X[j], used[j] = Xj, len(idx)
    # 2차: 점이 카메라 쪽을 보고 있는 사진만 쓰기 (옆얼굴 사진에서 반대쪽 볼은 MediaPipe가 짐작으로 찍음)
    head = np.nanmean(X, axis=0)
    cosmax = np.cos(np.radians(max_angle_deg))
    for j in range(m):
        if np.isnan(X[j, 0]):
            continue
        normal = unit(X[j] - head)
        idx = [i for i in np.where(ok_view[:, j])[0]
               if np.dot(unit(centers[i] - X[j]), normal) > cosmax
               and reproj_err(Ps[i], X[j], obs[i, j]) < max(thr * 3, 1e-9)]
        if len(idx) >= 3:
            X[j] = triangulate_point(Ps[idx], obs[idx, j])
            used[j] = len(idx)
    return X, used


def iris_scale(X):
    """홍채 지름(3D)을 11.7mm로 보고 mm 배율을 구함."""
    ds = [np.linalg.norm(X[a] - X[b]) for a, b in (L['iris_l'], L['iris_r'])]
    ds = [d for d in ds if np.isfinite(d) and d > 0]
    if not ds:
        raise ValueError('홍채 점을 3D로 만들지 못했어요')
    return IRIS_MM / float(np.mean(ds))


def head_frame(X):
    """머리 기준 좌표: 원점=양쪽 얼굴 옆선 가운데, x=옆, u=위, f=앞.

    '위' 방향은 프랑크푸르트 수평면(귀 위쪽–눈 아래 뼈)을 근사한 면의 법선이다.
    MediaPipe에는 귀 점이 없어서 얼굴 옆선(234, 454)과 아래 눈꺼풀(145, 374)로 대신한다.
    """
    sl, sr = X[L['side_l']], X[L['side_r']]
    O = (sl + sr) / 2
    pts = np.array([sl, sr, X[L['under_eye_l']], X[L['under_eye_r']]])
    _, _, vt = np.linalg.svd(pts - pts.mean(0))
    up = vt[-1]
    if np.dot(up, X[L['forehead']] - O) < 0:
        up = -up
    side = unit((sr - sl) - np.dot(sr - sl, up) * up)
    fwd = np.cross(up, side)
    if np.dot(fwd, X[L['nose_tip']] - O) < 0:
        fwd = -fwd
    R = np.stack([side, up, fwd])  # 행: x, u, f
    return O, R


def to_head(X, O, R, scale):
    return (X - O) @ R.T * scale


def measure(H):
    """H: 머리 기준 좌표(mm)의 3D 점 → 측정값(mm, 도)."""
    g = lambda k: H[L[k]]
    x, u, f = (lambda k: g(k)[0]), (lambda k: g(k)[1]), (lambda k: g(k)[2])
    avg = lambda a, b, fn: (fn(a) + fn(b)) / 2
    top, mid, low = u('forehead') - u('nasion'), u('nasion') - u('subnasale'), u('subnasale') - u('chin')
    tot = top + mid + low
    mouth_mid = (u('lip_top') + u('lip_bottom')) / 2
    eye_len = (np.linalg.norm(g('eye_out_l') - g('eye_in_l')) + np.linalg.norm(g('eye_out_r') - g('eye_in_r'))) / 2
    fh = g('forehead') - g('glabella')
    return {
        'face_width_mm': float(np.linalg.norm(g('side_r') - g('side_l'))),
        'face_length_mm': float(u('forehead') - u('chin')),
        'samjeong_mm': [float(top), float(mid), float(low)],
        'samjeong_ratio': [float(top / tot), float(mid / tot), float(low / tot)],
        'mouth_corner_lift_mm': float(avg('mouth_l', 'mouth_r', u) - mouth_mid),
        'mouth_corner_vs_side_mm': float(avg('mouth_l', 'mouth_r', u) - avg('side_l', 'side_r', u)),
        'nose_projection_mm': float(f('nose_tip') - avg('ala_l', 'ala_r', f)),
        'nose_bridge_height_mm': float(f('bridge') - avg('eye_in_l', 'eye_in_r', f)),
        'cheek_forward_mm': float(avg('cheek_l', 'cheek_r', f) - avg('side_l', 'side_r', f)),
        'brow_ridge_mm': float(avg('brow_l', 'brow_r', f) - avg('upper_lid_l', 'upper_lid_r', f)),
        'forehead_slope_deg': float(np.degrees(np.arctan2(fh[2], fh[1]))),
        'eye_gap_ratio': float(np.linalg.norm(g('eye_in_r') - g('eye_in_l')) / eye_len),
    }


LABELS = {
    'face_width_mm': '얼굴 폭 (양쪽 옆선)',
    'face_length_mm': '얼굴 길이 (이마 위쪽~턱)',
    'samjeong_mm': '삼정 길이 (상정·중정·하정)',
    'samjeong_ratio': '삼정 비율',
    'mouth_corner_lift_mm': '입꼬리 높이 (입 가운데 기준, +면 올라감)',
    'mouth_corner_vs_side_mm': '입꼬리 높이 (얼굴 옆선 기준)',
    'nose_projection_mm': '코끝이 나온 정도 (콧방울 기준)',
    'nose_bridge_height_mm': '콧대 높이 (눈 안쪽 끝 기준)',
    'cheek_forward_mm': '광대 앞쪽 돌출 (얼굴 옆선 기준)',
    'brow_ridge_mm': '눈썹뼈 돌출 (윗눈꺼풀 기준)',
    'forehead_slope_deg': '이마 기울기 (+면 앞으로, -면 뒤로 누움)',
    'eye_gap_ratio': '눈 사이 ÷ 눈 길이',
}


def measure_2d(uv):
    """사진 한 장(2D)으로 잰 값: 비교용. uv: (478,2) 픽셀, y는 아래로 증가.
    사진 앱이 하는 방식 그대로라, 고개를 기울이면 값이 바뀐다."""
    g = lambda k: uv[L[k]]
    iris = np.mean([np.linalg.norm(uv[a] - uv[b]) for a, b in (L['iris_l'], L['iris_r'])])
    mm = IRIS_MM / iris
    y = lambda k: -g(k)[1] * mm      # 위가 + 가 되게
    top, mid, low = y('forehead') - y('nasion'), y('nasion') - y('subnasale'), y('subnasale') - y('chin')
    tot = top + mid + low
    mouth = (y('mouth_l') + y('mouth_r')) / 2
    return {
        'face_width_mm': float(np.linalg.norm(g('side_r') - g('side_l')) * mm),
        'samjeong_ratio': [float(top / tot), float(mid / tot), float(low / tot)],
        'mouth_corner_lift_mm': float(mouth - (y('lip_top') + y('lip_bottom')) / 2),
        'mouth_corner_vs_side_mm': float(mouth - (y('side_l') + y('side_r')) / 2),
        'eye_gap_ratio': float(np.linalg.norm(g('eye_in_r') - g('eye_in_l')) /
                               ((np.linalg.norm(g('eye_out_l') - g('eye_in_l')) + np.linalg.norm(g('eye_out_r') - g('eye_in_r'))) / 2)),
    }


# 정면 사진에서 바로 잴 수 있는 값(평면 값). 3D로 합치면 화각을 모를 때 흔들리지만,
# 정면 사진 여러 장의 중앙값은 화각과 거의 상관없이 일정하다. 깊이 값만 3D에서 가져온다.
FRONT_KEYS = ('face_width_mm', 'samjeong_ratio', 'mouth_corner_lift_mm', 'eye_gap_ratio')
