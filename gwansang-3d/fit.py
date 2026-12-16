"""얼굴 모양 제약을 넣어 3D 얼굴 점과 사진별 머리 자세를 한꺼번에 맞추기 (numpy만 사용).

moving.reconstruct 는 점 478개를 하나하나 따로 삼각측량해서,
 - 2D 점이 1~2px 흔들리면 3D가 울퉁불퉁해지고,
 - '더 돌고 납작한 얼굴'과 '덜 돌고 깊은 얼굴'을 구분하기 어려웠고(바릴리프 모호성),
 - 고개를 돌리면 윤곽선을 따라 미끄러지는 얼굴 옆선 점이 모양을 비틀었다.

여기서는 세 가지를 같이 푼다.
 1. 사진 위 점과 맞을 것 (재투영 오차). 점이 그 사진에서 비스듬히 보이면(옆선·반대쪽 볼) 덜 믿는다.
 2. 이웃 점과의 '모양'이 MediaPipe 얼굴 그물의 모양과 크게 다르지 않을 것 (그물 라플라시안).
    전체 비율이나 코 높이는 데이터가 바꿀 수 있지만, 점 하나만 튀는 것은 막는다.
 3. 사진마다 고개 방향이 MediaPipe가 따로 짐작한 방향과 크게 다르지 않을 것.
    이것이 '돌림 각도 ↔ 깊이' 맞바꿈을 붙잡아 준다.
"""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import geom

HERE = Path(__file__).parent


def _connections():
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as FC
    E = sorted({tuple(sorted((c.start, c.end))) for c in FC.FACE_LANDMARKS_TESSELATION})
    oval = sorted({i for c in FC.FACE_LANDMARKS_FACE_OVAL for i in (c.start, c.end)})
    return E, oval


def mesh():
    """MediaPipe 얼굴 그물: 이웃 선(edges)과 삼각형(tris). 한 번 만들어 mesh.json 에 저장해 둔다."""
    path = HERE / 'mesh.json'
    if path.exists():
        d = json.loads(path.read_text(encoding='utf-8'))
        return np.array(d['edges']), np.array(d['tris']), d['oval']
    E, oval = _connections()
    nb = defaultdict(set)
    for a, b in E:
        nb[a].add(b); nb[b].add(a)
    tris = sorted({tuple(sorted((a, b, c))) for a, b in E for c in nb[a] & nb[b]})
    path.write_text(json.dumps({'edges': E, 'tris': tris, 'oval': oval}), encoding='utf-8')
    return np.array(E), np.array(tris), oval


def laplacian(n, E):
    """(L X)_i = X_i - 이웃 점들의 평균. 이웃이 없는 점(홍채)은 0."""
    A = np.zeros((n, n))
    for a, b in E:
        A[a, b] = A[b, a] = 1
    deg = A.sum(1)
    L = np.eye(n) - np.divide(A, deg[:, None], out=np.zeros_like(A), where=deg[:, None] > 0)
    L[deg == 0] = 0
    return L


def vertex_normals(X, tris):
    fwd = geom.unit(X[1] - (X[234] + X[454]) / 2)
    width = np.linalg.norm(X[454] - X[234])
    center = X[:468].mean(0) - fwd * 0.6 * width          # 머리 속 한 점: 바깥 방향을 정하는 기준
    nrm = np.zeros_like(X)
    a, b, c = X[tris[:, 0]], X[tris[:, 1]], X[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    out = np.sign(np.einsum('ij,ij->i', fn, (a + b + c) / 3 - center))
    fn *= out[:, None]
    for k in range(3):
        np.add.at(nrm, tris[:, k], fn)
    nrm[468:] = fwd                                          # 홍채는 정면 방향
    return nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)


def similarity(A, B):
    """B ≈ s R A + t 가 되는 (s, R, t). 점이 NaN이면 뺀다."""
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    a, b = A[ok], B[ok]
    ma, mb = a.mean(0), b.mean(0)
    U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((a - ma) ** 2).sum()
    return s, R, mb - s * R @ ma


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _expmap(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = _skew(w / th)
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k


def _logmap(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _polar(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def fit(obs, K, X0, Ps0, prior, rot_mp, iters=25, sigma_px=1.5, sigma_rot_deg=6.0,
        shape_weight=0.5, huber_px=3.0, verbose=False):
    """obs: (n,478,2) 픽셀, K: 카메라 행렬, X0: (478,3) 출발 3D, Ps0: (n,3,4) 출발 자세,
    prior: (478,3) MediaPipe가 한 장에서 짐작한 3D(단위·방향 상관없음, 모양만 씀),
    rot_mp: (n,3,3) MediaPipe가 사진마다 짐작한 머리 방향(같은 기준에서의 상대 방향).
    반환: X, Ps, 사진별 오차 중간값(px), 기록."""
    n, m = obs.shape[:2]
    E, tris, oval = mesh()
    L = laplacian(m, E)
    LtL3 = np.kron(L.T @ L, np.eye(3))
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    X, Rs, ts = X0.copy(), Ps0[:, :, :3].copy(), Ps0[:, :, 3].copy()
    srot = np.radians(sigma_rot_deg)
    lam = shape_weight * n / sigma_px ** 2
    mu = 1e-3 * n / sigma_px ** 2
    hist = []

    def project(R, t, Y):
        p = Y @ R.T + t
        return p, np.stack([f * p[:, 0] / p[:, 2] + cx, f * p[:, 1] / p[:, 2] + cy], 1)

    for it in range(iters):
        nrm = vertex_normals(X, tris)
        s, Rp, tp = similarity(prior, X)                    # 짐작한 모양을 지금 3D에 맞춰 놓고 그 '모양'만 씀
        Xp = s * prior @ Rp.T + tp
        dp = L @ Xp
        Aglob = _polar(sum(Rm.T @ R for Rm, R in zip(rot_mp, Rs)))   # MediaPipe 방향 → 우리 기준
        # --- 1) 사진별 가중치: 점이 이 사진에서 얼마나 정면으로 보이나 × 튀는 값 누르기(Huber)
        W = np.zeros((n, m)); res = []
        for i in range(n):
            p, uv = project(Rs[i], ts[i], X)
            view = -p / np.linalg.norm(p, axis=1, keepdims=True)
            cos = np.einsum('ij,ij->i', nrm @ Rs[i].T, view)
            wv = np.clip((cos - 0.1) / 0.4, 0, 1)
            r = np.linalg.norm(obs[i] - uv, axis=1)
            wh = np.minimum(1, huber_px / np.maximum(r, 1e-9))
            W[i] = np.where(np.isfinite(r), wv * wh, 0)
            res.append(np.nanmedian(r[wv > 0.5]) if (wv > 0.5).any() else np.nan)
        hist.append(float(np.nanmedian(res)))
        if verbose:
            print(f'  {it:2d}: 오차 중간값 {hist[-1]:.2f}px')
        # --- 2) 3D 점 고치기: 사진과 맞추기 + 그물 모양 + 아주 약한 제자리 붙잡기
        Hb = np.zeros((m, 3, 3)); gb = np.zeros((m, 3))
        for i in range(n):
            p, uv = project(Rs[i], ts[i], X)
            r = obs[i] - uv
            z = p[:, 2]
            Jp = np.zeros((m, 2, 3))
            Jp[:, 0, 0] = f / z; Jp[:, 0, 2] = -f * p[:, 0] / z ** 2
            Jp[:, 1, 1] = f / z; Jp[:, 1, 2] = -f * p[:, 1] / z ** 2
            J = Jp @ Rs[i]
            w = W[i] / sigma_px ** 2
            ok = np.isfinite(r).all(1)
            w = np.where(ok, w, 0); r = np.where(ok[:, None], r, 0)
            Hb += w[:, None, None] * np.einsum('kai,kaj->kij', J, J)
            gb += w[:, None] * np.einsum('kai,ka->ki', J, r)
        Hm = np.zeros((3 * m, 3 * m))
        for j in range(m):
            Hm[3 * j:3 * j + 3, 3 * j:3 * j + 3] = Hb[j]
        Hm += lam * LtL3 + mu * np.eye(3 * m)
        g = gb.ravel() + lam * (L.T @ (dp - L @ X)).ravel() + mu * (Xp - X).ravel()
        X = X + np.linalg.solve(Hm, g).reshape(m, 3)
        # --- 3) 사진마다 머리 자세 고치기: 사진과 맞추기 + MediaPipe가 본 방향과 너무 다르지 않게
        for i in range(n):
            for _ in range(2):
                p, uv = project(Rs[i], ts[i], X)
                r = obs[i] - uv
                ok = np.isfinite(r).all(1) & (W[i] > 0)
                z = p[:, 2]
                Jp = np.zeros((m, 2, 3))
                Jp[:, 0, 0] = f / z; Jp[:, 0, 2] = -f * p[:, 0] / z ** 2
                Jp[:, 1, 1] = f / z; Jp[:, 1, 2] = -f * p[:, 1] / z ** 2
                RX = X @ Rs[i].T
                Jw = -Jp @ np.array([_skew(v) for v in RX])          # 회전 조금(왼쪽 곱)
                J6 = np.concatenate([Jw, Jp], 2)[ok]
                w = (W[i][ok] / sigma_px ** 2)
                H6 = np.einsum('k,kai,kaj->ij', w, J6, J6)
                g6 = np.einsum('k,kai,ka->i', w, J6, r[ok])
                e = _logmap(rot_mp[i] @ Aglob @ Rs[i].T)            # 목표 방향까지 남은 회전
                H6[:3, :3] += np.eye(3) / srot ** 2
                g6[:3] += e / srot ** 2
                d = np.linalg.solve(H6 + 1e-6 * np.eye(6), g6)
                Rs[i] = _expmap(d[:3]) @ Rs[i]
                ts[i] = ts[i] + d[3:]
    Ps = np.concatenate([Rs, ts[:, :, None]], 2)
    errs = []
    for i in range(n):
        p, uv = project(Rs[i], ts[i], X)
        e = np.linalg.norm(obs[i] - uv, axis=1)
        errs.append(float(np.nanmedian(e[W[i] > 0.5])) if (W[i] > 0.5).any() else np.nan)
    return X, Ps, np.array(errs), {'history': hist}
