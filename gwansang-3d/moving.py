"""카메라는 그대로, 머리가 움직이는 영상용 (포토월·공항·인터뷰, 고정한 휴대폰 앞에서 고개 돌리기).

배경이 아니라 얼굴 점 자체로 머리 자세를 계산한다.
머리 기준으로 보면 '머리가 돈 것'은 '카메라가 머리 둘레를 돈 것'과 같아서,
자세 계산(solvePnP)과 삼각측량을 번갈아 반복해 3D 얼굴 점을 맞춘다.
"""
import numpy as np
import cv2
import geom

# 머리 자세를 잡을 때 쓰는 단단한 점들 (표정에 덜 움직이는 이마·코·눈 안쪽·얼굴 옆선)
RIGID = [10, 9, 168, 6, 197, 195, 5, 4, 1, 2, 133, 362, 33, 263, 234, 454, 127, 356, 93, 323, 70, 300, 105, 334]


def K_of(fov_deg, W, H):
    f = (W / 2) / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def reconstruct(obs_px, init_X, W, H, fov_deg, iters=6, rot_rel=None, info=None):
    """obs_px: (n,478,2) 픽셀, init_X: (478,3) 대략의 3D 얼굴(MediaPipe가 한 장에서 짐작한 것).
    rot_rel: (n,3,3) MediaPipe가 사진마다 따로 추정한 머리 방향(기준 사진 대비). 있으면 출발점으로 쓰고,
    거기서 25도 넘게 벗어난 자세(거울처럼 뒤집힌 해)는 버린다.
    반환: 3D 점, 프레임별 [R|t], 재투영 오차 중간값(px), 머리 회전 범위(도)."""
    K = K_of(fov_deg, W, H)
    f = K[0, 0]
    norm = (obs_px - K[:2, 2]) / f
    X = init_X.copy()
    for _ in range(iters):
        fwd = geom.unit(X[1] - (X[234] + X[454]) / 2)       # 머리의 앞 방향(코 쪽)
        cand = []
        for i, uv in enumerate(obs_px):
            obj, img = X[RIGID].astype(np.float64), uv[RIGID].astype(np.float64)
            if rot_rel is not None:
                R0 = rot_rel[i]
                Y = obj @ R0.T
                z = f * np.ptp(Y[:, 0]) / max(np.ptp(img[:, 0]), 1e-6)
                c = Y.mean(0)
                t0 = z * np.linalg.solve(K, np.array([*img.mean(0), 1.0])) - c
                ok, rv, tv = cv2.solvePnP(obj, img, K, None, cv2.Rodrigues(R0)[0], t0.reshape(3, 1),
                                          useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            else:
                ok, rv, tv = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            R, _ = cv2.Rodrigues(rv)
            if rot_rel is not None:
                ang = np.degrees(np.arccos(np.clip((np.trace(R @ rot_rel[i].T) - 1) / 2, -1, 1)))
                if ang > 25:
                    continue
            fc = R @ fwd
            if fc[2] >= 0 or tv[2, 0] <= 0:          # 얼굴이 카메라 반대쪽을 보거나 카메라 뒤에 있음 = 잘못 풀린 자세
                continue
            P = np.hstack([R, tv])
            e = np.median([geom.reproj_err(P, X[j], norm[i, j]) * f for j in RIGID])
            cand.append((i, P, (-R.T @ tv).ravel(), e, np.degrees(np.arctan2(fc[0], -fc[2]))))
        if len(cand) < 5:
            break
        lim = max(4.0, 3 * np.median([c[3] for c in cand]))   # 오차가 유난히 큰 사진은 뺌
        cand = [c for c in cand if c[3] <= lim]
        keep = [c[0] for c in cand]
        Ps, Cs = np.array([c[1] for c in cand]), np.array([c[2] for c in cand])
        Xn, used = geom.triangulate_all(Ps, Cs, norm[keep], f)
        good = np.isfinite(Xn).all(1)
        X[good] = Xn[good]
    if len(cand) < 5:
        return X, np.zeros((0, 3, 4)), float('inf'), 0.0
    if info is not None:            # 과정 보기용: 어떤 사진의 자세를 풀었는지
        info.update(keep=keep, Ps=Ps, K=K)
    errs = [geom.reproj_err(P, X[j], norm[i, j]) * f for P, i in zip(Ps, keep) for j in RIGID]
    yaws = [c[4] for c in cand]
    return X, Ps, float(np.median(errs)), float(np.ptp(yaws))


def best_fov(obs_px, init_X, W, H, fovs=(5, 10, 15, 25, 35, 45, 55, 65, 75)):
    """화각을 모르면 여러 값으로 해 보고 오차가 가장 작은 것을 고름."""
    results = [(fov, *reconstruct(obs_px, init_X, W, H, fov, iters=3)) for fov in fovs]
    fov = min(results, key=lambda r: r[3])[0]
    return fov, reconstruct(obs_px, init_X, W, H, fov)
