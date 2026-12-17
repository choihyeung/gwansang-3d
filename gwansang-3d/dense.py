"""촘촘한 3D: 이미 잰 영상(카메라 고정, 고개를 돌림)으로 가우시안 스플래팅 얼굴을 만들어요.

생각: 고개가 돈 영상은 '머리는 가만히 있고 카메라가 돈 영상'과 같아요.
  1. 3D 얼굴 점(landmarks_head.json, 머리 기준 mm)과 사진마다의 2D 점으로 사진마다 카메라 위치를 구해요 (solvePnP).
  2. 얼굴 둘레 밖(배경, 몸)은 투명하게 지운 사진을 만들어요. 배경은 머리와 같이 움직이지 않아서 섞이면 안 돼요.
  3. COLMAP 글 형식(cameras.txt, images.txt, points3D.txt)으로 써서 Brush(가우시안 스플래팅)로 학습해요.
  4. 학습된 점(스플랫)의 가운데 단면에서 이마 기울기, 턱이 앞으로 나온 정도를 재요 (measure_profile).

실행: .venv/bin/python dense.py scans/personC-recent [--steps 3000]
결과: scans/<이름>/dense/ (images/, sparse/0/, splat/head.ply, profile.json, profile.png)

Colab(GPU)에서 학습하기 (Mac보다 빠름):
  .venv/bin/python dense.py pack scans/ref-D scans/ref-E ...   → colab/gwansang-dense.zip 을 Drive에 올리고 colab/dense_colab.ipynb 실행
  .venv/bin/python dense.py unpack ~/Downloads/gwansang-dense-results.zip   → 옆선 재기까지
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import geom

HERE = Path(__file__).resolve().parent
BRUSH = HERE / 'tools/brush/brush-app-aarch64-apple-darwin/brush_app'
UNIT = 100.0          # mm → 장면 단위 (10cm = 1). 스플래팅 학습률이 장면 크기에 맞춰져 있어서 너무 큰 숫자를 피해요.


def mesh_edges():
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
    return [(c.start, c.end) for c in C.FACE_LANDMARKS_TESSELATION]


def face_mask(pts, W, H, grow=1.18, up=0.18):
    """얼굴 점 전체의 볼록 껍질을 조금 키운 영역 (이마 위 머리카락 경계까지 들어가게 위로 더 키움)."""
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    c = pts.mean(0)
    h = pts[:, 1].max() - pts[:, 1].min()
    g = c + (hull - c) * grow
    g[:, 1] -= np.clip(c[1] - hull[:, 1], 0, None) / max(h, 1) * up * h   # 위쪽 점만 더 위로
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(g).astype(np.int32)], 255)
    return cv2.GaussianBlur(m, (0, 0), 2)


def build(scan, max_frames=80, crop_pad=0.25):
    scan = Path(scan)
    proc = json.loads((scan / 'process.json').read_text(encoding='utf-8'))
    X = np.array([p if p is not None else [np.nan] * 3 for p in json.loads((scan / 'landmarks_head.json').read_text(encoding='utf-8'))], float)
    W, H, fov = int(proc['W']), int(proc['H']), float(proc['fov'])
    f = (W / 2) / np.tan(np.radians(fov) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    ok = np.isfinite(X).all(1)
    out = scan / 'dense'
    if out.exists():
        shutil.rmtree(out)
    (out / 'images').mkdir(parents=True)
    (out / 'sparse' / '0').mkdir(parents=True)

    cams = []
    for fr in proc['frames']:
        if fr.get('status') != 'used' or not fr.get('pts'):
            continue
        uv = np.asarray(fr['pts'], float)
        good, rv, tv = cv2.solvePnP(X[ok], uv[ok], K, None, flags=cv2.SOLVEPNP_EPNP)
        if not good:
            continue
        good, rv, tv = cv2.solvePnP(X[ok], uv[ok], K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(X[ok], rv, tv, K, None)
        err = float(np.median(np.linalg.norm(proj.reshape(-1, 2) - uv[ok], axis=1)))
        R, _ = cv2.Rodrigues(rv)
        yaw = float(np.degrees(np.arctan2(R[0, 2], -R[2, 2])))   # 얼굴 앞(f축)이 카메라를 보면 0°
        cams.append(dict(name=fr['name'], uv=uv, R=R, t=tv.ravel(), err=err, yaw=yaw))
    cams = [c for c in cams if c['err'] < 3.0]
    if len(cams) > max_frames:          # 고개 각도가 고르게 퍼지게 골라요
        cams.sort(key=lambda c: c['yaw'])
        cams = [cams[int(i)] for i in np.linspace(0, len(cams) - 1, max_frames)]

    lines_c, lines_i = [], []
    for i, c in enumerate(cams, 1):
        img = cv2.imread(str(scan / 'images' / c['name']))
        m = face_mask(c['uv'], W, H)
        ys, xs = np.nonzero(m > 8)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        pw, ph = (x1 - x0) * crop_pad, (y1 - y0) * crop_pad
        x0, y0 = int(max(0, x0 - pw)), int(max(0, y0 - ph))
        x1, y1 = int(min(W, x1 + pw)), int(min(H, y1 + ph))
        rgba = np.dstack([img, m])[y0:y1, x0:x1]
        name = c['name'].replace('.jpg', '.png')
        cv2.imwrite(str(out / 'images' / name), rgba)
        lines_c.append(f'{i} PINHOLE {x1 - x0} {y1 - y0} {f:.4f} {f:.4f} {W / 2 - x0:.4f} {H / 2 - y0:.4f}')
        q = rot_to_quat(c['R'])
        t = c['t'] / UNIT
        lines_i.append(f'{i} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} {t[0]:.9f} {t[1]:.9f} {t[2]:.9f} {i} {name}\n')

    # 처음 점: 얼굴 점 478개 + 그물 변의 가운데 (약 1,300개 더)
    P = [X[k] for k in range(len(X)) if ok[k]]
    P += [(X[a] + X[b]) / 2 for a, b in mesh_edges() if ok[a] and ok[b]]
    img0 = cv2.imread(str(scan / 'images' / cams[len(cams) // 2]['name']))
    c0 = cams[len(cams) // 2]
    lines_p = []
    for j, p in enumerate(P, 1):
        uvp, _ = cv2.projectPoints(p[None], cv2.Rodrigues(c0['R'])[0], c0['t'], K, None)
        u, v = np.clip(np.round(uvp.ravel()).astype(int), 0, [W - 1, H - 1])
        b, g, r = img0[v, u]
        q = p / UNIT
        lines_p.append(f'{j} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {r} {g} {b} 0')
    sp = out / 'sparse' / '0'
    (sp / 'cameras.txt').write_text('\n'.join(lines_c) + '\n')
    (sp / 'images.txt').write_text('\n'.join(lines_i) + '\n')
    (sp / 'points3D.txt').write_text('\n'.join(lines_p) + '\n')
    info = dict(frames=len(cams), median_reproj_px=round(float(np.median([c['err'] for c in cams])), 2),
                yaw_range=round(float(np.ptp([c['yaw'] for c in cams])), 1), init_points=len(P), fov=fov)
    (out / 'build.json').write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print('준비:', info)
    return out


def rot_to_quat(R):
    """회전 행렬 → (w, x, y, z)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def train(out, steps=8000, res=512):
    out = Path(out).resolve()
    t0 = time.time()
    # 사진이 80장 안팎이라 100스텝마다 다듬고, 성장 문턱을 낮춰 얼굴 표면에 점이 충분히 생기게 해요
    cmd = [str(BRUSH), str(out), '--total-steps', str(steps), '--max-resolution', str(res), '--refine-every', '100',
           '--growth-grad-threshold', '0.00002', '--eval-split-every', '10', '--eval-every', str(steps),
           '--export-every', str(steps), '--export-path', str(out / 'splat'), '--export-name', 'head.ply']
    r = subprocess.run(cmd, capture_output=True, text=True)
    (out / 'brush.log').write_text(r.stdout[-20000:] + '\n---\n' + r.stderr[-20000:])
    print(f'Brush {steps}스텝, {(time.time() - t0) / 60:.1f}분, 종료 코드 {r.returncode}')
    if r.returncode != 0:
        sys.exit('Brush 학습이 실패했어요. dense/brush.log를 보세요.')
    return out / 'splat' / 'head.ply'


def load_splat(ply):
    """Brush가 내보낸 .ply → 점 위치(mm, 머리 기준), 불투명도, 크기(mm)."""
    from plyfile import PlyData
    v = PlyData.read(str(ply))['vertex'].data
    xyz = np.stack([v['x'], v['y'], v['z']], 1) * UNIT
    op = 1 / (1 + np.exp(-v['opacity']))
    sc = np.exp(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], 1)) * UNIT
    return xyz, op, sc


def profile(xyz, op, sc, step=1.5, reach=6.0, stop=0.5):
    """얼굴 가운데(x=0)에서 높이(u)마다 앞쪽에서 뒤로 빛을 쏘아, 스플랫에 가려 빛이 절반 남는 깊이(f)를 표면으로 봐요.
    스플랫 하나하나는 대부분 반투명이라(불투명도 중앙값 0.07) 겹쳐 쌓인 정도로 표면을 찾아야 해요.
    스플랫 모양은 세 크기의 평균을 반지름으로 둔 둥근 모양으로 어림해요 (회전은 무시)."""
    r = sc.mean(1)
    near = (np.abs(xyz[:, 0]) < reach) & (r < 15)
    P, O, Rr = xyz[near], op[near], r[near]
    out = []
    for u in np.arange(P[:, 1].min(), P[:, 1].max(), step):
        k = np.abs(P[:, 1] - u) < reach
        if k.sum() < 5:
            continue
        p, o, rr = P[k], O[k], Rr[k]
        a = o * np.exp(-0.5 * ((p[:, 0] / rr) ** 2 + ((p[:, 1] - u) / rr) ** 2))
        idx = np.argsort(-p[:, 2])
        T = np.cumprod(1 - a[idx])
        hit = np.nonzero(T < stop)[0]
        if len(hit):
            out.append((float(u), float(p[idx[hit[0]], 2])))
    return np.array(out)


def measure_profile(scan):
    """촘촘한 3D의 가운데 단면으로 이마 기울기와 턱이 앞으로 나온 정도를 재요 (얼굴 점 방식과 같은 정의)."""
    scan = Path(scan)
    X = np.array([p if p is not None else [np.nan] * 3 for p in json.loads((scan / 'landmarks_head.json').read_text(encoding='utf-8'))], float)
    L = geom.L
    xyz, op, sc = load_splat(scan / 'dense' / 'splat' / 'head.ply')
    pr = profile(xyz, op, sc)
    at = lambda u: float(np.interp(u, pr[:, 0], pr[:, 1]))
    fw = float(np.linalg.norm(X[L['side_r']] - X[L['side_l']]))
    # 이마: 원문은 눈썹 위에서 머리카락 난 곳까지를 이마로 봐요. 그 높이의 20%와 85% 지점 표면을 이은 선의 기울기예요.
    # (직선 맞춤은 이마 가운데가 둥글게 나온 정도에 크게 흔들려서, 두 지점을 이어요. +면 위쪽이 앞으로, −면 뒤로 누움)
    rep = json.loads((scan / 'report.json').read_text(encoding='utf-8'))
    brow = float(np.mean(X[list(L['brow_band'])][:, 1]))
    top = float(rep['measurements']['samjeong_mm'][0])
    near = lambda u, w=3.0: float(np.median(pr[np.abs(pr[:, 0] - u) <= w, 1])) if (np.abs(pr[:, 0] - u) <= w).any() else np.nan
    u0, u1 = brow + 0.2 * top, brow + 0.85 * top
    slope = float(np.degrees(np.arctan2(near(u1) - near(u0), u1 - u0)))
    seg = pr[(pr[:, 0] >= u0) & (pr[:, 0] <= u1)]
    bulge = float(seg[:, 1].max() - (near(u0) + near(u1)) / 2) if len(seg) else np.nan
    # 턱: 아랫입술(17)과 턱끝(152) 사이에서 가장 앞으로 나온 곳 − 아랫입술 높이의 표면
    # 턱: 아랫입술 앞(17번 높이 근처에서 가장 나온 곳)과, 그 아래 오목한 곳(承漿)을 지나 턱 앞에서 가장 나온 곳을 비교해요
    ul, uc = X[17, 1], X[152, 1]
    lipz = (pr[:, 0] >= ul - 3) & (pr[:, 0] <= ul + 6)
    lower = (pr[:, 0] >= uc) & (pr[:, 0] < ul - 3)
    lip_front = float(pr[lipz, 1].max()) if lipz.any() else np.nan
    if lower.sum() >= 3:
        lp = pr[lower][np.argsort(-pr[lower][:, 0])]          # 위에서 아래로
        fold = int(np.argmin(lp[:, 1]))                       # 承漿 (가장 오목)
        chin_front = float(lp[fold:, 1].max())
        fold_depth = float(lip_front - lp[fold, 1])
    else:
        chin_front, fold_depth = np.nan, np.nan
    res = {
        'forehead_slope_deg_dense': round(slope, 1),
        'forehead_bulge_mm_dense': round(bulge, 1),
        'forehead_span_u_mm': [round(u0, 1), round(u1, 1)],
        'hairline_hidden': bool(rep.get('hairline', {}).get('hidden')),
        'forehead_slope_deg_landmarks': round(float(np.degrees(np.arctan2(*(X[L['forehead']] - X[L['glabella']])[[2, 1]]))), 1),
        'chin_forward_ratio_dense': round((chin_front - lip_front) / fw, 3),
        'labiomental_depth_mm_dense': round(fold_depth, 1),
        'chin_forward_ratio_landmarks': round(float((X[152, 2] - X[17, 2]) / fw), 3),
        'splats': int(len(xyz)), 'splats_used': int(((np.abs(xyz[:, 0]) < 3) & (op > 0.5)).sum()),
        'profile_points': len(pr),
    }
    rep.setdefault('measurements', {}).update({
        'forehead_slope_dense_deg': res['forehead_slope_deg_dense'],
        'labiomental_depth_dense_mm': res['labiomental_depth_mm_dense'],
        'chin_forward_dense_ratio': res['chin_forward_ratio_dense']})
    rep['dense'] = {k: v for k, v in res.items()}
    rep['dense']['method'] = '가우시안 스플래팅(Brush)으로 만든 촘촘한 3D의 얼굴 가운데 단면 (dense.py)'
    (scan / 'report.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf-8')
    (scan / 'dense' / 'profile.json').write_text(json.dumps({**res, 'profile_u_f_mm': pr.round(2).tolist()}, ensure_ascii=False, indent=1))
    plot_profile(scan, pr, X, xyz, op, res)
    return res


def plot_profile(scan, pr, X, xyz, op, res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['AppleGothic']
    plt.rcParams['axes.unicode_minus'] = False
    k = (np.abs(xyz[:, 0]) < 3) & (op > 0.5)
    mid = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 2, 164, 0, 13, 14, 17, 18, 200, 199, 175, 152]
    fig, ax = plt.subplots(figsize=(4, 5.5), dpi=130)
    ax.scatter(xyz[k, 2], xyz[k, 1], s=1, c='0.75', label='스플랫 (가운데 단면)')
    ax.plot(pr[:, 1], pr[:, 0], c='k', lw=1.2, label='촘촘한 3D 옆선')
    ax.plot(X[mid, 2], X[mid, 1], 'o-', c='#c8322b', ms=3, lw=0.8, label='얼굴 점 478개 방식')
    ax.set_aspect('equal'); ax.set_xlabel('앞 (mm)'); ax.set_ylabel('위 (mm)')
    ax.set_title(f"{scan.name}: 이마 {res['forehead_slope_deg_dense']}° / 턱 {res['chin_forward_ratio_dense']}", fontsize=9)
    ax.legend(fontsize=6, loc='lower left')
    fig.tight_layout(); fig.savefig(scan / 'dense' / 'profile.png'); plt.close(fig)


def pack(scans, out=HERE / 'colab' / 'gwansang-dense.zip'):
    """Colab에서 학습할 준비물을 묶어요: 장면마다 배경을 지운 사진 + 카메라 글 파일, 그리고 dense_train.py."""
    import zipfile
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
        z.write(HERE / 'colab' / 'dense_train.py', 'dense_train.py')
        for s in scans:
            d = Path(s) / 'dense'
            if not (d / 'sparse' / '0' / 'images.txt').exists():
                build(s)
            for f in sorted((d / 'images').glob('*.png')) + sorted((d / 'sparse' / '0').glob('*.txt')):
                z.write(f, f'scenes/{Path(s).name}/{f.relative_to(d)}')
    print('묶음:', out, f'{out.stat().st_size / 1e6:.0f}MB', len(scans), '장면')
    return out


def unpack(results_zip):
    """Colab 결과(장면마다 splat/head.ply)를 scans/<이름>/dense/splat/ 에 넣고 옆선을 재요."""
    import zipfile
    got = []
    with zipfile.ZipFile(results_zip) as z:
        for n in z.namelist():
            parts = Path(n).parts
            if len(parts) >= 4 and parts[0] == 'scenes' and n.endswith('splat/head.ply'):
                dst = HERE / 'scans' / parts[1] / 'dense' / 'splat' / 'head.ply'
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(n))
                got.append(parts[1])
    for s in got:
        r = measure_profile(HERE / 'scans' / s)
        print(s, {k: r[k] for k in ('forehead_slope_deg_dense', 'labiomental_depth_mm_dense', 'chin_forward_ratio_dense')})
    return got


def main(argv):
    if argv[0] == 'pack':          # dense.py pack scans/a scans/b ...  → colab/gwansang-dense.zip
        return pack([Path(x) for x in argv[1:]])
    if argv[0] == 'unpack':        # dense.py unpack ~/Downloads/gwansang-dense-results.zip
        return unpack(Path(argv[1]))
    scan = Path(argv[0])
    steps = int(argv[argv.index('--steps') + 1]) if '--steps' in argv else 8000
    out = build(scan)
    if '--no-train' not in argv:
        train(out, steps)
        print(measure_profile(scan))


if __name__ == '__main__':
    main(sys.argv[1:])
