"""머리 영상 → 3D(스플래팅) → 머리를 바로 세워 측정.

사용법 (gwansang-3d 폴더에서):
  .venv/bin/python headscan.py all  내영상.mov  scans/me
  .venv/bin/python headscan.py frames 내영상.mov scans/me   # 단계별로도 가능
  .venv/bin/python headscan.py sfm     scans/me
  .venv/bin/python headscan.py splat   scans/me
  .venv/bin/python headscan.py measure scans/me
  .venv/bin/python headscan.py moving 포토월영상.mp4 scans/star   # 카메라 고정, 머리가 움직이는 영상

촬영: 머리는 가만히, 휴대폰을 한쪽 귀 → 얼굴 앞 → 다른 쪽 귀로 천천히 반원(20~40초).
밝은 곳에서, 머리카락이 귀를 덮지 않게.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import geom
import fit

HERE = Path(__file__).resolve().parent
BRUSH = HERE / 'tools/brush/brush-app-aarch64-apple-darwin/brush_app'
MODEL = HERE / 'models/face_landmarker.task'
HAIR_MODEL = HERE / 'models/hair_segmenter.tflite'   # MediaPipe Hair Segmenter (Apache 2.0)


def model_options():
    """MediaPipe 모델 설정. Windows에서 폴더 이름에 한글이 있으면 모델 파일을 못 여는 일이 있어서,
    파일 내용을 직접 읽어서 넘긴다 (결과는 파일 경로로 여는 것과 같다)."""
    from mediapipe.tasks.python import BaseOptions
    return BaseOptions(model_asset_buffer=MODEL.read_bytes())


def load_image(path):
    """사진을 MediaPipe 이미지로 읽기. 경로에 한글 등이 있으면(Windows 대비) OpenCV로 읽는다."""
    import mediapipe as mp
    p = str(path)
    if p.isascii():
        return mp.Image.create_from_file(p)
    import cv2
    bgr = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(bgr[:, :, ::-1]))


def step(msg):
    print(f'\n== {msg}', flush=True)


def frames(video, out, target=120, max_side=1280):
    step('영상에서 사진 뽑기')
    img = Path(out) / 'images'
    if img.exists():
        shutil.rmtree(img)
    img.mkdir(parents=True)
    dur = float(subprocess.check_output(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(video)]).strip())
    fps = max(0.5, min(10.0, target / max(dur, 1)))
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-vf',
                    f"fps={fps:.3f},scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'",
                    '-q:v', '2', str(img / '%04d.jpg')], check=True)
    n = len(list(img.glob('*.jpg')))
    print(f'사진 {n}장 ({dur:.1f}초 영상, 초당 {fps:.2f}장)')


def sfm(out):
    import pycolmap
    step('사진마다 카메라 위치 계산 (COLMAP)')
    out = Path(out)
    db, sparse = out / 'database.db', out / 'sparse'
    db.unlink(missing_ok=True)
    if sparse.exists():
        shutil.rmtree(sparse)
    sparse.mkdir()
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = 'SIMPLE_RADIAL'
    pycolmap.extract_features(db, out / 'images', camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader)
    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = 15
    pycolmap.match_sequential(db, pairing_options=pairing)
    recs = pycolmap.incremental_mapping(db, out / 'images', sparse)
    if not recs:
        sys.exit('카메라 위치를 못 찾았어요. 더 천천히, 배경이 보이게 다시 찍어 주세요.')
    best = max(recs.values(), key=lambda r: r.num_reg_images())
    n_img = len(list((out / 'images').glob('*.jpg')))
    for p in sparse.iterdir():
        if p.is_dir():
            shutil.rmtree(p)
    (sparse / '0').mkdir()
    best.write(sparse / '0')
    print(f'사진 {n_img}장 중 {best.num_reg_images()}장 위치 찾음, 3D 점 {best.num_points3D()}개')


def splat(out, steps=7000):
    step('3D 머리 만들기 (Brush 스플래팅)')
    out = Path(out).resolve()
    subprocess.run([str(BRUSH), str(out), '--total-steps', str(steps), '--max-resolution', '1024',
                    '--export-every', str(steps), '--export-path', str(out / 'splat'),
                    '--export-name', 'head.ply'], check=True)
    print('결과:', out / 'splat')


UPPER_BROW = (70, 63, 105, 66, 107, 300, 293, 334, 296, 336)


def find_hairlines(paths, uvs):
    """정면 사진마다 이마 가운데의 머리카락 경계(髮際) 높이를 찾는다 (MediaPipe Hair Segmenter).
    방법: 두 눈썹 안쪽 끝 사이의 세로 줄마다, 눈썹 바로 위에서 위로 '머리카락이 아닌 곳(이마 살)'을 따라 올라간다.
    가는 머리카락 몇 가닥(얼굴 높이의 2% 이하)은 건너뛴다. 앞머리 틈이 있으면 그 틈으로 진짜 이마 끝까지 올라가므로,
    가장 높이 올라간 줄들(위 20%)의 높이를 경계로 본다.
    돌려주는 것: 사진마다 (경계 y 픽셀 또는 None, 앞머리가 이마를 일부 덮었는지, 덮은 줄의 비율)"""
    if not HAIR_MODEL.exists():
        return [(None, False, 0.0)] * len(paths)
    from mediapipe.tasks.python import vision, BaseOptions
    opts = vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_buffer=HAIR_MODEL.read_bytes()),
                                        output_confidence_masks=True, output_category_mask=False)
    out = []
    with vision.ImageSegmenter.create_from_options(opts) as seg:
        for path, uv in zip(paths, uvs):
            hair = seg.segment(load_image(path)).confidence_masks[1].numpy_view()[:, :, 0] > 0.5
            Hh, Ww = hair.shape
            face_h = float(uv[152][1] - uv[10][1])
            gap = max(2, int(0.02 * face_h))                       # 건너뛸 수 있는 머리카락 두께
            start = int(np.min(uv[list(UPPER_BROW), 1])) - 2        # 눈썹 위 끝 바로 위
            xa, xb = sorted((int(uv[107][0]), int(uv[336][0])))     # 두 눈썹 안쪽 끝 사이
            tops = []
            for c in range(max(0, xa), min(Ww, xb + 1)):
                y, run, top = start, 0, start
                while y > 0:
                    y -= 1
                    if hair[y, c]:
                        run += 1
                        if run > gap:
                            break
                    else:
                        run, top = 0, y
                tops.append(top)
            if not tops:
                out.append((None, False, 0.0)); continue
            tops = np.array(tops, float)
            hair_y = float(np.percentile(tops, 20))                 # 가장 높이 올라간 줄들
            # 앞머리 판정: 이마 끝보다 한참 아래에서 멈춘 줄(머리카락에 막힌 줄)의 비율
            blocked = float(np.mean(tops > hair_y + 0.08 * face_h))
            ok = hair_y < uv[10][1] + 0.05 * face_h                 # 10번 점보다 아래면 못 찾은 것으로 봄
            out.append((hair_y if ok else None, bool(blocked > 0.3), blocked))
    return out


def landmarks(out, rec):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    step('사진마다 얼굴 점 478개 찾기 (MediaPipe)')
    if not MODEL.exists():
        sys.exit(f'얼굴 점 모델이 없어요: {MODEL}')
    opts = vision.FaceLandmarkerOptions(base_options=model_options(), num_faces=1)
    found = {}
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        for im in rec.images.values():
            if not im.has_pose:
                continue
            path = Path(out) / 'images' / im.name
            res = lm.detect(load_image(path))
            if res.face_landmarks:
                cam = rec.cameras[im.camera_id]
                found[im.image_id] = np.array([[p.x * cam.width, p.y * cam.height] for p in res.face_landmarks[0]])
    print(f'위치를 아는 사진 {len(rec.images)}장 중 {len(found)}장에서 얼굴을 찾음')
    return found


def measure(out):
    import pycolmap
    out = Path(out)
    rec = pycolmap.Reconstruction(out / 'sparse' / '0')
    found = landmarks(out, rec)
    if len(found) < 5:
        sys.exit('얼굴이 보이는 사진이 너무 적어요.')
    step('여러 각도의 얼굴 점을 3D로 합치기')
    ids = sorted(found)
    Ps, centers, obs = [], [], []
    for i in ids:
        im = rec.images[i]
        cam = rec.cameras[im.camera_id]
        Ps.append(im.cam_from_world().matrix())
        centers.append(im.projection_center())
        obs.append(np.asarray(cam.cam_from_img(found[i]))[:, :2])
    focal = rec.cameras[rec.images[ids[0]].camera_id].mean_focal_length()
    X, used = geom.triangulate_all(np.array(Ps), np.array(centers), np.array(obs), focal)
    s = geom.iris_scale(X)
    O, R = geom.head_frame(X)
    H = geom.to_head(X, O, R, s)
    m = geom.measure(H)
    step('측정 결과 (머리를 바로 세운 기준)')
    for k, v in m.items():
        val = ', '.join(f'{x:.1f}' for x in v) if isinstance(v, list) else f'{v:.2f}'
        print(f'{geom.LABELS[k]:<32} {val}')
    print(f'\n점마다 쓴 사진 수: 중간값 {int(np.median(used))}장, 3장 미만인 점 {(used < 3).sum()}개')
    report = {'measurements': m, 'mm_per_unit': s, 'views_used_median': int(np.median(used)),
              'images_with_face': len(found), 'images_registered': len(rec.images)}
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    save_ply(out / 'landmarks_head.ply', H)
    save_json_points(out / 'landmarks_head.json', H)
    print('저장:', out / 'report.json', ',', out / 'landmarks_head.ply')


EXPRESSION = ('mouthSmileLeft', 'mouthSmileRight', 'jawOpen', 'eyeBlinkLeft', 'eyeBlinkRight',
              'mouthPucker', 'browInnerUp')
# 표정마다 빼는 기준. 눈 깜빡임은 플래시에 찡그린 것도 높게 나와서 0.7,
# 눈썹 올림(browInnerUp)은 앞머리가 눈썹을 가리면 무표정에도 0.5~0.9가 나와서 0.8.
EXPR_LIMIT = {'eyeBlinkLeft': 0.7, 'eyeBlinkRight': 0.7, 'browInnerUp': 0.8}


def moving_measure(out, fov=None, max_expr=0.35, pick='largest', person=None, max_yaw=55):
    """카메라 고정·머리가 움직이는 영상: 얼굴 점으로 머리 자세를 계산해 측정."""
    import cv2, mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    import moving
    out = Path(out)
    step('사진마다 얼굴 점과 표정 찾기 (MediaPipe)')
    opts = vision.FaceLandmarkerOptions(base_options=model_options(),
                                        num_faces=3, output_face_blendshapes=True,
                                        output_facial_transformation_matrixes=True)
    obs, raw3d, frontal, names, dropped = [], [], [], [], 0
    multi, rots, brow_all = 0, [], []
    log, obs_log = [], []      # 과정 보기용 기록: 사진마다 무엇을 했고 왜 뺐는지
    W = H = None
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        for path in sorted((out / 'images').glob('*.jpg')):
            img = load_image(path)
            W, H = img.width, img.height
            r = lm.detect(img)
            if not r.face_landmarks:
                log.append({'name': path.name, 'status': 'noface'})
                continue
            # 얼굴이 여럿이면 한 사람을 고름: 'largest' = 가장 큰 얼굴, 'rightmost' = 가장 오른쪽 얼굴
            if len(r.face_landmarks) > 1:
                multi += 1
            key = (lambda f: max(p.x for p in f) - min(p.x for p in f)) if pick == 'largest' else (lambda f: sum(p.x for p in f))
            fi = max(range(len(r.face_landmarks)), key=lambda i: key(r.face_landmarks[i]))
            expr = {b.category_name: b.score for b in r.face_blendshapes[fi]}
            brow_all.append(expr.get('browInnerUp', 0))
            pts = r.face_landmarks[fi]
            entry = {'name': path.name, 'faces': len(r.face_landmarks),
                     'pts': [[round(p.x * W), round(p.y * H)] for p in pts],
                     'expr': {k: round(expr.get(k, 0), 2) for k in EXPRESSION}}
            log.append(entry)
            over = [k for k in EXPRESSION if expr.get(k, 0) > EXPR_LIMIT.get(k, max_expr)]
            if over:
                dropped += 1          # 웃거나 입 벌리거나 눈 감은 사진은 뺌
                entry.update(status='expr', why=over)
                continue
            entry['status'] = 'ok'
            obs_log.append(entry)
            C = np.diag([1.0, -1.0, -1.0])                        # MediaPipe(OpenGL) → OpenCV 좌표
            rots.append(C @ np.array(r.facial_transformation_matrixes[fi])[:3, :3])
            obs.append([[p.x * W, p.y * H] for p in pts])
            raw3d.append([[p.x * W, p.y * H, p.z * W] for p in pts])
            P = np.array(raw3d[-1])
            frontal.append(abs(np.linalg.norm(P[1, :2] - P[234, :2]) / np.linalg.norm(P[1, :2] - P[454, :2]) - 1))
            names.append(path.name)
    print(f'얼굴을 쓴 사진 {len(obs)}장, 표정 때문에 뺀 사진 {dropped}장, 얼굴이 여럿인 사진 {multi}장 (고른 기준: {pick})')
    if len(obs) < 10:
        sys.exit('쓸 수 있는 사진이 너무 적어요. 무표정으로 고개를 천천히 좌우로 돌리는 구간이 필요해요.')
    obs = np.array(obs)
    ref = int(np.argmin(frontal))
    init = np.array(raw3d[ref])
    rot_rel = np.array([Ri @ rots[ref].T for Ri in rots])   # 기준 사진 대비 머리 방향
    # 옆얼굴에 가까우면(정면에서 max_yaw도 넘게 돌아가면) MediaPipe 점이 틀어지므로 뺌
    yaw = np.degrees(np.arctan2(rot_rel[:, 0, 2], rot_rel[:, 2, 2]))
    ok = np.abs(yaw) <= max_yaw
    print(f'옆얼굴이라 뺀 사진 {int((~ok).sum())}장 (정면에서 {max_yaw}도 넘게 돌아감), '
          f'남은 사진의 고개 돌림 {yaw[ok].min():.0f}도 ~ {yaw[ok].max():.0f}도')
    for e, y, k in zip(obs_log, yaw, ok):
        e['yaw'] = round(float(y), 1)
        if not k:
            e['status'] = 'side'
    obs_log = [e for e, k in zip(obs_log, ok) if k]
    obs, rot_rel = obs[ok], rot_rel[ok]
    raw3d = [r for r, k in zip(raw3d, ok) if k]
    frontal = [f for f, k in zip(frontal, ok) if k]
    ref = int(np.argmin(frontal))
    init = np.array(raw3d[ref])
    side_dropped = int((~ok).sum())
    step('얼굴 점으로 머리 자세 계산 + 3D로 합치기')
    # 정면에 가까운 사진들의 '얼굴 폭 ÷ 홍채' 비율. 정면 폭은 깊이의 영향을 거의 안 받아서 화각 고르기의 기준이 된다.
    fr = np.array(frontal)
    near = obs[fr < 0.15] if (fr < 0.15).sum() >= 3 else obs[[int(np.argmin(fr))]]
    iris2d = np.mean([np.linalg.norm(near[:, a] - near[:, b], axis=1) for a, b in (geom.L['iris_l'], geom.L['iris_r'])], axis=0)
    ratio2d = float(np.median(np.linalg.norm(near[:, 454] - near[:, 234], axis=1) / iris2d))

    use_fit = os.environ.get('NOFIT') != '1'

    def run(fv):
        info = {}
        X, Ps, err, yr = moving.reconstruct(obs, init, W, H, fv, rot_rel=rot_rel, info=info)
        if not np.isfinite(err):
            return None
        if use_fit:
            # 점마다 따로 푼 결과를 출발점으로, 얼굴 모양 제약을 넣어 3D 점과 자세를 한꺼번에 다시 맞춤 (fit.py)
            keep = info['keep']
            X, Ps, errs, _ = fit.fit(obs[keep], info['K'], X, Ps, init, rot_rel[keep], iters=12)
            info['Ps'] = Ps
            err = float(np.nanmedian(errs))
            fwd = geom.unit(X[1] - (X[234] + X[454]) / 2)
            yws = [np.degrees(np.arctan2(*(P[:, :3] @ fwd)[[0, 2]] * np.array([1, -1]))) for P in Ps]
            yr = float(np.ptp(yws))
        s = geom.iris_scale(X)
        O, R = geom.head_frame(X)
        Hd = geom.to_head(X, O, R, s)
        r3 = float(np.linalg.norm(X[454] - X[234]) * s / geom.IRIS_MM)
        return dict(fov=fv, Hd=Hd, m=geom.measure(Hd), err=err, yr=yr, r3=r3, n=len(Ps), X=X, info=info)

    cands = [run(fov)] if fov else [run(fv) for fv in (10, 15, 20, 30, 40, 55)]
    cands = [c for c in cands if c]
    if not cands:
        sys.exit('머리 자세를 계산하지 못했어요. 얼굴이 크게, 무표정으로 고개를 돌리는 구간이 필요해요.')
    best = min(cands, key=lambda c: abs(c['r3'] - ratio2d))
    fov, Hd, m, err, yaw_range = best['fov'], best['Hd'], best['m'], best['err'], best['yr']
    print(f"머리 자세를 제대로 푼 사진 {best['n']}장 (얼굴을 쓴 사진 {len(obs)}장 중)")
    print(f'화각 {fov}도 (정면 사진의 폭÷홍채 {ratio2d:.1f}에 가장 가까움), 재투영 오차 {err:.2f}px, 머리 회전 범위 {yaw_range:.0f}도')
    # 화각을 바꿔도 값이 안 변하면 '믿을 수 있는 값', 많이 변하면 '참고 값'
    spread, stable = {}, {}
    for k, v in m.items():
        vals = np.array([np.atleast_1d(c['m'][k]) for c in cands])
        sp = float((vals.max(0) - vals.min(0)).max())
        lim = 0.02 if k.endswith('ratio') else 3.0 if k.endswith('deg') else 3.0
        spread[k], stable[k] = sp, (sp < lim) if len(cands) > 1 else None
    if yaw_range < 50:
        print('주의: 머리 회전이 50도보다 작아서 깊이 값(코·광대·눈썹뼈·이마)은 믿기 어려워요. '
              '폭·길이·비율 위주로 보세요.')
    step('측정 결과 (머리를 바로 세운 기준)')
    for k, v in m.items():
        val = ', '.join(f'{x:.1f}' for x in v) if isinstance(v, list) else f'{v:.2f}'
        tag = '' if stable[k] is None else ('  믿을 수 있음' if stable[k] else f'  참고 (화각에 따라 ±{spread[k] / 2:.1f})')
        print(f'{geom.LABELS[k]:<32} {val}{tag}')
    photo = geom.measure_2d(obs[int(np.argmin(frontal))])
    # 평면 값은 정면 사진 여러 장의 중앙값으로 (3D로 합친 값보다 화각에 덜 흔들림)
    fr = np.array(frontal)
    front_obs = obs[fr < 0.15] if (fr < 0.15).sum() >= 3 else obs[[int(np.argmin(fr))]]
    front_idx = np.nonzero(fr < 0.15)[0] if (fr < 0.15).sum() >= 3 else np.array([int(np.argmin(fr))])
    hair = find_hairlines([out / 'images' / obs_log[i]['name'] for i in front_idx], front_obs)
    for i, (hy, hid, frac) in zip(front_idx, hair):
        obs_log[i]['hair_y'] = None if hy is None else round(hy, 1)
        obs_log[i]['hair_hidden'] = hid
    per = [geom.measure_2d(u, hair_y=hy) for u, (hy, _, _) in zip(front_obs, hair)]
    found = [h for h in hair if h[0] is not None]
    hairline = {'found': len(found), 'photos': len(hair),
                'hidden': bool(found) and float(np.mean([h[1] for h in found])) > 0.5,
                'forehead_hair_frac': round(float(np.median([h[2] for h in hair])), 3) if hair else None}
    print(f"머리카락 경계: 정면 사진 {len(hair)}장 중 {len(found)}장에서 찾음"
          + (' (앞머리로 가려진 것 같아요: 찾은 건 앞머리 끝이에요)' if hairline['hidden'] else ''))
    m3d, source = dict(m), {k: '3d' for k in m}
    for k in geom.FRONT_KEYS:
        vals = np.array([np.atleast_1d(q[k]) for q in per])
        med = np.median(vals, 0)
        m[k] = [float(v) for v in med] if isinstance(m[k], list) else float(med[0])
        iqr = float((np.percentile(vals, 75, 0) - np.percentile(vals, 25, 0)).max())
        lim = 0.02 if k.endswith('ratio') else 3.0
        spread[k], stable[k], source[k] = iqr, iqr < lim, f'front{len(per)}'
    print(f'평면 값(폭·삼정·입꼬리·눈 사이)은 정면 사진 {len(per)}장의 중앙값으로 바꿈:')
    for k in geom.FRONT_KEYS:
        v = m[k]
        print(f"  {geom.LABELS[k]:<30} {', '.join(f'{x:.2f}' for x in np.atleast_1d(v))}  (3D 값 {', '.join(f'{x:.2f}' for x in np.atleast_1d(m3d[k]))})")
    report = {'mode': 'moving_head', 'method': 'shape_fit' if use_fit else 'per_point', 'person': person or out.name, 'measurements': m, 'photo_2d': photo, 'fov_deg': fov, 'reproj_px': err,
              'head_turn_deg': yaw_range, 'frames_used': best['n'], 'frames_dropped_expression': dropped, 'frames_dropped_side': side_dropped,
              'depth_reliable': yaw_range >= 50, 'stable': stable, 'spread_over_fov': spread,
              'width_iris_ratio_2d': ratio2d, 'source': source, 'measurements_3d': m3d,
              # 무표정 사진에서도 '눈썹 올림'이 계속 높으면 앞머리가 눈썹을 가린 경우가 많음 (어림 판정)
              'brow_hidden': bool(np.median(brow_all) > 0.5),
              # 상정 위 끝: 머리카락 경계(髮際)를 찾은 사진 수, 앞머리로 가려졌는지
              'hairline': hairline}
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    save_process(out, log, obs_log, best, front_mask=(fr < 0.15) if (fr < 0.15).sum() >= 3 else (fr == fr.min()),
                 W=W, H=H, ratio2d=ratio2d, cands=cands)
    save_ply(out / 'landmarks_head.ply', Hd)
    save_json_points(out / 'landmarks_head.json', Hd)
    print('저장:', out / 'report.json', ',', out / 'landmarks_head.ply')


def save_process(out, log, obs_log, best, front_mask, W, H, ratio2d, cands):
    """과정 보기(process.html)용 기록. 사진마다 MediaPipe 점, 뺀 이유, 고개 각도,
    3D 머리를 그 사진의 자세로 다시 찍었을 때의 점(맞춤 확인)을 저장한다."""
    import moving
    info, X = best['info'], best['X']
    K = info['K']
    for e in obs_log:
        e['status'] = 'pose'           # 자세를 못 풀었거나 오차가 커서 뺌 (아래에서 'used'로 바뀜)
    for i, P in zip(info['keep'], info['Ps']):
        e = obs_log[i]
        x = (K @ (P[:, :3] @ X.T + P[:, 3:])).T
        uv = x[:, :2] / x[:, 2:]
        good = np.isfinite(uv).all(1)
        e['status'] = 'used'
        e['reproj'] = [[round(float(a)), round(float(b))] if g else None for (a, b), g in zip(uv, good)]
        d = np.linalg.norm(uv[moving.RIGID] - np.array(e['pts'])[moving.RIGID], axis=1)
        e['err'] = round(float(np.nanmedian(d)), 2)
    for e, f in zip(obs_log, front_mask):
        e['front'] = bool(f)
    counts = {}
    for e in log:
        counts[e['status']] = counts.get(e['status'], 0) + 1
    data = {'W': W, 'H': H, 'fov': best['fov'], 'rigid': moving.RIGID, 'counts': counts,
            'expr_limit': {k: EXPR_LIMIT.get(k, 0.35) for k in EXPRESSION},
            'fov_tries': [{'fov': c['fov'], 'ratio3d': round(c['r3'], 2), 'err': round(c['err'], 2), 'n': c['n']} for c in cands],
            'ratio2d': round(ratio2d, 2), 'frames': log}
    (Path(out) / 'process.json').write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    import mouth_guide                     # 원문 입 모양 가이드 점수 (mouth_guide.json)
    mouth_guide.write(out)


def save_json_points(path, P):
    """결과 화면용: 점 478개를 번호 그대로 저장 (못 만든 점은 null)."""
    pts = [None if not np.isfinite(p).all() else [round(float(v), 2) for v in p] for p in P]
    Path(path).write_text(json.dumps(pts), encoding='utf-8')


def save_ply(path, P):
    P = P[np.isfinite(P).all(1)]
    with open(path, 'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
        for p in P:
            f.write(f'{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}\n')


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    cmd = a[0]
    if cmd == 'all':
        frames(a[1], a[2]); sfm(a[2]); measure(a[2]); splat(a[2])
    elif cmd == 'frames':
        frames(a[1], a[2])
    elif cmd == 'moving':   # 카메라 고정, 머리가 움직이는 영상 (포토월·공항·인터뷰)
        frames(a[1], a[2], target=int(os.environ.get('FRAMES', 120)))
        moving_measure(a[2], float(a[3]) if len(a) > 3 and a[3] != '-' else None, pick=a[4] if len(a) > 4 and a[4] != '-' else 'largest',
                       person=a[5] if len(a) > 5 else None)
    elif cmd in ('sfm', 'splat', 'measure'):
        globals()[cmd](a[1])
    else:
        sys.exit(__doc__)
