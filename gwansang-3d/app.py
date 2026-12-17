"""3D 관상 프로그램 (로컬 서버). 카메라 화면에서 영상을 찍으면 이 컴퓨터에서 분석해 결과 화면으로 보내요.

실행:  .venv/bin/python app.py        → 브라우저에서 http://localhost:8792 를 열어요
- 영상과 얼굴 사진은 이 컴퓨터(scans/live-*, uploads/)에만 저장돼요. 바깥 서버로 보내지 않아요.
- 분석 순서: 영상 → 사진 → 얼굴 점 → 3D 측정 (약 1~2분). 촘촘한 3D는 '자세히'를 고르면 이어서 해요 (약 7분).
"""
import json
import os
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
PY = sys.executable
JOBS = {}


def run_job(job, src, dense):
    out = HERE / 'scans' / job
    log = HERE / 'uploads' / f'{job}.log'
    st = JOBS[job]
    try:
        st.update(step='영상 바꾸기', pct=5)
        mp4 = HERE / 'uploads' / f'{job}.mp4'
        # 브라우저가 녹화한 webm은 길이 정보가 없을 때가 있어서, 화질을 유지한 mp4로 바꿔요
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-nostdin', '-i', str(src), '-c:v', 'libx264', '-preset', 'veryfast',
                        '-crf', '16', '-pix_fmt', 'yuv420p', '-an', str(mp4)], check=True)
        st.update(step='사진 뽑기 · 얼굴 점 · 3D 측정 (1~2분)', pct=20)
        env = dict(os.environ, FRAMES='600')
        with open(log, 'w') as f:
            r = subprocess.run([PY, 'headscan.py', 'moving', str(mp4), str(out), '-', '-', '나'], cwd=HERE, env=env,
                               stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        if r.returncode != 0 or not (out / 'report.json').exists():
            tail = log.read_text(errors='ignore').strip().splitlines()[-3:]
            st.update(step='실패', error=' / '.join(tail), done=True); return
        st.update(step='측정 끝', pct=70, viewer=f'viewer.html?a={job}')
        if dense:
            st.update(step='촘촘한 3D (약 7분)', pct=75)
            with open(log, 'a') as f:
                subprocess.run([PY, 'dense.py', str(out)], cwd=HERE, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        st.update(step='끝', pct=100, done=True)
    except Exception as e:
        st.update(step='실패', error=str(e), done=True)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(HERE), **k)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ('/', ''):
            self.path = '/capture.html'
        if u.path == '/status':
            job = parse_qs(u.query).get('id', [''])[0]
            return self.json(JOBS.get(job, {'step': '없음', 'done': True, 'error': '모르는 작업'}))
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != '/upload':
            return self.send_error(404)
        q = parse_qs(u.query)
        n = int(self.headers.get('Content-Length', 0))
        ext = 'mp4' if 'mp4' in (self.headers.get('Content-Type') or '') else 'webm'
        job = time.strftime('live-%m%d-%H%M%S')
        (HERE / 'uploads').mkdir(exist_ok=True)
        src = HERE / 'uploads' / f'{job}.{ext}'
        with open(src, 'wb') as f:
            left = n
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                f.write(chunk); left -= len(chunk)
        JOBS[job] = {'id': job, 'step': '받음', 'pct': 2, 'done': False, 'bytes': n,
                     'camera': q.get('cam', [''])[0], 'res': q.get('res', [''])[0]}
        threading.Thread(target=run_job, args=(job, src, q.get('dense', ['0'])[0] == '1'), daemon=True).start()
        self.json(JOBS[job])

    def json(self, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8792))
    print(f'3D 관상 프로그램: http://localhost:{port}')
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()
