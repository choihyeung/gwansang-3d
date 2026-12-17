"""원문 서재 페이지(classics.html)용 데이터 만들기.

- classics/step3-*.md 의 구절 표(#, 원문, 출처, 직역, 쉬운 풀이, 확신도 …)를 모아 passages.json으로
- classics/shenxiang-quanbian/vol631~644.txt 를 편(목차 제목)별로 나눠 volumes.json으로

사용: python3 classics/build_classics.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = [('samjeong', '삼정'), ('forehead', '이마'), ('brow', '눈썹'), ('eye', '눈'),
         ('nose', '코'), ('cheek', '광대'), ('mouth', '입'), ('chin', '턱'), ('mole', '점'), ('wrinkle', '주름')]


def cells(line):
    return [c.strip() for c in line.strip().strip('|').split('|')]


def passages():
    out = []
    for key, name in PARTS:
        lines = (HERE / f'step3-{key}.md').read_text(encoding='utf-8').splitlines()
        head, group = None, ''
        for line in lines:
            if line.startswith('#'):
                group = line.lstrip('#').strip()
                head = None
                continue
            if not line.startswith('|'):
                head = None
                continue
            c = cells(line)
            if c and c[0] == '#':
                head = c
                continue
            if head is None or set(line) <= set('|-: '):
                continue
            if not re.match(r'^[A-Z]?#?\d+$', c[0]):
                continue
            row = dict(zip(head, c))
            row['id'] = c[0]
            row['group'] = group
            out.append(dict(part=name, **row))
    return out


def toc_titles(raw):
    """목차(目錄)에서 (책 이름, 편 제목) 목록을 순서대로. 줄바꿈으로 끊긴 제목은 이어 붙여요."""
    a = raw.find('目錄')
    b = raw.find('\n藝術典第', a)
    seg = re.sub(r'\n[\u3000 ]+', '', raw[a + 2:b])
    out = []
    for m in re.finditer(r'([^〈〉\u3000\n]+)〈([^〉]*)〉', seg):
        book = re.sub(r'^.*彙考[一二三四五六七八九十]+', '', m.group(1)).strip()
        for t in m.group(2).split('\u3000'):
            if t.strip():
                out.append((book, t.strip()))
    return out


def volumes():
    out = []
    for n in range(631, 645):
        raw = (HERE / 'shenxiang-quanbian' / f'vol{n}.txt').read_text(encoding='utf-8')
        flat = re.sub(r'[\s​]+', '', raw).replace('[编辑]', '')
        titles = toc_titles(raw)
        start = flat.find('相術部彙考', flat.find('目錄') + 2)
        start = flat.find('相術部彙考', start + 5) if flat.find('相術部彙考', start + 5) > 0 else start
        cuts, pos = [], start
        for book, t in titles:
            i = flat.find(t, pos)
            if i < 0:
                continue
            cuts.append((i, book, t))
            pos = i + len(t)
        secs = []
        for k, (i, book, t) in enumerate(cuts):
            j = cuts[k + 1][0] if k + 1 < len(cuts) else len(flat)
            body = flat[i + len(t):j]
            body = re.sub(r'(←博物彙編|姊妹计划|本作品在全世界都属于公有领域).*$', '', body)
            secs.append(dict(title=t, book=book, shenxiang='神相全編' in book, text=body))
        if not secs:
            secs = [dict(title=f'{n}권', book='', shenxiang=True, text=flat[start:])]
        out.append(dict(vol=n, sections=secs))
    return out


if __name__ == '__main__':
    ps = passages()
    vs = volumes()
    (HERE / 'passages.json').write_text(json.dumps(ps, ensure_ascii=False), encoding='utf-8')
    (HERE / 'volumes.json').write_text(json.dumps(vs, ensure_ascii=False), encoding='utf-8')
    print('구절', len(ps), '개 /', ', '.join(f"{n} {sum(p['part'] == n for p in ps)}" for _, n in PARTS))
    print('권', len(vs), '개 / 편', sum(len(v['sections']) for v in vs), '개 / 글자', sum(len(s['text']) for v in vs for s in v['sections']))
