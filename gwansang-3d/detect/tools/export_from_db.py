"""Label Studio가 저장한 표시 기록(sqlite)을 읽어, 화면의 Export → JSON과 같은 모양의 파일로 만들어요.

화면에서 내보내기를 해도 되지만, 이 스크립트를 쓰면 손으로 할 일이 없어요.
데이터베이스는 읽기만 해요(고치지 않아요). Label Studio가 켜져 있어도 괜찮아요.

    .venv/bin/python tools/export_from_db.py            # → label/export.json
    .venv/bin/python tools/labels_to_masks.py label/export.json
"""
import json
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
DB = HERE / "label" / "ls-data" / "label_studio.sqlite3"


def main(out=HERE / "label" / "export.json", project="gwansang-moles"):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    row = con.execute("select id from project where title=?", (project,)).fetchone()
    if row is None:
        sys.exit(f"Label Studio 프로젝트 '{project}'를 못 찾았어요.")
    tasks = {}
    for tid, data in con.execute("select id, data from task where project_id=? order by id", (row[0],)):
        tasks[tid] = {"id": tid, "data": json.loads(data), "annotations": []}
    for aid, tid, res, cancelled in con.execute(
            "select id, task_id, result, was_cancelled from task_completion where project_id=? order by id", (row[0],)):
        if tid in tasks:
            tasks[tid]["annotations"].append({"id": aid, "result": json.loads(res or "[]"),
                                              "was_cancelled": bool(cancelled)})
    con.close()
    Path(out).write_text(json.dumps(list(tasks.values()), ensure_ascii=False))
    done = sum(1 for t in tasks.values() if any(not a["was_cancelled"] for a in t["annotations"]))
    print(f"작업 {len(tasks)}개 중 표시한 것 {done}개 → {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
