"""Persistent byte offsets for paging through a task's excluded JSONL records."""

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

if __package__:
    from .cleaning_audit import audit_metadata, exclusion_source
else:
    from cleaning_audit import audit_metadata, exclusion_source


PAGE_SIZE = 20


def _sources(work_dir, stage):
    files = exclusion_source(work_dir, stage)["files"]
    signature = []
    for path in files:
        info = Path(path).stat()
        signature.append((path, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino))
    return files, json.dumps(signature)


def _offsets(files, stage, counts):
    """Stream the source once. A shard can contain more than one reason."""
    ids = {}
    for file_id, path in enumerate(files):
        offset = 0
        with open(path, "rb") as source:
            for number, line in enumerate(source, 1):
                if line.strip():
                    try:
                        reason = audit_metadata(json.loads(line), path, stage)["filter_reason"]
                    except (ValueError, TypeError, AttributeError) as exc:
                        raise ValueError(f"{Path(path).name} 第 {number} 行的清洗记录格式错误") from exc
                    reason_id = ids.setdefault(reason, len(ids))
                    ordinal = counts.get(reason, 0)
                    counts[reason] = ordinal + 1
                    yield reason_id, ordinal, file_id, offset
                offset += len(line)


@contextmanager
def _index(work_dir, stage):
    files, signature = _sources(work_dir, stage)
    if not files:
        yield None, [], {}
        return

    cache = Path(work_dir) / ".cache"
    cache.mkdir(exist_ok=True)
    try:
        with closing(sqlite3.connect(cache / f"audit-{stage}.sqlite3", timeout=60)) as db, db:
            # Serialize builders across processes and publish counts and offsets atomically.
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS manifest (signature TEXT, counts TEXT)")
            cached = db.execute("SELECT counts FROM manifest WHERE signature = ?", (signature,)).fetchone()
            if cached:
                counts = dict(json.loads(cached[0]))
            else:
                db.execute("CREATE TABLE IF NOT EXISTS offsets ("
                           "reason INTEGER, ordinal INTEGER, file_id INTEGER, position INTEGER, "
                           "PRIMARY KEY (reason, ordinal)) WITHOUT ROWID")
                db.execute("DELETE FROM offsets")
                counts = {}
                db.executemany("INSERT INTO offsets VALUES (?, ?, ?, ?)", _offsets(files, stage, counts))
                if _sources(work_dir, stage)[1] != signature:
                    raise OSError("清洗结果已更新，请重新加载")
                # The position of a reason in this list is its compact integer database key.
                db.execute("DELETE FROM manifest")
                db.execute("INSERT INTO manifest VALUES (?, ?)", (signature, json.dumps(list(counts.items()))))
            yield db, files, counts
    except sqlite3.Error as exc:
        raise OSError(f"清洗记录索引不可用：{exc}") from exc


def reason_counts(work_dir, stage):
    """Return the number of excluded documents for each first failing rule."""
    with _index(work_dir, stage) as (_, _, counts):
        return counts


def audit_page(work_dir, stage, reasons=None, page=1):
    """Return only one page of locations, grouped by reason in first-seen order."""
    selected = [reasons] if isinstance(reasons, str) else list(dict.fromkeys(reasons or ()))
    with _index(work_dir, stage) as (db, files, counts):
        total = sum(counts.get(reason, 0) for reason in selected) if selected else sum(counts.values())
        pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
        page = min(pages, max(1, int(page or 1)))
        skip = (page - 1) * PAGE_SIZE
        locations = []
        # Jump over entire reasons by count, then seek by primary key, even on the last page.
        for key, (reason, count) in enumerate(counts.items()):
            if selected and reason not in selected:
                continue
            if skip >= count:
                skip -= count
                continue
            rows = db.execute("SELECT file_id, position FROM offsets WHERE reason = ? AND ordinal >= ? "
                              "ORDER BY ordinal LIMIT ?", (key, skip, PAGE_SIZE - len(locations)))
            locations.extend((files[index], position) for index, position in rows)
            if len(locations) == PAGE_SIZE:
                break
            skip = 0
    return {"audit": stage, "counts": counts, "reasons": selected, "total": total, "page": page,
            "pages": pages, "locations": locations}
