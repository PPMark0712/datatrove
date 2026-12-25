"""Filtering and paging only the first-rule exclusions of each cleaning stage."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webui"))
import audit_index as audit  # noqa: E402


def write_rows(work_dir, relative_path, reasons, start=0):
    path = work_dir / "data_clean" / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        for index, reason in enumerate(reasons, start):
            record = {"id": index, "text": f"这是一条清洗记录 {index}"}
            if reason:
                record["metadata"] = {"filter_reason": reason}
            stream.write(b" \n" + json.dumps(record, ensure_ascii=False).encode() + b"\r\n")
    return path


def ids(page):
    values = []
    for path, position in page["locations"]:
        with open(path, "rb") as stream:
            stream.seek(position)
            values.append(json.loads(stream.readline())["id"])
    return values


def test_filter_counts_deep_pages_and_mixed_shards(tmp_path, monkeypatch):
    short, long, empty = "gopher_short_doc", "gopher_long_doc", "empty"
    folder = "2_quality_filter/en/removed/2_gopher_quality_filter"
    write_rows(tmp_path, f"{folder}/{short}/01.jsonl", [short, long, empty] * 8)
    write_rows(tmp_path, f"{folder}/{short}/02.jsonl", [None] * 115, start=24)
    write_rows(tmp_path, "2_quality_filter/en/output/01.jsonl", [None] * 2)
    counts = audit.reason_counts(tmp_path, "quality")
    assert counts == {short: 123, long: 8, empty: 8}
    assert "这是一条清洗记录".encode() not in next((tmp_path / ".cache").glob("*.sqlite3")).read_bytes()

    def no_rescan(*args, **kwargs):
        pytest.fail("An indexed page must not rescan JSONL files")

    monkeypatch.setattr(audit, "_offsets", no_rescan)
    combined = audit.audit_page(tmp_path, "quality", [short, empty, short], 7)
    assert combined["counts"] == counts
    assert combined["reasons"] == [short, empty]
    assert (combined["page"], combined["pages"], combined["total"]) == (7, 7, 131)
    assert ids(combined) == [136, 137, 138, *range(2, 24, 3)]
    assert ids(audit.audit_page(tmp_path, "quality", [short], 1000)) == [136, 137, 138]
    assert ids(audit.audit_page(tmp_path, "quality", [long], 0)) == list(range(1, 24, 3))
    first = audit.audit_page(tmp_path, "quality", [])
    assert first["total"] == 139
    assert ids(first) == [*range(0, 24, 3), *range(24, 36)]
    assert not audit.audit_page(tmp_path, "quality", ["not_a_reason"])["locations"]


def test_legacy_stages_and_replaced_shards(tmp_path):
    other = "1_language_filter/removed/1_other_languages/00000.jsonl"
    low = "1_language_filter/removed/2_below_language_score_threshold/00000.jsonl"
    write_rows(tmp_path, other, [None])
    assert audit.reason_counts(tmp_path, "language") == {"language_or_confidence": 1}
    low_path = write_rows(tmp_path, low, [None])
    assert audit.reason_counts(tmp_path, "language") == {"language_or_confidence": 1, "low_language_score": 1}
    write_rows(tmp_path, "3_minhash_deduplication/en/4_result/removed/00000.jsonl", [None] * 20)
    assert audit.audit_page(tmp_path, "dedup")["counts"] == {"minhash_duplicate": 20}
    assert audit.audit_page(tmp_path, "dedup")["pages"] == 1
    low_path.unlink()
    write_rows(tmp_path, other, ["other_language"] * 21)
    assert ids(audit.audit_page(tmp_path, "language", page=2)) == [20]
    assert audit.reason_counts(tmp_path, "language") == {"other_language": 21}
    empty = audit.audit_page(tmp_path, "quality", page=19)
    assert empty["total"] == 0 and empty["page"] == empty["pages"] == 1
    assert not empty["locations"]
    with pytest.raises(ValueError, match="未知清洗阶段"):
        audit.audit_page(tmp_path, "../sample")


def test_concurrent_first_read_and_failed_rebuild(tmp_path):
    path = write_rows(tmp_path, "2_quality_filter/en/removed/a/01.jsonl", ["empty"] * 100)
    with ThreadPoolExecutor(max_workers=5) as pool:
        pages = list(pool.map(lambda n: audit.audit_page(tmp_path, "quality", page=n), range(1, 6)))
    assert [row for page in pages for row in ids(page)] == list(range(100))
    original = path.read_bytes()
    path.write_bytes(original + b"invalid")
    with pytest.raises(ValueError, match="第 201 行"):
        audit.reason_counts(tmp_path, "quality")
    path.write_bytes(original)
    assert audit.reason_counts(tmp_path, "quality") == {"empty": 100}


def test_expanded_reason_and_same_size_changes(tmp_path):
    path = write_rows(tmp_path, "2_quality_filter/zh/removed/00.jsonl", [])
    path.write_text('{"filter_reason":"dup_line_char_frac","text":"one"}\n', encoding="utf-8")
    assert audit.reason_counts(tmp_path, "quality") == {"dup_line_char_frac": 1}
    replacement = path.with_suffix(".tmp")
    replacement.write_text('{"filter_reason":"dup_para_char_frac","text":"two"}\n', encoding="utf-8")
    assert path.stat().st_size == replacement.stat().st_size
    replacement.replace(path)
    page = audit.audit_page(tmp_path, "quality", "dup_para_char_frac")
    assert page["total"] == 1
    assert page["counts"] == {"dup_para_char_frac": 1}
