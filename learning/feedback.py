"""Local feedback and human-review storage for SaeedLM."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEEDBACK_FILE = ROOT / "learning" / "feedback_store.jsonl"
PENDING_FILE = ROOT / "learning" / "pending_review.jsonl"
REVIEW_FILE = ROOT / "learning" / "review_history.jsonl"
LESSONS_FILE = ROOT / "learning" / "lessons_v4.jsonl"


def new_id():
    return uuid.uuid4().hex


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_feedback(record):
    """Save one rating per answer_id."""
    answer_id = str(record.get("answer_id", "")).strip()
    if not answer_id:
        raise ValueError("answer_id مطلوب لربط التقييم بإجابة محددة.")

    existing = read_jsonl(FEEDBACK_FILE)
    if any(row.get("answer_id") == answer_id for row in existing):
        return False

    item = dict(record)
    item["timestamp"] = timestamp()
    append_jsonl(FEEDBACK_FILE, item)
    return True


def submit_review(item):
    """Submit a correction or lesson for human review."""
    item = dict(item)
    item["item_id"] = item.get("item_id") or new_id()
    item["created_at"] = timestamp()
    item["status"] = "pending"
    append_jsonl(PENDING_FILE, item)
    return item["item_id"]


def pending_items():
    decided = {
        row.get("item_id")
        for row in read_jsonl(REVIEW_FILE)
        if row.get("decision") in {"approved", "rejected"}
    }
    return [
        row for row in read_jsonl(PENDING_FILE)
        if row.get("item_id") not in decided
    ]


def decide_item(item_id, decision):
    """Approve/reject an item; approval makes knowledge retrievable, not trained."""
    if decision not in {"approved", "rejected"}:
        raise ValueError("قرار المراجعة غير صالح.")

    if any(
        row.get("item_id") == item_id
        for row in read_jsonl(REVIEW_FILE)
    ):
        return False

    item = next(
        (row for row in read_jsonl(PENDING_FILE)
         if row.get("item_id") == item_id),
        None,
    )
    if item is None:
        raise ValueError("عنصر المراجعة غير موجود.")

    if decision == "approved":
        lessons = read_jsonl(LESSONS_FILE)
        lesson_id = item.get("lesson_id") or ("R-" + item_id[:12])

        if any(row.get("lesson_id") == lesson_id for row in lessons):
            raise ValueError("معرّف الدرس موجود مسبقاً.")

        lesson = {
            "version": "V4",
            "lesson_id": lesson_id,
            "title": item.get("title", ""),
            "objective": item.get("objective", ""),
            "content": item.get("content", ""),
            "exercise": item.get("exercise", ""),
            "assessment": item.get("assessment", ""),
            "status": "approved",
        }
        append_jsonl(LESSONS_FILE, lesson)

    append_jsonl(REVIEW_FILE, {
        "item_id": item_id,
        "decision": decision,
        "decided_at": timestamp(),
    })
    return True
