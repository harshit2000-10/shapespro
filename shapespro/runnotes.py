"""Notes and tags on saved runs, kept beside the runs (data/run_notes.json) so a run folder is never rewritten.

    get(run_id) -> {"note": str, "tags": [str]}     set(run_id, note, tags)     all() -> {run_id: {...}}
"""
import json
import os
import re
import threading

from . import paths

FILE = os.path.join(paths.USER_DATA_DIR, "run_notes.json")
_LOCK = threading.Lock()


def all():  # noqa: A001 - the module's own vocabulary
    try:
        with open(FILE, encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def get(run_id):
    return all().get(run_id) or {"note": "", "tags": []}


def set(run_id, note, tags):  # noqa: A001
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id or ""):
        raise KeyError(run_id)
    note = str(note or "").strip()[:4000]
    clean = []
    for t in tags or []:
        t = re.sub(r"\s+", " ", str(t)).strip()[:40]
        if t and t.lower() not in (c.lower() for c in clean):
            clean.append(t)
    with _LOCK:
        d = all()
        if note or clean:
            d[run_id] = {"note": note, "tags": clean[:20]}
        else:
            d.pop(run_id, None)
        os.makedirs(os.path.dirname(FILE), exist_ok=True)
        with open(FILE + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=1)
        os.replace(FILE + ".tmp", FILE)
    return d.get(run_id) or {"note": "", "tags": []}
