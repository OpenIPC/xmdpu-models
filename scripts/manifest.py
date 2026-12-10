#!/usr/bin/env python3
"""manifest.py <out-dir> [manifests.json]

Puts each model's "model" block -- what it is, for a consumer that knows only
the output type: its name, revision, output type, labels or charset, input,
uncertain range and files with their sha256 -- into <out>/<name>.json,
creating the file for a model that has none, and leaving every other key
there as it was (a detector's classes and presets).

Run after the models and their operating points are in <out>, before
SHA256SUMS is written. Running it twice gives the same files.
"""
import hashlib
import json
import sys
from pathlib import Path

OUTPUTS = {"boxes", "quads", "text", "classes", "mask"}
PRESETS = ("catchEverything", "fewerFalseAlarms")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def uncertain_from_presets(doc, name, labels):
    """Per label: from the threshold that catches everything to the one with
    fewest false alarms, of the class that label's channel is (the .json's
    "classes", one per channel)."""
    presets = doc.get("presets") or {}
    lo, hi = (presets.get(p) for p in PRESETS)
    classes = doc.get("classes") or []
    if not lo or not hi or len(classes) != len(labels):
        raise SystemExit(f"{name}: uncertain is 'presets' but its .json has no {PRESETS} presets, "
                         f"or not one class per label")
    return {lab: [lo[c], hi[c]] for lab, c in zip(labels, classes) if c in lo and c in hi}


def check(name, m):
    if m.get("output") not in OUTPUTS:
        raise SystemExit(f"{name}: output must be one of {sorted(OUTPUTS)}")
    if m["output"] == "text" and not m.get("charset"):
        raise SystemExit(f"{name}: a text model needs its charset")
    if m["output"] != "text" and not m.get("labels"):
        raise SystemExit(f"{name}: a {m['output']} model needs its labels")
    if not isinstance(m.get("rev"), int) or m["rev"] < 1:
        raise SystemExit(f"{name}: rev must be a positive integer")
    if not m.get("files"):
        raise SystemExit(f"{name}: no files")


def main():
    out = Path(sys.argv[1])
    src = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "manifests.json"
    manifests = {k: v for k, v in json.loads(src.read_text()).items() if not k.startswith("_")}
    for name, m in manifests.items():
        check(name, m)
        missing = [f for f in m["files"] if not (out / f).is_file()]
        if missing:
            raise SystemExit(f"{name}: {', '.join(missing)} not in {out}")
        path = out / f"{name}.json"
        doc = json.loads(path.read_text()) if path.is_file() else {}
        # a plate model's .json is its own manifest (lpr_set.py): the model
        # block goes into it, and the alphabet there and here are one list
        if "chars" in doc and m.get("charset") != doc["chars"]:
            raise SystemExit(f"{name}: charset in manifests.json is not {path.name}'s chars")
        block = {"name": name, "rev": m["rev"], "output": m["output"]}
        for k in ("labels", "charset", "input"):
            if k in m:
                block[k] = m[k]
        block["uncertain"] = uncertain_from_presets(doc, name, m["labels"]) if m["uncertain"] == "presets" else m["uncertain"]
        block["files"] = {f: sha256(out / f) for f in m["files"]}
        doc["model"] = block
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        print(f"{name}.json: {m['output']}, rev {m['rev']}, {len(block['files'])} file(s)")


if __name__ == "__main__":
    main()
