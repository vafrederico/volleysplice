"""Local-only adjudication server for independent volleyball contact annotations."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
from statistics import median

from analysis.interaction_labels import ACTIONS, TECHNIQUES, contact_labels

ASSETS = Path(__file__).with_name("contact_review_ui")
FIELDS = ("frame", "actor", "action", "technique")


def group_contacts(predictions, fps):
    """Join nearest observations first within a 200 ms span, once per model."""
    groups = [{m: p} for m, rows in predictions.items() for p in rows]
    groups.sort(key=lambda g: next(iter(g.values()))["frame"])
    while True:
        choices = []
        for i, (left, right) in enumerate(zip(groups, groups[1:])):
            if left.keys() & right.keys():
                continue
            frames = [p["frame"] for p in (left | right).values()]
            distance = max(frames) - min(frames)
            if distance <= fps * .2:
                choices.append((distance, i))
        if not choices:
            return groups
        _, i = min(choices)
        groups[i].update(groups.pop(i + 1))


def priority(group, model_count, fps):
    reasons = {}
    rows = list(group.values())
    if not rows:
        return 65, ["Empty rally"]
    if len(rows) < model_count:
        reasons["Missing vote"] = 40 + 8 * (model_count - len(rows))
    for field, label, weight in (("action", "Action", 40), ("actor", "Player", 35),
                                 ("technique", "Technique", 25)):
        values = {p[field] for p in rows}
        if len(values) > 1:
            reasons[label] = weight
        if None in values or "unknown" in values:
            reasons["Unknown"] = 15
    times = [p["frame"] for p in rows]
    if max(times) - min(times) >= .1 * fps:
        reasons["Timing"] = 18
    if any(p["confidence"] == "low" or p["uncertaintyFrames"] >= .2 * fps for p in rows):
        reasons["Uncertain"] = 20
    elif any(p["confidence"] == "medium" for p in rows):
        reasons["Medium confidence"] = 5
    return sum(reasons.values()), list(reasons)


def load_dataset(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    models = manifest["models"]
    sources, media, items = {}, {}, {}
    for key, source in manifest["sources"].items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", key):
            raise ValueError("Invalid source key")
        media[key] = folder / source.pop("media")
        if not media[key].is_file():
            raise ValueError(f"Missing video for {key}")
        files = source.pop("labels")
        sources[key] = source
        fps = source["fps"]
        available = range(1, len(source["rallies"]) + 1)
        requested = source.pop("includeRallies", available)
        if not requested or not set(requested).issubset(available):
            raise ValueError(f"Invalid rally selection for {key}")
        rows = {i: {} for i in requested}
        source_models = list(source.get("runs", {})) or models
        coverage = source.get("coverage", {})
        if set(files) != set(source_models) or not set(coverage).issubset(source_models):
            raise ValueError(f"Invalid model configuration for {key}")
        for model in source_models:
            for filename in files[model]:
                for line in (folder / filename).read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    number, payload = line.strip().split(maxsplit=1)
                    rally = int(number)
                    if rally not in rows or model in rows[rally]:
                        raise ValueError(f"Invalid or duplicate rally {key} {model} {rally}")
                    proposals = contact_labels([] if payload == "NONE" else [payload],
                                               players=set(source["roster"]), frame_count=source["frames"])
                    a, b = source["rallies"][rally - 1]
                    for p in proposals:
                        p.pop("group")
                        if not a - fps <= p["frame"] <= b + fps:
                            raise ValueError(f"Contact outside {key} {model} rally {rally}: {p}")
                    rows[rally][model] = proposals
        # A re-grouped dataset can keep the original decision IDs, leaving gaps
        # for retired contacts. Never silently reuse one ID for two groups.
        numbers = source.pop("itemNumbers", {})
        if not isinstance(numbers, dict) or not numbers.keys() <= {str(n) for n in rows}:
            raise ValueError(f"Invalid item numbers for {key}")
        for rally, proposals in rows.items():
            expected = {m for m in source_models if m not in coverage or rally in coverage[m]}
            if not expected or set(proposals) != expected:
                raise ValueError(f"Incomplete coverage at {key} rally {rally}")
            groups = group_contacts(proposals, fps) or [{}]
            ids = numbers.get(str(rally), list(range(len(groups))))
            if (not isinstance(ids, list) or len(ids) != len(groups)
                    or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids)):
                raise ValueError(f"Invalid item numbers for {key} rally {rally}")
            for i, group in zip(ids, groups):
                score, reasons = priority(group, len(expected), fps)
                if not group and source.get("unit") == "Clip":
                    score, reasons = 0, ["No predicted touch"]
                frame = round(median(p["frame"] for p in group.values())) if group else source["rallies"][rally-1][0]
                uid = f"{key}-{rally}-{i}"
                items[uid] = dict(id=uid, source=key, rally=rally, frame=frame, proposals=group,
                                  score=score, reasons=reasons)
    return dict(models=models, runs=manifest.get("runs", {}), sources=sources, items=items, actions=sorted(ACTIONS),
                techniques=sorted(TECHNIQUES)), media


class Conflict(Exception):
    pass


class Review:
    def __init__(self, folder, path):
        self.data, self.media = load_dataset(folder)
        self.path = path
        guides = folder / "guides.json"
        self.guides = json.loads(guides.read_text(encoding="utf-8")) if guides.exists() else {}
        self.stills = {}
        for key, source in self.data["sources"].items():
            for frame, guide in self.guides.get(source["index"], {}).items():
                self.stills[f"/still/{key}/{frame}"] = folder / "stills" / guide["image"]
        def fingerprint(record):
            return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()

        metadata = {k: v for k, v in self.data.items() if k not in ("items", "sources")}
        hashes = {key: fingerprint(item) for key, item in self.data["items"].items()}
        hashes["schema"] = fingerprint(metadata)
        for key, source in self.data["sources"].items():
            hashes["source:" + key] = fingerprint(source)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS dataset (id TEXT PRIMARY KEY, hash TEXT)")
            db.execute("""CREATE TABLE IF NOT EXISTS history
                       (id TEXT, revision INTEGER, saved TEXT, decision TEXT, PRIMARY KEY(id,revision))""")
            db.execute("""CREATE TABLE IF NOT EXISTS boxes
                       (source TEXT, frame INTEGER, target TEXT, revision INTEGER, saved TEXT, box TEXT,
                        PRIMARY KEY(source,frame,target,revision))""")
            previous = dict(db.execute("SELECT id,hash FROM dataset"))
            if "metadata" in previous:
                # Legacy databases bound all recordings in a single digest.
                # Check that exact subset before allowing an additional recording.
                keys = {uid.rsplit("-", 2)[0] for uid in previous if uid != "metadata"}
                original = {k: v for k, v in self.data["sources"].items() if k in keys}
                if fingerprint(dict(metadata, sources=original)) != previous.pop("metadata"):
                    raise ValueError("Dataset changed. Use a new decision database.")
                db.execute("DELETE FROM dataset WHERE id='metadata'")
            if any(hashes.get(key) != digest for key, digest in previous.items()):
                raise ValueError("Dataset changed. Use a new decision database.")
            db.executemany("INSERT OR IGNORE INTO dataset VALUES (?,?)", hashes.items())

    def latest(self):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""SELECT id, revision, saved, decision FROM history
                              WHERE (id,revision) IN (SELECT id,MAX(revision) FROM history GROUP BY id)""")
            return {key: dict(revision=rev, saved=stamp, decision=json.loads(value))
                    for key, rev, stamp, value in rows}

    def boxes(self):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""SELECT * FROM boxes WHERE (source,frame,target,revision) IN
                              (SELECT source,frame,target,MAX(revision) FROM boxes GROUP BY source,frame,target)""")
            return [dict(sourceIndex=s, frame=f, target=t, revision=r, saved=stamp, boxXYXY=json.loads(box))
                    for s, f, t, r, stamp, box in rows]

    def save_box(self, key, frame, target, revision, box):
        source = self.data["sources"][key]
        if (type(frame) is not int or not 0 <= frame < source["frames"]
                or target not in [*source["roster"], "@ball"]):
            raise ValueError("Unknown target or frame")
        if box is not None:
            if not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
                raise ValueError("Expected pixel edges")
            x, y, right, bottom = box
            if not (0 <= x < right <= source["width"] and 0 <= y < bottom <= source["height"]):
                raise ValueError("Box outside video")
        saved = datetime.now(timezone.utc).isoformat()
        identity = (source["index"], frame, target)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("""SELECT COALESCE(MAX(revision),0) FROM boxes
                                  WHERE source=? AND frame=? AND target=?""", identity).fetchone()[0]
            if current != revision:
                raise Conflict
            db.execute("INSERT INTO boxes VALUES (?,?,?,?,?,?)", (*identity, current+1, saved, json.dumps(box)))
        return dict(sourceIndex=source["index"], frame=frame, target=target, revision=current+1,
                    saved=saved, boxXYXY=box)

    def export_boxes(self):
        sources = {s["index"]: s for s in self.data["sources"].values()}
        for record in self.boxes():
            if record["boxXYXY"] is None:
                continue
            src = sources[record["sourceIndex"]]
            x, y, right, bottom = record["boxXYXY"]
            yield dict(**record, kind="ball" if record["target"] == "@ball" else "player",
                       width=src["width"], height=src["height"], fps=src["fps"],
                       centerXY=[(x+right)/2, (y+bottom)/2], provenance="human")

    def save(self, uid, revision, value):
        base = uid.split("~")[0]
        item = self.data["items"].get(base)
        if not item or (uid != base and not re.fullmatch(r"[a-zA-Z0-9_-]+~[0-9a-f]{32}", uid)):
            raise ValueError("Invalid review item")
        source = self.data["sources"][item["source"]]
        if value is not None:
            status = value["status"]
            note = value.get("note", "")
            if status not in ("confirmed", "rejected", "flagged") or not isinstance(note, str) or len(note) > 1000:
                raise ValueError("Invalid decision or note")
            decision = dict(status=status, note=note)
            if status == "confirmed":
                model = value.get("model")
                if model is not None and (model not in item["proposals"] or uid != base):
                    raise ValueError("Unavailable model")
                label = item["proposals"][model] if model else value
                a, b = source["rallies"][item["rally"] - 1]
                extras = value.get("additional", [])
                if not isinstance(extras, list):
                    raise ValueError("Expected additional contacts")
                contacts = []
                for touch in [label, *extras]:
                    f = touch["frame"]
                    if (type(f) is not int or not max(0, a - 3 * source["fps"]) <= f <= min(source["frames"]-1, b + 3 * source["fps"])
                            or touch["actor"] not in [None, *source["roster"]]
                            or touch["action"] not in ACTIONS or touch["technique"] not in TECHNIQUES):
                        raise ValueError("Check frame, player, action and technique")
                    row = {k: touch[k] for k in FIELDS}
                    if row in contacts:
                        raise ValueError("Duplicate contact")
                    contacts.append(row)
                decision.update(contacts[0], model=model)
                if extras:
                    decision["additional"] = contacts[1:]
            value = decision
        saved = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT COALESCE(MAX(revision),0) FROM history WHERE id=?", (uid,)).fetchone()[0]
            if current != revision:
                raise Conflict
            db.execute("INSERT INTO history VALUES (?,?,?,?)", (uid, current+1, saved, json.dumps(value)))
        return dict(revision=current+1, saved=saved, decision=value)

    def export(self):
        for uid, state in self.latest().items():
            if state["decision"] is None:
                continue
            item = self.data["items"][uid.split("~")[0]]
            source = self.data["sources"][item["source"]]
            runs = source.get("runs", self.data["runs"])
            coverage = source.get("coverage", {})
            models = [m for m in (runs or self.data["models"])
                      if m not in coverage or item["rally"] in coverage[m]]
            yield dict(schemaVersion=1, id=uid, sourceIndex=source["index"], fps=source["fps"],
                       rally=item["rally"], unit=source.get("unit", "Rally"), models=models,
                       runs={m: runs[m] for m in models if m in runs},
                       proposals={} if "~" in uid else item["proposals"], **state)


def handler(review, folder):
    class Handler(BaseHTTPRequestHandler):
        def allowed(self):
            host = self.headers.get("Host")
            if host not in {f"{h}:{self.server.server_port}" for h in ("localhost", "127.0.0.1")} or (
                self.headers.get("Origin") not in (None, "http://" + host)
            ):
                self.send_error(403)
                return False
            return True

        def respond(self, body, kind="application/json", status=200):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; style-src 'self' 'unsafe-inline'")
            if kind == "application/x-ndjson":
                name = "boxes" if self.path == "/export-boxes" else "contact-decisions"
                self.send_header("Content-Disposition", f'attachment; filename="{name}.jsonl"')
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if not self.allowed():
                return
            if self.path not in ("/decision", "/box") or self.headers.get_content_type() != "application/json":
                return self.send_error(400)
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 16384:
                    raise ValueError()
                req = json.loads(self.rfile.read(n))
                if self.path == "/box":
                    return self.respond(review.save_box(req["source"], req["frame"], req["target"],
                                                        req["revision"], req["boxXYXY"]))
                self.respond(review.save(req["id"], req["revision"], req["decision"]))
            except Conflict:
                self.respond({"error": "Edited elsewhere. Reload before saving."}, status=409)
            except (ValueError, TypeError, KeyError, AttributeError):
                self.respond({"error": "Invalid decision. Check the selected rally and frame."}, status=400)

        def do_GET(self):
            if not self.allowed():
                return
            if self.path == "/data":
                return self.respond(dict(**review.data, states=review.latest(), guides=review.guides,
                                         boxes=review.boxes()))
            if self.path in review.stills:
                return self.respond(review.stills[self.path].read_bytes(), "image/jpeg")
            if self.path == "/export-boxes":
                return self.respond(b"".join((json.dumps(r)+"\n").encode() for r in review.export_boxes()),
                                    "application/x-ndjson")
            if self.path == "/export":
                return self.respond(b"".join((json.dumps(r)+"\n").encode() for r in review.export()),
                                    "application/x-ndjson")
            if self.path.startswith("/media/") and self.path[7:] in review.media:
                return self.stream(review.media[self.path[7:]])
            files = {"/": (ASSETS / "index.html", "text/html; charset=utf-8"),
                     "/overlays.js": (ASSETS / "overlays.js", "text/javascript"),
                     "/review.js": (ASSETS / "review.js", "text/javascript"),
                     "/review.css": (ASSETS / "review.css", "text/css"),
                     "/inter.woff2": (folder / "inter.woff2", "font/woff2")}
            if self.path in files and files[self.path][0].is_file():
                file, kind = files[self.path]
                return self.respond(file.read_bytes(), kind)
            self.send_error(404)

        def stream(self, video):
            size = video.stat().st_size
            start, end = 0, size - 1
            header = self.headers.get("Range")
            if header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
                if not match or not any(match.groups()):
                    return self.send_error(416)
                first, last = match.groups()
                start = int(first) if first else max(0, size - int(last))
                if first and last:
                    end = min(end, int(last))
                if start > end:
                    return self.send_error(416)
            self.send_response(206 if header else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with video.open("rb") as f:
                    f.seek(start)
                    while f.tell() <= end:
                        block = f.read(min(262144, end - f.tell() + 1))
                        if not block:
                            break
                        self.wfile.write(block)
            except ConnectionError:
                pass  # Browser cancelled an earlier seek.

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    review = Review(args.folder, args.database or args.folder / "decisions.sqlite")
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(review, args.folder)) as server:
        print(f"http://127.0.0.1:{server.server_port}  {len(review.data['items'])} items", flush=True)
        server.serve_forever()
