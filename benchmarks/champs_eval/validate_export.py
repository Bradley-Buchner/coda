#!/usr/bin/env python3
"""Validate the CHAMPS metrics file before it leaves Explorer.

    python3 -I validate_export.py FILE [--promote DIR]
    python3 -I validate_export.py --check FILE        # exit 0 pass, 1 fail, 2 usage

Stdlib only, Python 3.8+, standalone (callers may run a pinned copy with
--check). Problems are '<key.path>: <reason>' and never show a value or
an unexpected key. The schema (champs_tog_metrics/3) is a closed key tree.
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

SCHEMA = "champs_tog_metrics/3"
METRICS = ("SC_top1", "SC_top3", "AiC_top1", "AiC_top3")
NESTED = (("SC_top1", "SC_top3"), ("SC_top1", "AiC_top1"), ("SC_top3", "AiC_top3"),
          ("AiC_top1", "AiC_top3"), ("SC_top1", "AiC_top3"))  # (subset, superset)
ALPHA = 0.05
MIN_CELL = 5
FAMILIES = {"family1": "zeroshot", "family2": "rerank_no_kg"}  # comparator; tog is tested
PRIMARY = ("p3", "p5")
PHASES = ("p1", "p2", "p3", "p4", "p5")
ARMS = ("zeroshot", "tog", "rerank_no_kg")
STATUSES = ("reported", "not_reportable", "not_tested")
MAX_BYTES = 65536


def allowed_count(k, n):
    """Rule 6: no count under 5 (0 included) is written or derivable as n - k."""
    return MIN_CELL <= k <= n - MIN_CELL


def mcnemar_p(b, c):
    """Exact two-sided McNemar p for discordant counts b and c."""
    m = b + c
    if m == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m)


def holm(ps):
    """Holm step-down adjusted p-values for {name: p}."""
    order = sorted(ps, key=lambda k: (ps[k], k))
    out, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * ps[key]))
        out[key] = running
    return out


def _no_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate key")
        obj[key] = value
    return obj


def _no_constant(_name):
    raise ValueError("NaN or Infinity")


def parse(raw):
    if len(raw) > MAX_BYTES:
        raise ValueError("over 65536 bytes")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise ValueError("not ASCII") from None
    try:
        doc = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except json.JSONDecodeError:
        raise ValueError("not valid JSON") from None
    except RecursionError:
        raise ValueError("nested too deeply") from None
    if not isinstance(doc, dict):
        raise ValueError("not a JSON object")
    return doc


def _int(v):
    return type(v) is int


def _rate(v):
    return type(v) in (int, float) and 0 <= v <= 1 and round(v, 3) == v


def _small(k):
    return k < MIN_CELL


def check_doc(doc):
    out = []

    def bad(path, why):
        out.append(f"{path}: {why}")

    def keys(obj, path, required, optional=()):
        """Known keys present, or None if obj is not an object."""
        if not isinstance(obj, dict):
            bad(path, "not an object")
            return None
        if any(k not in required and k not in optional for k in obj):
            bad(path, "unknown key")
        for k in required:
            if k not in obj:
                bad(f"{path}.{k}" if path != "doc" else k, "missing")
        return [k for k in tuple(required) + tuple(optional) if k in obj]

    top = ("schema", "synthetic", "commit", "n", "phases", "families")
    if keys(doc, "doc", top) != list(top):
        return out
    if doc["schema"] != SCHEMA:
        bad("schema", "not " + SCHEMA)
    if type(doc["synthetic"]) is not bool:
        bad("synthetic", "not a bool")
    if not (isinstance(doc["commit"], str) and re.fullmatch(r"[0-9a-f]{40}", doc["commit"])):
        bad("commit", "not 40 lowercase hex")
    n = doc["n"]
    if not (_int(n) and 10 <= n <= 100000):
        bad("n", "not an integer in 10..100000")
        return out

    hits = {}  # (phase, arm) -> {metric: int or None}
    for ph in keys(doc["phases"], "phases", PRIMARY, ("p1", "p2", "p4")) or ():
        need = ARMS if ph in PRIMARY else ("zeroshot",)
        for arm in keys(doc["phases"][ph], f"phases.{ph}", need, ARMS) or ():
            path = f"phases.{ph}.{arm}"
            got = hits[(ph, arm)] = {}
            for m in keys(doc["phases"][ph][arm], path, METRICS) or ():
                mp, cell = f"{path}.{m}", doc["phases"][ph][arm][m]
                got[m] = None
                if keys(cell, mp, ("hits", "rate")) != ["hits", "rate"]:
                    continue
                h, r = cell["hits"], cell["rate"]
                if h is None and r is None:
                    continue
                if h is None or r is None:
                    bad(mp, "hits and rate must be null together")
                elif not (_int(h) and 0 <= h <= n):
                    bad(mp + ".hits", "not an integer in 0..n")
                elif not allowed_count(h, n):
                    bad(mp + ".hits", "count or its complement is under 5")
                if r is not None and not _rate(r):
                    bad(mp + ".rate", "not a number in [0, 1] with at most 3 decimals")
                elif _int(h) and 0 <= h <= n and r is not None:
                    got[m] = h
                    if r != round(h / n, 3):
                        bad(mp + ".rate", "differs from hits / n rounded to 3 decimals")
            for sub, sup in NESTED:
                if got.get(sub) is not None and got.get(sup) is not None:
                    if _small(got[sup] - got[sub]):
                        bad(f"{path}.{sup}", f"differs from {sub} by under 5")

    def check_cell(cell, path, ph, comp):
        """The unrounded McNemar p if the cell is valid, else None."""
        if keys(cell, path, ("b", "c", "p")) != ["b", "c", "p"]:
            return None
        b, c, p = cell["b"], cell["c"], cell["p"]
        if not (_int(b) and _int(c) and b >= 0 and c >= 0 and b + c <= n):
            bad(path, "b and c must be integers in 0..n")
            return None
        t = hits.get((ph, "tog"), {}).get("SC_top1")
        z = hits.get((ph, comp), {}).get("SC_top1")
        if t is None or z is None:
            bad(path, "shown while an arm's SC_top1 hits is null")
            return None
        before = len(out)
        if b < MIN_CELL or c < MIN_CELL:
            bad(path, "b or c is under 5")
        if _small(t - b) or _small(n - t - c):
            bad(path, "a concordant count is under 5")
        if b - c != t - z:
            bad(path, "b - c differs from the SC_top1 hits difference")
        exact = mcnemar_p(b, c)
        if not _rate(p) or p != round(exact, 3):
            bad(path + ".p", "not the exact McNemar p rounded to 3 decimals")
        return exact if len(out) == before else None

    fams = doc["families"]
    all_reject = False
    for fam in keys(fams, "families", tuple(FAMILIES)) or ():
        path, f = f"families.{fam}", fams[fam]
        if keys(f, path, ("status", "cells", "holm", "reject")) != ["status", "cells", "holm", "reject"]:
            continue
        status, cells = f["status"], f["cells"]
        if status not in STATUSES:
            bad(path + ".status", "not an allowed status")
            continue
        exact, shown = {}, []
        for ph in keys(cells, path + ".cells", PRIMARY) or ():
            if cells[ph] is not None:
                shown.append(ph)
                p = check_cell(cells[ph], f"{path}.cells.{ph}", ph, FAMILIES[fam])
                if p is not None:
                    exact[ph] = p
        if status == "reported":
            if len(shown) < 2:
                bad(path, "reported with a null cell")
            elif len(exact) == 2:
                adj = holm(exact)
                shown_holm = f["holm"]
                if not (isinstance(shown_holm, dict) and all(map(_rate, shown_holm.values()))
                        and shown_holm == {k: round(a, 3) for k, a in adj.items()}):
                    bad(path + ".holm", "differs from Holm of the exact McNemar p values")
                reject = f["reject"]
                if not (isinstance(reject, dict) and all(type(v) is bool for v in reject.values())
                        and reject == {k: a <= ALPHA for k, a in adj.items()}):
                    bad(path + ".reject", "differs from the recomputed Holm decisions")
        else:
            for k in ("holm", "reject"):
                if f[k] is not None:
                    bad(f"{path}.{k}", "must be null unless status is reported")
            if status == "not_tested" and shown:
                bad(path + ".cells", "must be null when not tested")
        if fam == "family1":
            if status == "not_tested":
                bad(path + ".status", "family1 is always tested")
            reject = f["reject"]
            all_reject = (status == "reported" and isinstance(reject, dict) and len(reject) == 2
                          and all(v is True for v in reject.values()))
        elif (status == "not_tested") == all_reject:
            bad(path, "tested if and only if family1 is reported and rejects in every cell")
    return out


def _problems(raw):
    try:
        doc = parse(raw)
    except ValueError as exc:
        return [f"file: {exc}"]
    return check_doc(doc)


def validate(path):
    return _problems(Path(path).read_bytes())


def promote(src, dest_dir):
    """Validate src, write it under dest_dir (new name only, mode 0600), then remove src."""
    src, dest_dir = Path(src), Path(dest_dir)
    raw = src.read_bytes()
    if _problems(raw):
        raise ValueError("the file fails validation")
    if parse(raw)["synthetic"] is False:
        for other in sorted(dest_dir.glob("*.json")):
            try:
                doc = parse(other.read_bytes())
            except (OSError, ValueError):
                continue
            if str(doc.get("schema", "")).startswith("champs_tog_metrics/") \
                    and doc.get("synthetic") is False:
                raise ValueError("the destination already holds a real export; move it out first")
    dest = dest_dir / src.name
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        view = memoryview(raw)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.unlink(src)
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validate (and promote) the CHAMPS metrics file.")
    ap.add_argument("file", nargs="?", metavar="FILE")
    ap.add_argument("--check", metavar="FILE")
    ap.add_argument("--promote", metavar="DIR")
    args = ap.parse_args(argv)
    if (args.file is None) == (args.check is None) or (args.check and args.promote):
        ap.error("give FILE [--promote DIR] or --check FILE")
    try:
        problems = validate(args.file or args.check)
    except OSError:
        problems = ["file: cannot be read"]
    if not problems and args.promote:
        try:
            promote(Path(args.file), Path(args.promote))
        except FileExistsError:
            problems = ["promote: the destination name already exists"]
        except (OSError, ValueError) as exc:
            problems = ["promote: " + (str(exc) if isinstance(exc, ValueError)
                                       else "cannot write the destination")]
    print("\n".join(["FAIL"] + problems) if problems else "PASS")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
