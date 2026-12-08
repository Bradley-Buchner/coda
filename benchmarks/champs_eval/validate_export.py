#!/usr/bin/env python3
"""Validate the CHAMPS metrics file before it leaves Explorer.

    python3 -I validate_export.py FILE [--promote DIR]
    python3 -I validate_export.py --check FILE        # exit 0 pass, 1 fail, 2 usage

Stdlib only, Python 3.8+, standalone (callers may run a pinned copy with
--check). Problems are '<key.path>: <reason>' and never show a value or
an unexpected key. The schema (champs_tog_metrics/4) is a closed key tree.
"uw" holds UW's own report (statsML-analysis/run/paper/bootstrap_paper.py):
bootstrap summary, paired top-1 differences, CSMF soft/hard, and the chain
length, site and sex tables. A value tied to a count is shown only when that
count, its complement and any residual left by suppressed groups are >= 5.
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

SCHEMA = "champs_tog_metrics/4"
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
MAX_BYTES = 262144
# UW's report: metrics_on keys, and the top-k count each value needs shown
UW_METRICS = {"SC": ("top1", "top3", "macroF1", "ccc", "csmf"),
              "AiC": ("top1", "top3", "macroF1", "ccc", "normAiC")}
ANCHOR = {"top1": "_top1", "top3": "_top3", "macroF1": "_top1", "ccc": "_top1", "csmf": "_top1",
          "normAiC": "_top3"}  # metric -> suffix of the regime's hits metric
COMPARISONS = {"tog_vs_zeroshot": ("tog", "zeroshot"), "tog_vs_rerank_no_kg": ("tog", "rerank_no_kg")}
STARS = ("", "*", "**", "***")
UW_SEED, UW_NBOOT = 2026, 1000
BEST = "p5"  # UW's tables by group use each method's most complete configuration
CHAIN = ("1", "2", "3", "4", "5", "6+")
GROUPS = {"chain_length": (CHAIN, {"AiC1": "AiC_top1", "AiC3": "AiC_top3"}),
          "site": (("Ethiopia", "Kenya", "Sierra Leone", "South Africa"),
                   {"SC1": "SC_top1", "AiC1": "AiC_top1"}),
          "sex": (("Female", "Male"), {"SC1": "SC_top1", "AiC1": "AiC_top1"})}


def allowed_count(k, n):
    """Rule 6: no count under 5 (0 included) is written or derivable as n - k."""
    return MIN_CELL <= k <= n - MIN_CELL


def residual_ok(total, shown, suppressed=False):
    """The count left over (total - sum shown) is >= 5, or 0 with no group suppressed
    (else a suppressed group is known to be empty)."""
    rest = total - sum(shown)
    return rest >= MIN_CELL or (rest == 0 and not suppressed)


def nested_groups_ok(n, rows, total_sub, total_sup):
    """rows: (size, sub hits, sup hits) per group, sup within sub's superset (SC1 in
    AiC1, AiC1 in AiC3). A shown sup needs both totals shown, each group's gap and the
    gap left over in the unshown cases to pass allowed_count."""
    if all(sup is None for _, _, sup in rows):
        return True
    if total_sub is None or total_sup is None:
        return False
    both = [(g, a, b) for g, a, b in rows if None not in (g, a, b)]
    if not all(allowed_count(b - a, g) for g, a, b in both):
        return False
    rest_n = n - sum(g for g, _, _ in both)
    rest_gap = (total_sup - total_sub) - sum(b - a for _, a, b in both)
    return (rest_n == 0 and rest_gap == 0) or allowed_count(rest_gap, rest_n)


def csmf_ok(v, n):
    """With one-hot probabilities, 1 - CSMF accuracy is D / 2n for an integer D (the
    miscounted cases, twice): shown only if D / 2 >= 5."""
    return round(2 * n * (1 - v)) >= 2 * MIN_CELL


def norm_aic_ok(bucket, size, aic3, v):
    """normAiC in a chain bucket: equal to the AiC3 rate in bucket 1; in bucket 2 it
    gives the cases matching both chain causes, so those and the rest must be >= 5;
    in larger buckets it bounds such counts, so it is not shown."""
    if bucket == "1":
        return v == round(aic3 / size, 3)
    if bucket == "2":
        both = round(2 * size * v) - aic3
        return allowed_count(both, aic3 + MIN_CELL) and aic3 - both >= MIN_CELL
    return False


def hits_residual_ok(n, groups, total_hits):
    """groups: (size, hits) per group, None where suppressed. With the total hits
    shown, the suppressed groups' hits and misses must each be 0 together or >= 5."""
    if total_hits is None:
        return True
    shown = [(g, k) for g, k in groups if g is not None and k is not None]
    rest_n, rest_k = n - sum(g for g, _ in shown), total_hits - sum(k for _, k in shown)
    return (rest_n == 0 and rest_k == 0) or allowed_count(rest_k, rest_n)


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
        raise ValueError(f"over {MAX_BYTES} bytes")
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


def _rate(v, lo=0):
    return type(v) in (int, float) and lo <= v <= 1 and round(v, 3) == v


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

    top = ("schema", "synthetic", "commit", "n", "phases", "families", "uw")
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
    check_uw(doc["uw"], hits, n, doc["synthetic"], bad, keys)
    return out


def _interval(cell, path, bad, keys, names, lo=0):
    """Values of a cell whose keys are names: all null (None) or all numbers in [lo, 1]
    at 3 decimals with ci_lo <= ci_hi (the values, else None)."""
    if keys(cell, path, names) != list(names):
        return None
    vals = [cell[k] for k in names]
    if all(v is None for v in vals):
        return None
    if any(v is None for v in vals):
        bad(path, "values must be null together")
    elif not all(_rate(v, lo) for v in vals):
        bad(path, "not numbers with at most 3 decimals in range")
    elif "ci_lo" in cell and cell["ci_lo"] > cell["ci_hi"]:
        bad(path, "ci_lo above ci_hi")
    else:
        return dict(zip(names, vals))
    return None


def _count_cell(cell, path, bad, keys, size):
    """{"hits", "rate"} within a group of size `size` (None if suppressed): the hits."""
    if keys(cell, path, ("hits", "rate")) != ["hits", "rate"]:
        return None
    h, r = cell["hits"], cell["rate"]
    if h is None and r is None:
        return None
    if h is None or r is None or size is None:
        bad(path, "hits and rate must be null together, and null when n is")
    elif not (_int(h) and allowed_count(h, size)):
        bad(path + ".hits", "count or its complement is under 5")
    elif r != round(h / size, 3):
        bad(path + ".rate", "differs from hits / n rounded to 3 decimals")
    else:
        return h
    return None


def check_uw(uw, hits, n, synthetic, bad, keys):
    """UW's report, tied to the hits in phases (hits[(phase, arm)][metric])."""
    top = ("n_boot", "seed", "summary", "csmf_soft_hard", "pairwise", "chain_length", "site", "sex")
    if keys(uw, "uw", top) != list(top):
        return
    if uw["seed"] != UW_SEED:
        bad("uw.seed", "not UW's seed 2026")
    if not (_int(uw["n_boot"]) and (uw["n_boot"] >= 10 if synthetic else uw["n_boot"] == UW_NBOOT)):
        bad("uw.n_boot", "not 1000 (synthetic: at least 10)")
    arms_of = {}
    for ph, arm in hits:
        arms_of.setdefault(ph, []).append(arm)

    def anchor(ph, arm, reg, met):
        return hits.get((ph, arm), {}).get(reg + ANCHOR[met])

    summary = uw["summary"]
    for ph in keys(summary, "uw.summary", tuple(sorted(arms_of))) or ():
        for arm in keys(summary[ph], f"uw.summary.{ph}", tuple(arms_of[ph])) or ():
            for reg in keys(summary[ph][arm], f"uw.summary.{ph}.{arm}", tuple(UW_METRICS)) or ():
                for met in keys(summary[ph][arm][reg], f"uw.summary.{ph}.{arm}.{reg}",
                                UW_METRICS[reg]) or ():
                    path = f"uw.summary.{ph}.{arm}.{reg}.{met}"
                    got = _interval(summary[ph][arm][reg][met], path, bad, keys,
                                    ("estimate", "ci_lo", "ci_hi"), -1 if met == "ccc" else 0)
                    k = anchor(ph, arm, reg, met)
                    if got is not None and k is None:
                        bad(path, "shown while its top-k hits is null")
                    elif got is None and k is not None and met in ("top1", "top3"):
                        bad(path, "null while its hits is shown")
                    elif got is not None and met in ("top1", "top3") and got["estimate"] != round(k / n, 3):
                        bad(path + ".estimate", "differs from hits / n rounded to 3 decimals")
                    elif got is not None and met == "csmf" and not csmf_ok(got["estimate"], n):
                        bad(path + ".estimate", "1 - CSMF gives a miscount under 5")
    soft = uw["csmf_soft_hard"]
    for ph in keys(soft, "uw.csmf_soft_hard", tuple(sorted(arms_of))) or ():
        for arm in keys(soft[ph], f"uw.csmf_soft_hard.{ph}", tuple(arms_of[ph])) or ():
            path = f"uw.csmf_soft_hard.{ph}.{arm}"
            got = _interval(soft[ph][arm], path, bad, keys, ("soft", "hard"))
            if got is not None and anchor(ph, arm, "SC", "csmf") is None:
                bad(path, "shown while SC_top1 hits is null")
            elif got is not None and not (csmf_ok(got["soft"], n) and csmf_ok(got["hard"], n)):
                bad(path, "1 - CSMF gives a miscount under 5")
    pw = uw["pairwise"]
    for ph in keys(pw, "uw.pairwise", PRIMARY) or ():
        for comp in keys(pw[ph], f"uw.pairwise.{ph}", tuple(COMPARISONS)) or ():
            a, b = COMPARISONS[comp]
            for reg in keys(pw[ph][comp], f"uw.pairwise.{ph}.{comp}", tuple(UW_METRICS)) or ():
                path, cell = f"uw.pairwise.{ph}.{comp}.{reg}", pw[ph][comp][reg]
                if keys(cell, path, ("diff", "ci_lo", "ci_hi", "stars")) != ["diff", "ci_lo", "ci_hi", "stars"]:
                    continue
                stars = cell["stars"]
                got = _interval({k: cell[k] for k in ("diff", "ci_lo", "ci_hi")}, path, bad, keys,
                                ("diff", "ci_lo", "ci_hi"), -1)
                ka, kb = anchor(ph, a, reg, "top1"), anchor(ph, b, reg, "top1")
                if got is None:
                    if stars is not None:
                        bad(path + ".stars", "must be null when the difference is")
                    continue
                if ka is None or kb is None:
                    bad(path, "shown while an arm's top-1 hits is null")
                elif abs(got["diff"] - (ka - kb) / n) > 0.0005 + 1e-9:
                    bad(path + ".diff", "differs from the top-1 hits difference / n")
                excludes = got["ci_lo"] > 0 or got["ci_hi"] < 0
                if stars not in STARS or (stars == "***") != excludes:
                    bad(path + ".stars", "not UW's stars for this 95% interval")
    for table, (groups, metrics) in GROUPS.items():
        tab = uw[table]
        for arm in keys(tab, f"uw.{table}", tuple(arms_of.get(BEST, ()))) or ():
            rows, sizes, got_hits = tab[arm], {}, {m: {} for m in metrics}
            for g in keys(rows, f"uw.{table}.{arm}", groups) or ():
                path = f"uw.{table}.{arm}.{g}"
                extra = ("normAiC",) if table == "chain_length" else ()
                if keys(rows[g], path, ("n",) + tuple(metrics) + extra) is None:
                    continue
                size = rows[g].get("n")
                if size is not None and not (_int(size) and allowed_count(size, n)):
                    bad(path + ".n", "count or its complement is under 5")
                    size = None
                sizes[g] = size
                for m in metrics:
                    if m in rows[g]:
                        got_hits[m][g] = _count_cell(rows[g][m], f"{path}.{m}", bad, keys, size)
                if extra and "normAiC" in rows[g]:
                    v, k3 = rows[g]["normAiC"], got_hits["AiC3"].get(g)
                    if v is not None and (k3 is None or not _rate(v) or not norm_aic_ok(g, size, k3, v)):
                        bad(path + ".normAiC", "shown where it reveals a count under 5")
            path = f"uw.{table}.{arm}"
            if not residual_ok(n, [v for v in sizes.values() if v is not None],
                               any(sizes.get(g) is None for g in groups)):
                bad(path, "the suppressed groups' n is under 5, or 0")
            totals = hits.get((BEST, arm), {})
            for m, total_key in metrics.items():
                pairs = [(sizes.get(g), got_hits[m].get(g)) for g in groups]
                if totals.get(total_key) is None and any(k is not None for _, k in pairs):
                    bad(path, f"{m} shown while its total hits is null")
                elif not hits_residual_ok(n, pairs, totals.get(total_key)):
                    bad(path, f"the suppressed groups' {m} hits are derivable and under 5")
            (sub, sub_key), (sup, sup_key) = metrics.items()
            rows3 = [(sizes.get(g), got_hits[sub].get(g), got_hits[sup].get(g)) for g in groups]
            if not nested_groups_ok(n, rows3, totals.get(sub_key), totals.get(sup_key)):
                bad(path, f"{sup} minus {sub} gives a count under 5")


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
