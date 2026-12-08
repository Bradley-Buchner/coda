"""`python -m champs_eval.score [--preview]` (CODA env plus matplotlib): UW's own
bootstrap_paper does the scoring and the report. load_all/Case give the top-k hits;
run_bootstrap (1000 resamples, UW's seed 2026), summary_table, csmf_sensitivity,
pairwise_table, chain_length_table and group_table give UW's tables, unchanged, with our
arms set into UW's METHODS/BEST_CONFIG/PAIRS globals. Exact McNemar with Holm is kept as
an extra layer. Suppression and validate_export.check_doc gate the one metrics file.
UW's printed run summary (test-cause count, |V| statistics) is not exported; only the
unparsed counts are printed, as counts. --preview prints zero-shot rates only. UW's split file is never read: SPLIT_JSON is
repointed to tmp/test_ids.json first."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

from . import guard, uw_run
from . import validate_export as ve
from .guard import PHASES, Refused, say, test_size_ok

BOOTSTRAP = Path("statsML-analysis/run/paper/bootstrap_paper.py")
GLOBALS = ("SPLIT_JSON", "DECODE_CSV", "DEMO_CSV", "ML_FILES", "LLM_DIR_GLOB", "LLM_ZIP_GLOB")
ARM_OF = {"gpt-oss-120b": "zeroshot", "tog": "tog", "rerank_no_kg": "rerank_no_kg"}
MODEL_OF = {arm: model for model, arm in ARM_OF.items()}
SITE_ORDER = ["Ethiopia", "Kenya", "Sierra Leone", "South Africa"]  # bootstrap_paper.main
ITEM = {"SC_top1": "SC1", "SC_top3": "SC3", "AiC_top1": "AiC1", "AiC_top3": "AiC3"}


def load_bootstrap(uw: Path):
    """A fresh copy of UW's bootstrap_paper (its globals are repointed per run)."""
    uw_run.check_uw_tree(uw)
    spec = importlib.util.spec_from_file_location("uw_bootstrap_paper_score", Path(uw) / BOOTSTRAP)
    bp = importlib.util.module_from_spec(spec)
    old, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ in UW's tree
    try:
        spec.loader.exec_module(bp)
    finally:
        sys.dont_write_bytecode = old
    if not all(hasattr(bp, name) for name in GLOBALS + ("load_all", "Case")):
        raise Refused("bootstrap_paper lacks a global that score.repoint must set")
    return bp


def test_ids(champs: Path) -> list:
    """The zero-shot test IDs, equal across phases, in the lowest phase's order. Refuses
    an arm run whose recorded zero-shot digest is not its phase's current one."""
    scored = Path(champs) / "runs" / "scored"
    found = []
    for k in sorted(PHASES):
        runs = list((scored / f"zeroshot_p{k}").glob("run_*"))
        if not runs:
            continue
        if len(runs) != 1:
            raise Refused("a zero-shot phase has more than one merged run")
        with open(runs[0] / "predictions.jsonl", encoding="utf-8") as fh:
            found.append([json.loads(line)["champs_deid"] for line in fh if line.strip()])
    if not found:
        raise Refused("no merged zero-shot run was found")
    ids = found[0]
    if not test_size_ok(ids) or any(len(f) != len(ids) or set(f) != set(ids) for f in found):
        raise Refused("zero-shot phases must share one set of 252 test IDs (synthetic: at least 10)")
    (Path(champs) / "tmp").mkdir(mode=0o700, exist_ok=True)
    guard.write_json_atomic(Path(champs) / "tmp" / "test_ids.json", {"test": ids})
    for k in sorted(PHASES):  # each arm run must come from its phase's current zero-shot run
        zs = list((scored / f"zeroshot_p{k}").glob("run_*/predictions.jsonl"))
        digest = hashlib.sha256(zs[0].read_bytes()).hexdigest() if zs else None
        for log in scored.glob(f"*_p{k}/run_1/metrics_log.jsonl"):
            if not log.parent.parent.name.startswith("zeroshot_") and json.loads(
                    log.read_text(encoding="utf-8").splitlines()[0]).get("zeroshot") != digest:
                raise Refused("an arm run was not built from its phase's zero-shot run")
    return ids


def repoint(bp, champs: Path) -> None:
    champs, release = Path(champs), Path(champs) / "input" / "release"
    bp.SPLIT_JSON = champs / "tmp" / "test_ids.json"
    bp.DECODE_CSV = release / "CHAMPS_deid_decode_results.csv"
    bp.DEMO_CSV = release / "CHAMPS_deid_basic_demographics.csv"
    bp.ML_FILES = {}
    bp.LLM_DIR_GLOB = str(champs / "runs" / "scored" / "*" / "run_*" / "metrics_log.jsonl")
    bp.LLM_ZIP_GLOB = str(champs / "runs" / "scored" / "*.zip")


def hits_and_pairs(case, keys):
    """hits[(arm, phase)][metric] and pairs[(family, phase)] = (b, c) on SC_top1."""
    hits, correct = {}, {}
    for model, k in keys:
        arm = ARM_OF.get(model.split("/")[-1])
        if arm is None:
            raise Refused("a scored run has a model that is not zeroshot, tog or rerank_no_kg")
        item = case.items[(model, k)]
        hits[(arm, k + 1)] = {m: int(item[a].sum()) for m, a in ITEM.items()}
        correct[(arm, k + 1)] = item["SC1"]
    pairs = {}
    for (arm, phase), tog in correct.items():
        for fam, comp in ve.FAMILIES.items():
            if arm == "tog" and (comp, phase) in correct:
                other = correct[(comp, phase)]
                pairs[(fam, phase)] = (int((tog & ~other).sum()), int((~tog & other).sum()))
    return hits, pairs


def uw_report(bp, case, demo, n_boot: int) -> dict:
    """UW's report tables (bootstrap_paper.main), unsuppressed, keyed by our arm names."""
    present = {(ARM_OF[m], k + 1) for m, k in case.items}
    _idx, est, dist = bp.run_bootstrap(case, n_boot, bp.SEED)
    summary = {}
    for r in bp.summary_table(est, dist).itertuples(index=False):
        summary.setdefault((ARM_OF[r.method], r.setting + 1), {})[(r.regime, r.metric)] = (
            r.estimate, r.ci_lo, r.ci_hi)
    soft_hard = {(ARM_OF[r.method], r.setting + 1): (r.soft, r.hard)
                 for r in bp.csmf_sensitivity(case).itertuples(index=False)}
    pairwise = {}
    for ph in ve.PRIMARY:
        k = int(ph[1:])
        pairs = [(MODEL_OF[a], MODEL_OF[b]) for a, b in ve.COMPARISONS.values()
                 if (a, k) in present and (b, k) in present]
        if pairs:
            bp.PAIRS, bp.BEST_CONFIG = pairs, {m: k - 1 for m in MODEL_OF.values()}
            for r in bp.pairwise_table(est, dist).itertuples(index=False):
                comp = f"{ARM_OF[r.A]}_vs_{ARM_OF[r.B]}"
                pairwise.setdefault(k, {}).setdefault(comp, {})[r.regime] = (
                    r.diff, r.ci_lo, r.ci_hi, r.stars)
    best = int(ve.BEST[1:])
    bp.METHODS = [MODEL_OF[a] for a in ve.ARMS if (a, best) in present]
    bp.BEST_CONFIG = {m: best - 1 for m in bp.METHODS}
    chain = {}
    for r in bp.chain_length_table(case).itertuples(index=False):
        if r.V != "All":  # the All row is the p5 summary
            chain.setdefault(ARM_OF[r.method], {})[str(r.V)] = {
                "n": r.n, "AiC1": r.AiC1, "AiC3": r.AiC3, "normAiC": r.normAiC}
    groups = {}
    for table, labels, order in (("site", demo["site_iso_code"].map(bp.SITES), SITE_ORDER),
                                 ("sex", demo["sex"], ["Female", "Male"])):
        groups[table] = {}
        for r in bp.group_table(case, labels, order).itertuples(index=False):
            groups[table].setdefault(ARM_OF[r.method], {})[r.group] = {
                "n": r.n, "SC1": r.SC1, "AiC1": r.AiC1}
    return {"n_boot": n_boot, "seed": bp.SEED, "summary": summary, "soft_hard": soft_hard,
            "pairwise": pairwise, "chain_length": chain, **groups}


def _r3(x):
    return round(float(x), 3)


def _group_table(rows: dict, metrics: dict, n: int, totals: dict, chain: bool) -> dict:
    """One arm's UW group rows with sizes, hits, nested gaps and residuals suppressed
    under rule 6 (validate_export checks the same)."""
    groups = list(rows)
    raw_n = {g: int(rows[g]["n"] or 0) for g in groups}
    size = {g: raw_n[g] if ve.allowed_count(raw_n[g], n) else None for g in groups}

    def smallest(shown):
        return min((g for g in groups if shown[g] is not None), key=lambda g: raw_n[g])

    while not ve.residual_ok(n, [v for v in size.values() if v is not None],
                             any(v is None for v in size.values())):
        size[smallest(size)] = None
    hits = {}
    for m, total_key in metrics.items():
        raw_k = {g: round(float(rows[g][m]) * raw_n[g]) if raw_n[g] else 0 for g in groups}
        k = {g: raw_k[g] if totals.get(total_key) is not None and size[g] is not None
             and ve.allowed_count(raw_k[g], size[g]) else None for g in groups}
        while not ve.hits_residual_ok(n, [(size[g], k[g]) for g in groups], totals.get(total_key)):
            k[smallest(k)] = None
        hits[m] = k
    (sub, sub_key), (sup, sup_key) = metrics.items()
    if not ve.nested_groups_ok(n, [(size[g], hits[sub][g], hits[sup][g]) for g in groups],
                               totals.get(sub_key), totals.get(sup_key)):
        hits[sup] = dict.fromkeys(groups)
    out = {}
    for g in groups:
        row = {"n": size[g]}
        for m in metrics:
            h = hits[m][g]
            row[m] = {"hits": h, "rate": None if h is None else round(h / size[g], 3)}
        if chain:
            k3, v = hits["AiC3"][g], rows[g]["normAiC"]
            row["normAiC"] = (_r3(v) if k3 is not None and ve.norm_aic_ok(g, size[g], k3, _r3(v))
                              else None)
        out[g] = row
    return out


def build_uw(raw: dict, shown: dict, n: int) -> dict:
    """UW's report tables in the export, each value null unless rule 6 allows it."""
    def anchor(arm, k, reg, met):
        return shown.get((arm, k), {}).get(reg + ve.ANCHOR[met])

    summary, soft = {}, {}
    for (arm, k), cells in raw["summary"].items():
        summary.setdefault(f"p{k}", {})[arm] = {
            reg: {met: dict(zip(("estimate", "ci_lo", "ci_hi"),
                                (None,) * 3 if anchor(arm, k, reg, met) is None
                                else map(_r3, cells[(reg, met)])))
                  for met in mets} for reg, mets in ve.UW_METRICS.items()}
        sh = tuple(map(_r3, raw["soft_hard"][(arm, k)]))
        ok = anchor(arm, k, "SC", "csmf") is not None and all(ve.csmf_ok(v, n) for v in sh)
        soft.setdefault(f"p{k}", {})[arm] = dict(zip(("soft", "hard"), sh if ok else (None, None)))
        csmf = summary[f"p{k}"][arm]["SC"]["csmf"]
        if csmf["estimate"] is not None and not ve.csmf_ok(csmf["estimate"], n):
            summary[f"p{k}"][arm]["SC"]["csmf"] = dict.fromkeys(csmf)
    pairwise = {}
    for k, comps in raw["pairwise"].items():
        for comp, regs in comps.items():
            a, b = ve.COMPARISONS[comp]
            pairwise.setdefault(f"p{k}", {})[comp] = {
                reg: (dict(zip(("diff", "ci_lo", "ci_hi"), map(_r3, regs[reg][:3])), stars=regs[reg][3])
                      if anchor(a, k, reg, "top1") is not None and anchor(b, k, reg, "top1") is not None
                      else {"diff": None, "ci_lo": None, "ci_hi": None, "stars": None})
                for reg in ve.UW_METRICS}
    best = int(ve.BEST[1:])
    tables = {}
    for table, (groups, metrics) in ve.GROUPS.items():
        empty = {"n": 0, **{m: float("nan") for m in metrics}, "normAiC": float("nan")}
        tables[table] = {arm: _group_table({g: rows.get(g, empty) for g in groups}, metrics, n,
                                           shown.get((arm, best), {}), table == "chain_length")
                         for arm, rows in raw[table].items()}  # UW skips empty chain buckets
    return {"n_boot": raw["n_boot"], "seed": raw["seed"], "summary": summary,
            "csmf_soft_hard": soft, "pairwise": pairwise, **tables}


def _big(k):
    return k >= ve.MIN_CELL


def build_doc(hits, pairs, n: int, synthetic: bool, commit: str, raw_uw: dict) -> dict:
    shown = {}
    for key, got in hits.items():  # steps 1 and 2: small counts, then nested differences
        h = {m: (v if ve.allowed_count(v, n) else None) for m, v in got.items()}
        changed = True
        while changed:
            changed = False
            for sub, sup in ve.NESTED:
                if h[sub] is not None and h[sup] is not None and not _big(h[sup] - h[sub]):
                    h[sup], changed = None, True
        shown[key] = h
    phases = {}
    for k in sorted({k for _, k in shown}):
        phases[f"p{k}"] = {arm: {m: {"hits": h, "rate": None if h is None else round(h / n, 3)}
                                 for m, h in shown[(arm, k)].items()}
                           for arm in ARM_OF.values() if (arm, k) in shown}
    families, tested = {}, True
    for fam, comp in ve.FAMILIES.items():  # steps 3 to 5
        cells, exact = {}, {}
        for ph in ve.PRIMARY:
            k = int(ph[1:])
            t = shown.get(("tog", k), {}).get("SC_top1")
            z = shown.get((comp, k), {}).get("SC_top1")
            b, c = pairs.get((fam, k), (0, 0))
            ok = (tested and t is not None and z is not None and b >= ve.MIN_CELL
                  and c >= ve.MIN_CELL and _big(t - b) and _big(n - t - c) and b - c == t - z)
            cells[ph] = None
            if ok:
                exact[ph] = ve.mcnemar_p(b, c)
                cells[ph] = {"b": b, "c": c, "p": round(exact[ph], 3)}
        f = {"status": "not_tested" if not tested else "not_reportable",
             "cells": cells, "holm": None, "reject": None}
        if len(exact) == len(ve.PRIMARY):
            adj = ve.holm(exact)
            f.update(status="reported", holm={k: round(a, 3) for k, a in adj.items()},
                     reject={k: a <= ve.ALPHA for k, a in adj.items()})
        families[fam] = f
        tested = f["status"] == "reported" and all(f["reject"].values())
    return {"schema": ve.SCHEMA, "synthetic": synthetic, "commit": commit, "n": n,
            "phases": phases, "families": families, "uw": build_uw(raw_uw, shown, n)}


def run(champs: Path, uw: Path, preview: bool = False, n_boot: int = ve.UW_NBOOT):
    """Score (or preview) every scored run under champs; return the doc written."""
    commit = os.environ.get("CHAMPS_COMMIT", "")
    if not preview and not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise Refused("CHAMPS_COMMIT must be the 40-hex commit of this repo")
    bp = load_bootstrap(uw)
    ids = test_ids(champs)
    repoint(bp, champs)
    _ids, truth, chain, demo, preds, probs, n_unparse = bp.load_all()
    case = bp.Case(truth, chain, preds, probs)
    hits, pairs = hits_and_pairs(case, list(preds))
    n = len(ids)
    if preview:
        for (arm, k), h in sorted(hits.items(), key=lambda x: x[0][1]):
            if arm == "zeroshot":
                say("preview", phase=k, **{m.lower(): round(v / n, 3) for m, v in h.items()})
        return None
    doc = build_doc(hits, pairs, n, all(i.startswith("SYN-") for i in ids), commit,
                    uw_report(bp, case, demo, n_boot))
    problems = ve.check_doc(doc)
    if problems:
        say("score", problems=len(problems))
        raise Refused("export failed validation; nothing written")
    export = Path(champs) / "export"
    export.mkdir(mode=0o700, exist_ok=True)
    name = "champs_metrics_synthetic.json" if doc["synthetic"] else "champs_metrics.json"
    try:
        fd = os.open(export / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise Refused("the export file already exists; move it out first") from None
    with os.fdopen(fd, "w", encoding="ascii") as fh:
        json.dump(doc, fh, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    say("score", n=n, phases=len(doc["phases"]), written=True)
    for (model, k), count in sorted(n_unparse.items()):
        say("score", phase=k + 1, **{f"unparsed_{ARM_OF[model]}": count})
    return doc


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Score the CHAMPS runs into the one metrics file.")
    ap.add_argument("--preview", action="store_true", help="print zero-shot rates; write nothing")
    a = ap.parse_args(argv)

    def go():
        champs = guard.guard()
        if not os.environ.get("UW_CODE_DIR"):
            raise Refused("UW_CODE_DIR is not set")
        run(champs, Path(os.environ["UW_CODE_DIR"]).resolve(), a.preview)
    guard.entry("preview" if a.preview else "score", go)


if __name__ == "__main__":
    main()
