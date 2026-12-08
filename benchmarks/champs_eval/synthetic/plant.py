"""Placeholder runs for the dry run's CPU score check (UW env, synthetic data only):
`python -m champs_eval.synthetic.plant --phases 3,5`.

UW's bootstrap_paper.py needs exactly 252 test cases, so the quick GPU dry run (50 cases)
cannot reach score. On a 252-case synthetic release this writes zero-shot runs for P1-P5
and arm runs for the given phases, in the files uw_run.merge and arms write, so score, the
validator and promote run on Explorer without a GPU. The test IDs come from UW's own split.
Refuses unless every test ID is SYN- and no scored run exists yet."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from .. import guard
from ..guard import MODEL_NAME, N_TEST, PHASES, Refused, say
from ..uw_run import CONFIG, load_run_pipeline
from .make_synthetic import FILES

WRONG = "Not a cause"  # in no case's chain, so a wrong answer misses every metric
CORRECT = {"zeroshot": set(range(100)),  # deterministic, so the dry run's counts are known
           "tog": set(range(5, 130)),
           "rerank_no_kg": set(range(50, 150))}


def uw_test_ids(uw: Path, release: Path) -> list:
    import yaml
    rp = load_run_pipeline(uw)
    raw = yaml.safe_load((Path(uw) / CONFIG).read_text(encoding="utf-8"))
    raw["data"].update(root_dir=str(release), label_schema="group")
    cfg = rp.PipelineConfig.from_dict(raw).data
    return [str(i) for i in rp.CHAMPSDatasetBuilder(cfg).build_splits()["test"][cfg.id_column]]


def _write_run(folder: Path, log: dict, rows: list) -> Path:
    run = folder / "run_1"
    run.mkdir(mode=0o700, parents=True)
    (run / "metrics_log.jsonl").write_text(json.dumps(log) + "\n", encoding="utf-8")
    (run / "predictions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return run


def plant(champs: Path, uw: Path, arm_phases: list) -> None:
    release = Path(champs) / "input" / "release"
    ids = uw_test_ids(uw, release)
    if len(ids) != N_TEST or not all(i.startswith("SYN-") for i in ids):
        raise Refused("plant needs a 252-case synthetic release (make_synthetic.py default)")
    scored = Path(champs) / "runs" / "scored"
    if scored.exists() and any(scored.iterdir()):
        raise Refused("runs/scored is not empty; plant only into a fresh CHAMPS_DIR")
    with open(release / FILES["decode"], newline="", encoding="utf-8") as fh:
        truth = {r["champs_deid"]: r["UC_champs_group_desc"] for r in csv.DictReader(fh)}

    def rows(model):
        return [{"champs_deid": cid, "prompt": "", "generation": json.dumps({"top_causes": [
            {"cause_name": truth[cid] if i in CORRECT[model] else WRONG, "probability": 0.9}]})}
            for i, cid in enumerate(ids)]

    for k in sorted(PHASES):
        inputs = ", ".join(PHASES[k])
        zs = _write_run(scored / f"zeroshot_p{k}", {"model": MODEL_NAME, "split": "test",
                        "num_cases": N_TEST, "inputs_included": inputs}, rows("zeroshot"))
        if k not in arm_phases:
            continue
        digest = hashlib.sha256((zs / "predictions.jsonl").read_bytes()).hexdigest()
        for arm in guard.ARMS:
            _write_run(scored / f"{arm}_p{k}", {"model": f"coda/{arm}", "split": "test",
                       "num_cases": N_TEST, "inputs_included": inputs, "zeroshot": digest},
                       rows(arm))
    say("plant", cases=N_TEST, phases=len(PHASES), arm_phases=len(arm_phases))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Placeholder runs for the CPU score check.")
    ap.add_argument("--phases", default="3,5", help="arm phases, as ARM_PHASES")
    a = ap.parse_args(argv)

    def run():
        champs = guard.guard()
        if not os.environ.get("UW_CODE_DIR"):
            raise Refused("UW_CODE_DIR is not set")
        phases = [int(p) for p in a.phases.split(",")]
        if not phases or any(p not in PHASES for p in phases):
            raise Refused("--phases must list phases 1-5")
        plant(champs, Path(os.environ["UW_CODE_DIR"]).resolve(), phases)
    guard.entry("plant", run)


if __name__ == "__main__":
    main()
