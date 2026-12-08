"""Run UW's unmodified run_pipeline.main() for one zero-shot shard or the merge (UW env):
`python -m champs_eval.uw_run shard --phase K --shard S --num-shards N | merge --phase K --num-shards N`.
Shards go to runs/shards/p<k>/s<s>/run_*, the merge to runs/scored/zeroshot_p<k>/run_* plus
allowed.json (UW's allowed causes and its rendered system prompt, for the arms). The argv is
UW's documented command (LLM-analysis/README.md:61-69) plus --config, whose YAML changes only
what UW's CLI cannot: the data root, the output folder and the weights revision. Module level
imports only guard and the stdlib; yaml and UW load lazily."""
from __future__ import annotations

import argparse
import datetime
import functools
import importlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

from . import guard
from .guard import MODEL_NAME, PHASES, Refused, inside, say, test_size_ok

CONFIG = Path("LLM-analysis/configs/pipeline.yaml")


def check_uw_tree(uw: Path) -> None:
    if (Path(uw) / "LLM-analysis/.env").exists():
        raise Refused("UW_CODE_DIR holds LLM-analysis/.env, which run_pipeline would load")
    for _, dirs, files in os.walk(uw):
        if ".git" in dirs or ".git" in files:
            raise Refused("UW_CODE_DIR holds a .git")
        if any("split" in name.lower() for name in files):
            raise Refused("UW_CODE_DIR holds a file whose name contains 'split'")


def job_yaml(uw: Path, phase: int, out_dir: Path, data_root: Path, tmp_dir: Path) -> Path:
    import yaml
    raw = yaml.safe_load((Path(uw) / CONFIG).read_text(encoding="utf-8"))
    model = raw.get("model") or {}
    if model.get("provider", "local") != "local" or any(
            model.get(k) for k in ("api_base", "api_key", "multi_agent")):
        raise Refused("UW's pipeline.yaml must use the local provider, no API and no multi_agent")
    # Everything else comes from UW's CLI flags (argv_for), as in UW's README. The
    # revision is needed offline: setup.sh downloads by commit hash, so no refs/main exists.
    raw["data"]["root_dir"] = str(data_root)
    raw["evaluation"] = {**(raw.get("evaluation") or {}), "output_dir": str(out_dir)}
    raw["model"] = {**model, "revision": guard.WEIGHTS_REVISION}
    Path(tmp_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(dir=tmp_dir, prefix=f"job_p{phase}_", suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(yaml.safe_dump(raw, sort_keys=False))
    return Path(path)


def argv_for(phase: int, config: Path, shard: int | None = None, num_shards: int | None = None,
             merge_dirs: list | None = None) -> list:
    """UW's README.md:62-64 (shard) and 67-69 (merge), plus --config."""
    sections = ",".join(PHASES[phase])
    if merge_dirs is not None:
        return ["--config", str(config), "--split", "test", "--model-name", MODEL_NAME,
                "--label-schema", "group", "--include-sections", sections,
                "--merge-shards", ",".join(str(d) for d in merge_dirs)]
    return ["--config", str(config), "--split", "test", "--model-name", MODEL_NAME,
            "--num-models", "1", "--label-schema", "group", "--include-sections", sections,
            "--num-shards", str(num_shards), "--shard-id", str(shard)]


def load_run_pipeline(uw: Path):
    src = str(Path(uw) / "LLM-analysis/src")
    if src not in sys.path:
        sys.path.insert(0, src)
    rp = importlib.import_module("run_pipeline")
    if not inside(rp.__file__, uw):
        raise Refused("run_pipeline was not imported from UW_CODE_DIR")
    return rp


def capture(rp, sink: dict) -> None:
    """Wrap two UW methods on their classes: build_splits refuses a test split
    that is not 252 cases (synthetic: at least 10); prepare_system_prompt records the allowed causes and the
    system prompt UW renders from them, which the arms reuse."""
    builder, prompts = rp.CHAMPSDatasetBuilder, rp.PromptBuilder
    split0 = getattr(builder.build_splits, "__wrapped__", builder.build_splits)
    prompt0 = getattr(prompts.prepare_system_prompt, "__wrapped__", prompts.prepare_system_prompt)

    @functools.wraps(split0)
    def build_splits(self, *args, **kwargs):
        result = split0(self, *args, **kwargs)
        if not test_size_ok(result["test"][self.config.id_column]):
            raise Refused("UW's test split does not have 252 cases (synthetic: at least 10)")
        return result

    @functools.wraps(prompt0)
    def prepare_system_prompt(self):
        sink["allowed"] = list(self.allowed_causes)
        sink["system_prompt"] = prompt0(self)
        return sink["system_prompt"]

    builder.build_splits, prompts.prepare_system_prompt = build_splits, prepare_system_prompt


def freeze_harmony_date() -> None:
    """Render gpt-oss's 'Current date' line as on UW's released runs: UW's
    requirements-freeze.txt:2 names "the 2026-07-26 runs". UW did not freeze it,
    so its prompts carried the day each shard ran; this pins that day."""
    import transformers.utils.chat_template_utils as m
    if not hasattr(m, "datetime"):
        raise Refused("transformers' chat_template_utils has no datetime to freeze")

    class Frozen(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(*guard.HARMONY_DATE)
    m.datetime = Frozen


def _rows(run: Path) -> int:
    return len((run / "predictions.jsonl").read_bytes().splitlines())


def _run_uw(champs: Path, uw: Path, phase: int, out: Path, **argv_kw):
    """Run UW main() once into ``out``; return its one new run_* and the sink."""
    check_uw_tree(uw)
    data_root = Path(champs) / "input" / "release"
    if not inside(data_root.resolve().parent.parent / "outputs", champs):
        raise Refused("UW's data_root/../../outputs is outside CHAMPS_DIR")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg = job_yaml(uw, phase, out, data_root, Path(champs) / "tmp")
    rp, sink, before = load_run_pipeline(uw), {}, set(out.glob("run_*"))
    capture(rp, sink)
    old, sys.argv = sys.argv, ["run_pipeline.py", *argv_for(phase, cfg, **argv_kw)]
    try:
        rp.main()
    finally:
        sys.argv = old
    new = [p for p in out.glob("run_*") if p not in before]
    if len(new) != 1 or not (new[0] / "predictions.jsonl").is_file():
        raise Refused("UW did not write exactly one finished run")
    return new[0], sink


def shard(champs: Path, uw: Path, phase: int, s: int, n: int) -> Path:
    out = Path(champs) / "runs" / "shards" / f"p{phase}" / f"s{s}"
    done = sorted(p for p in out.glob("run_*") if (p / "predictions.jsonl").is_file())
    if done:
        say("zeroshot", phase=phase, shard=s, skipped=True)
        return done[0]
    for stale in out.glob("run_*"):  # an unfinished attempt: retry from scratch
        shutil.rmtree(stale)
    freeze_harmony_date()
    run, _ = _run_uw(champs, uw, phase, out, shard=s, num_shards=n)
    say("zeroshot", phase=phase, shard=s, cases=_rows(run))
    return run


def merge(champs: Path, uw: Path, phase: int, n: int) -> Path:
    dest = Path(champs) / "runs" / "scored" / f"zeroshot_p{phase}"
    for old in dest.glob("run_*"):  # finished once allowed.json is written; else retry
        if (old / "allowed.json").is_file():
            raise Refused("this zero-shot phase already has a merged run")
        shutil.rmtree(old)
    runs = sorted((Path(champs) / "runs" / "shards" / f"p{phase}").glob("s*/run_*"))
    if (len(runs) != n or {p.parent.name for p in runs} != {f"s{i}" for i in range(n)}
            or not all((p / "predictions.jsonl").is_file() for p in runs)):
        raise Refused("merge needs exactly one finished run per shard")
    run, sink = _run_uw(champs, uw, phase, dest, merge_dirs=runs)
    guard.write_json_atomic(run / "allowed.json", {"allowed": sink["allowed"],
                                                   "system_prompt": sink["system_prompt"]})
    say("merge", phase=phase, cases=_rows(run))
    return run


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="UW zero-shot: one shard or the merge.")
    ap.add_argument("stage", choices=("shard", "merge"))
    ap.add_argument("--phase", type=int, choices=sorted(PHASES), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, required=True)
    a = ap.parse_args(argv)

    def run():
        champs = guard.guard()
        if not os.environ.get("UW_CODE_DIR"):
            raise Refused("UW_CODE_DIR is not set")
        uw = Path(os.environ["UW_CODE_DIR"]).resolve()
        if a.stage == "merge":
            return merge(champs, uw, a.phase, a.num_shards)
        return shard(champs, uw, a.phase, a.shard, a.num_shards)  # UW checks the shard range
    guard.entry("zeroshot" if a.stage == "shard" else "merge", run)


if __name__ == "__main__":
    main()
