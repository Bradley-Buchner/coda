"""tog and rerank_no_kg on CODA's ToGBackwardIcd10Agent, from UW's zero-shot runs to
UW-format runs (CODA env). The first opinion is UW's own parse of the zero-shot answer, and
cause names match only as UW's scorer matches them (strip, lower). A case whose zero-shot
top-1 is off the allowed list, whose probabilities are bad or not in UW's list order, or
with a failed final ranking or an error keeps the zero-shot generation verbatim, so no arm's
top-1 gains from cleaning UW's output. (An off-list name at UW rank 2-3 is dropped, which can
free a top-3 slot; top-3 is secondary.) The
ranking prompt adds UW's own task framing and guidance, taken from the system prompt UW
rendered. Records append to runs/arms/<arm>_p<k>/cases.jsonl, so a rerun redoes only failed
and error cases. The only client is LoopbackAdapter.

    python -m champs_eval.arms --arms tog,rerank_no_kg --phases 3,5 [--concurrency 8]
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import shutil
from functools import partial
from pathlib import Path

import pandas as pd

from coda.inference.champs_prompted.base_agent import normalize_scores
from coda.inference.tog.agent import MAX_CITED, ToGBackwardIcd10Agent
from coda.inference.tog.backward import check_findings, format_evidence, read_prompt, walk_back
from coda.llm_api.openai_adapter import OpenAIChatAdapter

from . import guard
from .guard import Refused

CODE_TABLES = (Path(__file__).resolve().parent / "resources" / "paper_to_icd10.tsv",
               guard.REPO / "src/coda/resources/champs/group_to_icd10.tsv")


class LoopbackAdapter(OpenAIChatAdapter):
    """CODA's Chat Completions adapter bound to a loopback vLLM server. It never reads
    OPENAI_* variables or CODA settings, and the OpenAI client never retries."""

    provider = "vllm-loopback"

    def __init__(self, base_url: str, token: str, model: str):
        if not guard.is_loopback(base_url):
            raise Refused("the LLM endpoint must be a loopback address without userinfo")
        if not token:
            raise Refused("CHAMPS_LLM_TOKEN is empty")
        import httpx
        from openai import OpenAI
        limits = httpx.Limits(max_connections=16, max_keepalive_connections=16)
        self.client = OpenAI(base_url=base_url, api_key=token, max_retries=0, http_client=httpx.Client(
            trust_env=False, timeout=900.0, limits=limits))
        self.model, self.base_url = model, base_url

    def _structured_request(self, system_prompt, user_prompt, schema, schema_name, temperature):
        response = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=4096,
            extra_body={"reasoning_effort": "medium"},
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": user_prompt}],
            response_format={"type": "json_schema", "json_schema": {
                "name": schema_name, "schema": schema, "strict": True}})
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise RuntimeError("the answer was cut off at max_tokens")
        return json.loads(choice.message.content)

    @classmethod
    def from_env(cls):
        base_url = os.environ.get("CHAMPS_LLM_BASE_URL")
        if not base_url:
            raise Refused("CHAMPS_LLM_BASE_URL is not set")
        return cls(base_url, os.environ.get("CHAMPS_LLM_TOKEN", ""),
                   os.environ.get("CHAMPS_LLM_MODEL") or "gpt-oss-120b")


def _code_table(path):
    """{lower-cased label: code}; the cause_name/icd10 header is optional."""
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if row and row != ["cause_name", "icd10"]:
                if len(row) != 2:
                    raise Refused("a code table row needs 2 tab-separated columns")
                rows.setdefault(row[0].strip().lower(), row[1].strip())
    return rows


def load_labels(champs: Path, allowed: list) -> dict:
    """{label: code} from input/extra_labels.tsv, then paper_to_icd10.tsv, then CODA's
    group_to_icd10.tsv, case-insensitively. An empty code means no walk, on purpose."""
    extra = Path(champs) / "input" / "extra_labels.tsv"
    tables = [_code_table(p) for p in ((extra,) if extra.is_file() else ()) + CODE_TABLES]
    codes = {}
    for label in allowed:
        found = [t[label.lower()] for t in tables if label.lower() in t]
        if not found:
            raise Refused("an allowed label has no code row; add it to input/extra_labels.tsv")
        codes[label] = found[0]
    return codes


class PaperLabelMixin:
    """Causes keyed by label, so Other and Undetermined (both R99) stay apart; labels
    sharing a code share one walk, and a label without a code gets none."""

    def _match_cause(self, cause_name):
        """UW's scorer rule (bootstrap_paper.norm: strip, lower), not CODA's fuzzy match,
        so no arm output is corrected in a way UW's zero-shot output is not."""
        return self._causes_by_lower.get(str(cause_name or "").strip().lower())

    def _cause(self, name, score):
        return {"name": name, "identifiers": {"icd10": self.cause_codes[name]}, "score": float(score)}

    def _parse_response(self, response):
        causes = {}
        for entry in response.get("top_causes", []):
            name = self._match_cause(entry.get("cause_name", ""))
            if name is not None:
                causes["champs:" + name] = self._cause(name, entry.get("probability", 0.0))
        return {"causes": normalize_scores(causes), "reasoning": response.get("reasoning", ""),
                "questions": response.get("questions", [])}

    def build_first_opinion(self, pairs):
        """UW-parsed pairs mapped onto the allowed list up to case; off-list names drop."""
        causes = {}
        for name, score in pairs:
            label = self._match_cause(name)
            if label is not None:
                causes.setdefault("champs:" + label, self._cause(label, score))
        return {"causes": causes, "reasoning": "", "questions": []}

    async def rerank(self, chunk_id, first_opinion, case_input):
        call, walks, candidates = partial(self.call_step, chunk_id), {}, []
        for cause in first_opinion["causes"].values():
            name, code = cause["name"], cause["identifiers"]["icd10"]
            if code and code not in walks:
                walks[code] = await walk_back(self.graph, call, case_input, name, code)
            candidates.append({"cause": name, "code": code, "score": cause["score"],
                               "same_as": self.graph.same_as(code) if code else "",
                               "triples": list(walks.get(code, []))})
        checked = await check_findings(self.graph, call, case_input, [c["code"] for c in candidates])
        for candidate, findings in zip(candidates, checked):
            candidate["findings"] = findings
        return await self.rank(chunk_id, first_opinion, case_input, candidates)

    def evidence_block(self, first_opinion, candidates, evidence, kg=True):
        """With kg=False (rerank_no_kg), only each candidate's header line, so the
        control is shown no evidence rather than told the KG has none."""
        if kg:
            return super().evidence_block(first_opinion, candidates, evidence)
        return "## CANDIDATES\n" + "\n\n".join(
            format_evidence(c, False).splitlines()[0] for c in candidates)

    async def rank(self, chunk_id, first_opinion, case_input, candidates, **kwargs):
        """CODA's rank on a copy summing to 1, as apply_updates assumes; a failed
        ranking keeps the raw first opinion."""
        causes = first_opinion["causes"]
        total = sum(c["score"] for c in causes.values())
        if total <= 0 or math.isclose(total, 1.0, abs_tol=1e-9):
            return await super().rank(chunk_id, first_opinion, case_input, candidates, **kwargs)
        working = {**first_opinion, "causes": {
            k: {**c, "score": c["score"] / total} for k, c in causes.items()}}
        scaled = [{**c, "score": c["score"] / total} for c in candidates]
        result = await super().rank(chunk_id, working, case_input, scaled, **kwargs)
        return {**result, "causes": causes} if result["causes"] is working["causes"] else result


def uw_framing(system_prompt: str) -> tuple:
    """UW's ## TASK section, its Step 2 line and its ## GUIDANCE section, verbatim from the
    system prompt UW rendered for the zero-shot (configs/pipeline.yaml:632-667). Its other
    steps fix UW's output format, which the ranking schema replaces."""
    head, sep, rest = system_prompt.partition("## STEPS")
    _, guide_sep, guidance = rest.partition("## GUIDANCE")
    step2 = [line.strip() for line in rest.splitlines() if line.strip().startswith("Step 2:")]
    if not head.lstrip().startswith("## TASK") or not sep or not guide_sep or len(step2) != 1:
        raise Refused("UW's system prompt lacks its TASK, STEPS, Step 2 or GUIDANCE part")
    return head.strip(), step2[0], "## GUIDANCE" + guidance.rstrip()


def tog_class(allowed: list, codes: dict, system_prompt: str) -> type:
    """The agent with the paper's labels and codes and a ranking prompt of UW's framing,
    CODA's final ranking instructions and UW's guidance, as class attributes, which
    create_session_agent keeps."""
    task, step2, guidance = uw_framing(system_prompt)
    prompt = read_prompt("final_ranking.txt").format(allowed_causes=", ".join(allowed),
                                                     max_cited=MAX_CITED)
    return type("PaperToGBackwardIcd10Agent", (PaperLabelMixin, ToGBackwardIcd10Agent), {
        "allowed_causes": list(allowed), "cause_codes": dict(codes), "__module__": __name__,
        "ranking_prompt": f"{task}\n{step2}\n\n{prompt}\n\n{guidance}"})


# first_opinion_pairs mirrors the top_causes parse in bootstrap_paper.load_all of UW's
# CHAMPS COD benchmark (commit 1edb583), which carries this notice:
#
# MIT License
#
# Copyright (c) 2025-2026 University of Washington
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
def norm(s):
    return None if (s is None or pd.isna(s)) else str(s).strip().lower()


def first_opinion_pairs(generation: str) -> list:
    """bootstrap_paper.py:84-85 (norm) and 138-154 (load_all's per-case parse), verbatim but
    for the return: the (name, probability) pairs load_all scores, names normalised."""
    try:
        tc = json.loads(generation)["top_causes"]
        names = [norm(x["cause_name"]) for x in tc]
        pr = [x.get("probability") for x in tc]
    except Exception:
        names, pr = [], []
    seen, pd_ = [], {}
    for nme, pv in zip(names, pr):
        if nme is not None and nme not in seen:
            seen.append(nme)
            try:
                pd_[nme] = float(pv)
            except (TypeError, ValueError):
                pd_[nme] = 0.0
    return [(c, pd_[c]) for c in seen[:3]]


def no_kg(first_opinion) -> list:
    return [{"cause": c["name"], "code": c["identifiers"]["icd10"], "score": c["score"],
             "same_as": "", "triples": [], "findings": []} for c in first_opinion["causes"].values()]


def failed_ranking(agent, trace) -> bool:
    """The final ranking failed (response None) or named no allowed cause. A failed walk
    step or finding check only thins the evidence, as CODA intends; see degraded()."""
    return any(e["step"] == "final_ranking" and (e.get("response") is None or not any(
        agent._match_cause(c.get("cause_name", "")) for c in e["response"].get("top_causes", [])))
        for e in trace)


def degraded(rec) -> bool:
    return any(e.get("response") is None and e["step"] != "final_ranking" for e in rec["trace"])


def generation(causes: dict) -> str:
    return json.dumps({"top_causes": [{"cause_name": c["name"], "probability": c["score"]}
                                      for c in causes.values()][:3]})


async def run_case(parent, arm: str, row: dict) -> dict:
    session = parent.create_session_agent()
    session.trace = []
    rec = {"champs_deid": row["champs_deid"], "generation": row["generation"],
           "fallback": None, "no_walk": 0, "trace": session.trace}
    try:
        pairs = first_opinion_pairs(row["generation"])
        fo = session.build_first_opinion(pairs)
        if not fo["causes"]:
            rec["fallback"] = "no_on_list_name"
        elif session._match_cause(pairs[0][0]) is None:  # UW scores this top-1 wrong
            rec["fallback"], fo["causes"] = "offlist_top1", {}
        elif not all(math.isfinite(c["score"]) and c["score"] >= 0 for c in fo["causes"].values()):
            rec["fallback"], fo["causes"] = "bad_probability", {}
        elif any(a["score"] < b["score"] for a, b in zip(list(fo["causes"].values()),
                                                         list(fo["causes"].values())[1:])):
            # UW ranks by list order; CODA's ranking sorts by probability, which alone
            # would change the top-1 UW scores
            rec["fallback"], fo["causes"] = "unordered_probability", {}
        elif arm == "tog":
            rec["no_walk"] = sum(not c["identifiers"]["icd10"] or session.graph.resolve(
                c["identifiers"]["icd10"]) is None for c in fo["causes"].values())
            result = await session.rerank(row["champs_deid"], fo, row["prompt"])
        else:
            result = await session.rank(row["champs_deid"], fo, row["prompt"], no_kg(fo), kg=False)
        if fo["causes"]:
            if failed_ranking(session, session.trace):
                rec["fallback"] = "failed"
            else:
                rec["generation"] = generation(result["causes"])
    except Exception as e:  # noqa: BLE001 - any failure keeps the zero-shot answer
        rec["fallback"] = f"error:{type(e).__name__}"
    return rec


def _zeroshot(champs: Path, phase: int) -> Path:
    runs = sorted((Path(champs) / "runs" / "scored" / f"zeroshot_p{phase}").glob("run_*"))
    if len(runs) != 1:
        raise Refused("each phase needs exactly one zero-shot run")
    return runs[0]


def _read(path: Path) -> list:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def _allowed(zs: Path) -> dict:
    """{"allowed": [...], "system_prompt": "..."} recorded by uw_run.merge."""
    return json.loads((zs / "allowed.json").read_text(encoding="utf-8"))


def _retry(rec) -> bool:
    return rec is None or rec["fallback"] == "failed" or str(rec["fallback"]).startswith("error:")


async def run_arm_phase(parent, champs: Path, arm: str, phase: int) -> int:
    scored, zs = Path(champs) / "runs" / "scored" / f"{arm}_p{phase}", _zeroshot(champs, phase)
    digest = hashlib.sha256((zs / "predictions.jsonl").read_bytes()).hexdigest()
    stale = Refused("arm outputs exist from another zero-shot run; delete this arm's "
                    "runs/arms and runs/scored folders for the phase")
    if (scored / "run_1").exists():
        if _read(scored / "run_1" / "metrics_log.jsonl")[0].get("zeroshot") != digest:
            raise stale
        guard.say(arm, phase=phase, skipped=True)
        return 0
    if _allowed(zs)["allowed"] != parent.allowed_causes:
        raise Refused("the allowed list differs across zero-shot runs")
    rows, log = _read(zs / "predictions.jsonl"), _read(zs / "metrics_log.jsonl")[0]
    cases = Path(champs) / "runs" / "arms" / f"{arm}_p{phase}" / "cases.jsonl"
    cases.parent.mkdir(parents=True, exist_ok=True)
    last = {r["champs_deid"]: r for r in (_read(cases) if cases.exists() else [])}
    if any(r.get("zeroshot") != digest for r in last.values()):
        raise stale
    with open(cases, "a", encoding="utf-8") as out:
        async def one(row):
            rec = {**await run_case(parent, arm, row), "zeroshot": digest}
            out.write(json.dumps(rec, default=str) + "\n")
            out.flush()
            last[rec["champs_deid"]] = rec

        await asyncio.gather(*(one(r) for r in rows if _retry(last.get(r["champs_deid"]))))
    n, ids = len(rows), [r["champs_deid"] for r in rows]
    counts = {"n": n, "failed": sum(_retry(last.get(i)) for i in ids),
              "fallback": sum(last[i]["fallback"] is not None for i in ids if i in last)}
    if counts["failed"] > 0.05 * n or any(i not in last for i in ids):
        guard.say(arm, phase=phase, **counts, written=False)
        return 1
    part = scored / ".part_run_1"  # outside score's run_* glob until the rename
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    (part / "metrics_log.jsonl").write_text(json.dumps({
        "model": f"coda/{arm}", "inputs_included": log["inputs_included"], "split": "test",
        "num_cases": n, "zeroshot": digest}) + "\n", encoding="utf-8")
    (part / "predictions.jsonl").write_text("".join(json.dumps(
        {"champs_deid": i, "generation": last[i]["generation"]}) + "\n" for i in ids), encoding="utf-8")
    os.rename(part, scored / "run_1")
    guard.say(arm, phase=phase, **counts,
              offlist_top1=sum(last[i]["fallback"] == "offlist_top1" for i in ids),
              no_walk=sum(last[i]["no_walk"] for i in ids),
              degraded=sum(degraded(last[i]) for i in ids), written=True)
    return 0


async def run(champs: Path, client, graph, arms: list, phases: list, concurrency: int = 8) -> int:
    """Every arm and phase in one event loop (the semaphore binds to it); the max status."""
    if not set(arms) <= set(guard.ARMS) or not set(phases) <= set(guard.PHASES):
        raise Refused("unknown arm or phase")
    uw = _allowed(_zeroshot(champs, min(phases)))
    allowed = uw["allowed"]
    parent = tog_class(allowed, load_labels(champs, allowed), uw["system_prompt"])(
        client, graph=graph, llm_semaphore=asyncio.Semaphore(concurrency))
    status = 0
    for arm in arms:
        for phase in phases:
            status = max(status, await run_arm_phase(parent, champs, arm, phase))
    return status


def main(argv=None):
    ap = argparse.ArgumentParser(prog="champs_eval.arms")
    ap.add_argument("--arms", default=",".join(guard.ARMS))
    ap.add_argument("--phases", default="3,5")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args(argv)

    def go():
        champs = guard.guard()
        from coda.kg.graph import KGView
        status = asyncio.run(run(champs, LoopbackAdapter.from_env(), KGView(), args.arms.split(","),
                                 [int(p) for p in args.phases.split(",")], args.concurrency))
        if status:
            raise SystemExit(status)

    guard.entry("arms", go)


if __name__ == "__main__":
    main()
