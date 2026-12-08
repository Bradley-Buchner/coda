"""Safeguards for the CHAMPS jobs.

Importable from the UW env, the CODA env and the tests (Python 3.8+).
`python -m champs_eval.guard` is the preflight check.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import stat
import sys
import time
import traceback
import urllib.parse
from pathlib import Path
from typing import Callable, NoReturn


class Refused(Exception):
    """A guard refused to run. The message is a literal and never holds data."""


REPO = Path(__file__).resolve().parents[2]
N_TEST = 252
MIN_SYNTHETIC_TEST = 10  # a synthetic dry run (all IDs SYN-) may use a smaller test split


def test_size_ok(ids) -> bool:
    """Real test splits have exactly N_TEST unique IDs; synthetic ones at least 10."""
    ids = [str(i) for i in ids]
    if len(set(ids)) != len(ids):
        return False
    if ids and all(i.startswith("SYN-") for i in ids):
        return len(ids) >= MIN_SYNTHETIC_TEST
    return len(ids) == N_TEST
MODEL_NAME = "openai/gpt-oss-120b"
WEIGHTS_REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
HARMONY_DATE = (2026, 7, 26)
ARMS = ("tog", "rerank_no_kg")
PHASES = {1: ("structured_va",),
          2: ("structured_va", "demographics"),
          3: ("structured_va", "narrative", "demographics"),
          4: ("structured_va", "narrative", "demographics", "mits"),
          5: ("structured_va", "narrative", "demographics", "mits", "clinical_abstraction")}
HOSTED_PREFIXES = ("ANTHROPIC_", "OPENAI_", "AZURE_OPENAI_", "GEMINI_", "LANGCHAIN_",
                   "LANGSMITH_", "WANDB_", "CLAUDE_", "MISTRAL_", "GROQ_", "OPENROUTER_",
                   "COHERE_", "TOGETHER_")
HOSTED_NAMES = ("GOOGLE_API_KEY", "CLAUDECODE")
OFFLINE = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def inside(path, root) -> bool:
    real, base = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath([real, base]) == base
    except ValueError:
        return False


def champs_dir() -> Path:
    raw = os.environ.get("CHAMPS_DIR")
    if not raw:
        raise Refused("CHAMPS_DIR is not set")
    try:
        st = os.lstat(raw)
    except OSError:
        raise Refused("CHAMPS_DIR does not exist") from None
    for failed, why in ((not stat.S_ISDIR(st.st_mode), "CHAMPS_DIR is a symlink or not a directory"),
                        (st.st_uid != os.geteuid(), "CHAMPS_DIR is not owned by this user"),
                        (stat.S_IMODE(st.st_mode) != 0o700, "CHAMPS_DIR is not mode 700")):
        if failed:
            raise Refused(why)
    if inside(raw, REPO) or inside(REPO, raw):
        raise Refused("CHAMPS_DIR and the repo must not contain each other")
    return Path(os.path.realpath(raw))


def check_env() -> None:
    for name in os.environ:
        if name.startswith(HOSTED_PREFIXES) or name in HOSTED_NAMES:
            raise Refused("a hosted-model variable is set (see guard.HOSTED_PREFIXES "
                          "and guard.HOSTED_NAMES)")
    if any(os.environ.get(name) != "1" for name in OFFLINE):
        raise Refused("HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE must both be 1")
    os.umask(0o077)


def check_fds() -> None:
    try:
        os.fstat(3)
    except OSError:
        raise Refused("fd 3 (the console) is not open") from None
    for fd in (1, 2):
        try:
            fifo = stat.S_ISFIFO(os.fstat(fd).st_mode)
        except OSError:
            fifo = False
        if not fifo:
            raise Refused("stdout and stderr must be pipes to the private-log tagger")


def guard() -> Path:
    check_env()
    check_fds()
    return champs_dir()


def is_loopback(url: str) -> bool:
    try:
        parts = urllib.parse.urlsplit(url)
        if (parts.scheme not in ("http", "https") or "@" in parts.netloc
                or parts.username or parts.password or not parts.hostname):
            return False
        if parts.hostname == "localhost":
            return True
        ip = ipaddress.ip_address(parts.hostname)
        return ip in ipaddress.ip_network("127.0.0.0/8") or ip == ipaddress.ip_address("::1")
    except ValueError:
        return False


def _emit(stage: str, text: str) -> None:
    if not re.fullmatch(r"[a-z_]{1,32}", stage):
        raise ValueError("stage names are 1-32 of a-z and _")
    line = f"[champs] {time.strftime('%H:%M:%S')} {stage}: {text}"
    line = line.replace("\r", " ").replace("\n", " ") + "\n"
    os.write(int(os.environ.get("CHAMPS_CONSOLE_FD", "3")), line.encode("ascii", "replace"))


def say(stage: str, **fields: int | float | bool) -> None:
    parts = []
    for key, value in fields.items():
        if not re.fullmatch(r"[a-z0-9_]{1,32}", key):
            raise ValueError("field names are 1-32 of a-z, 0-9 and _")
        if type(value) is bool:
            parts.append(f"{key}={'yes' if value else 'no'}")
        elif type(value) is int:
            parts.append(f"{key}={value}")
        elif type(value) is float:
            parts.append(f"{key}={value:.3f}")
        else:
            raise TypeError("say() takes only int, float and bool values")
    _emit(stage, " ".join(parts))


def entry(stage: str, main: Callable[[], object]) -> NoReturn:
    """Run main(); the console gets a timing line, a refusal literal or
    'ERROR Type at file:line'. Tracebacks go to stderr, which is private."""
    start = time.monotonic()
    try:
        main()
    except (SystemExit, KeyboardInterrupt):
        raise
    except BaseException as exc:  # noqa: BLE001 - every failure must reach the console
        if isinstance(exc, Refused):
            text = f"REFUSED {exc}"
        else:
            traceback.print_exc()
            tb = exc.__traceback__
            while tb.tb_next is not None:
                tb = tb.tb_next
            where = f"{os.path.basename(tb.tb_frame.f_code.co_filename)}:{tb.tb_lineno}"
            text = f"ERROR {type(exc).__name__} at {where}"
        try:
            _emit(stage, text)
        except OSError:  # no console; stderr (private) gets the traceback
            traceback.print_exc()
        sys.exit(1)
    say(stage, seconds=time.monotonic() - start)
    sys.exit(0)


def write_json_atomic(path: Path, obj) -> None:
    path = Path(path)
    part = path.with_name(path.name + ".part")
    with open(part, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, path)


if __name__ == "__main__":
    entry("preflight", lambda: (guard(), say("preflight", ok=True)))
