"""Compare mapu with the locally installed vegan.

    python tools/parity.py report [ID_SUBSTRING]   # live comparison against R
    python tools/parity.py freeze [ID_SUBSTRING]   # refresh pytest fixtures

``freeze`` with a filter only updates the matching cases.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.parity.cases import (  # noqa: E402
    CASES,
    R_SETUP,
    Case,
    evaluate,
    namespace,
    reference,
)

MAX_JOBS = 4
FIXTURE = ROOT / "tests" / "fixtures" / "vegan_reference.json"


def run_r(cases: list[Case]) -> dict:
    """Evaluate the R side of every case, sharing them among R processes."""
    jobs = min(MAX_JOBS, len(cases))
    # Interleaved, because slow cases are next to each other
    with ThreadPoolExecutor(jobs) as pool:
        parts = list(pool.map(_run_r, [cases[i::jobs] for i in range(jobs)]))
    values = {k: v for part in parts for k, v in part["values"].items()}
    return {"meta": parts[0]["meta"], "values": values}


def _run_r(cases: list[Case]) -> dict:
    """Evaluate cases in one R process; errors are reported per case."""
    calls = "\n".join(
        f"out[[{json.dumps(c.id)}]] <- tryCatch(flat({c.r}), "
        "error = function(e) list(error = conditionMessage(e)))"
        for c in cases
    )
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "out.json"
        script = Path(tmp) / "run.R"
        script.write_text(
            f"{R_SETUP}\nout <- list()\n{calls}\n"
            "meta <- list(vegan = as.character(packageVersion('vegan')),"
            " R = as.character(getRversion()))\n"
            "jsonlite::write_json(list(meta = meta, values = out),"
            f" {json.dumps(str(result))}, digits = NA, auto_unbox = FALSE,"
            " na = 'string')\n"
        )
        proc = subprocess.run(
            ["Rscript", "--vanilla", str(script)], capture_output=True, text=True
        )
        if proc.returncode:
            raise SystemExit(f"Rscript failed:\n{proc.stderr}")
        return json.loads(result.read_text())


def r_error(value: object) -> str | None:
    return value["error"][0] if isinstance(value, dict) else None


def report(cases: list[Case]) -> int:
    frozen = run_r(cases)
    ns = namespace()
    print(f"vegan {frozen['meta']['vegan'][0]}, R {frozen['meta']['R'][0]}\n")
    unexpected = 0
    for case in cases:
        value = frozen["values"][case.id]
        if r_error(value):
            status, detail = "R-ERROR", r_error(value)
        else:
            try:
                got = evaluate(case, ns)
                want = reference(value)
                if got.shape != want.shape:
                    status, detail = "SHAPE", f"mapu {got.shape}, vegan {want.shape}"
                else:
                    ok = np.allclose(got, want, case.rtol, case.atol, equal_nan=True)
                    err = np.nanmax(np.abs(got - want))
                    status, detail = "ok" if ok else "DIFF", f"max|d|={err:.2e}"
            except Exception as exc:  # the report must survive any failure
                status, detail = "ERROR", f"{type(exc).__name__}: {exc}"
        expected = (status == "ok") != bool(case.known_issue)
        unexpected += not expected
        flag = " " if expected else "!"
        print(f"{flag} {status:<8}{case.id:<30}{str(detail)[:90]}")
    print(f"\n{len(cases)} cases, {unexpected} unexpected (!)")
    return int(unexpected > 0)


def freeze(cases: list[Case]) -> int:
    fresh = run_r(cases)
    failed = {k: r_error(v) for k, v in fresh["values"].items() if r_error(v)}
    if failed:
        raise SystemExit(f"R errors, nothing written: {failed}")
    values = {}
    if FIXTURE.exists() and len(cases) < len(CASES):
        old = json.loads(FIXTURE.read_text())
        if old["meta"] != fresh["meta"]:
            raise SystemExit("vegan/R version changed: freeze all cases, unfiltered")
        values = old["values"]
    values.update(fresh["values"])
    known = {c.id for c in CASES}
    values = {k: values[k] for k in sorted(values) if k in known}
    lines = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in values.items())
    meta = json.dumps(fresh["meta"])
    FIXTURE.write_text(f'{{"meta": {meta},\n "values": {{\n{lines}\n }}}}\n')
    print(f"froze {len(cases)} case(s) into {FIXTURE.relative_to(ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["report", "freeze"])
    parser.add_argument("filter", nargs="?", default="")
    args = parser.parse_args()
    cases = [c for c in CASES if args.filter in c.id]
    if not cases:
        parser.error(f"no case matches {args.filter!r}")
    return {"report": report, "freeze": freeze}[args.command](cases)


if __name__ == "__main__":
    raise SystemExit(main())
