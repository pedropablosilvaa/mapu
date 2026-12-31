"""Generate the lookup tables agents grep instead of reading source files.

    python tools/build_index.py           # rewrite .agents/map/*.tsv
    python tools/build_index.py --check   # exit 1 if they are stale

Needs the vegan sources in ``../vegan`` (override with ``VEGAN_SRC``).
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VEGAN = Path(os.environ.get("VEGAN_SRC", ROOT.parent / "vegan"))
OUT = ROOT / ".agents" / "map"
sys.path.insert(0, str(ROOT))

import mapu  # noqa: E402
from tests.parity.cases import CASES  # noqa: E402

# mapu name -> vegan name, where they are not identical.
RENAMED = {
    "adonis": "adonis2",
    "anova_rda": "anova.cca",
    "fisher_alpha": "fisher.alpha",
    "make_cepnames": "make.cepnames",
    "mantel_correlog": "mantel.correlog",
    "rad_null": "rad.null",
    "rad_preempt": "rad.preempt",
    "rad_zipf": "rad.zipf",
}


def parity(name: str) -> str:
    cases = [c for c in CASES if c.func == name]
    if not cases:
        return "untested"
    passing = sum(c.known_issue is None for c in cases)
    if passing == len(cases):
        return f"ok {passing}/{passing}"
    return f"{'partial' if passing else 'broken'} {passing}/{len(cases)}"


def mapu_table() -> str:
    rows = ["name\tparity\tlocation\tsignature"]
    for path in sorted((ROOT / "src" / "mapu").glob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and node.name in mapu.__all__:
                for arg in filter(None, [*node.args.args, node.args.vararg]):
                    arg.annotation = None
                rows.append(
                    f"{node.name}\t{parity(node.name)}\t"
                    f"{path.relative_to(ROOT)}:{node.lineno}\t({ast.unparse(node.args)})"
                )
    return "\n".join(rows) + "\n"


def vegan_exports() -> list[str]:
    text = re.sub(r"#.*", "", (VEGAN / "NAMESPACE").read_text())
    names: set[str] = set()
    for block in re.findall(r"^export\((.*?)\)", text, re.S | re.M):
        names |= {n.strip().strip('"') for n in block.split(",") if n.strip()}
    return sorted(names, key=str.lower)


def vegan_table() -> str:
    sources = {p: p.read_text(errors="replace") for p in (VEGAN / "R").glob("*.R")}
    define = re.compile(r"^[`\"']?([\w.<-]+?)[`\"']?\s*(?:<-|=)\s*function", re.M)
    defined: dict[str, Path] = {}
    for path, text in sorted(sources.items()):
        text = re.sub(r"(<-|=)\s*\n\s*function", r"\1 function", text)
        for name in define.findall(text):
            defined.setdefault(name, path)
    manual: dict[str, str] = {}
    for path in sorted((VEGAN / "man").glob("*.Rd")):
        for alias in re.findall(r"^\\alias\{(.+?)\}", path.read_text(), re.M):
            manual.setdefault(alias, path.name)
    ported = {RENAMED.get(n, n): n for n in mapu.__all__}

    rows = ["vegan\tmapu\tR files\tman\tnative"]
    for name in vegan_exports():
        files = {defined[name]} if name in defined else set()
        if not files and (VEGAN / "R" / f"{name}.R") in sources:
            files = {VEGAN / "R" / f"{name}.R"}  # e.g. selfStart models
        files |= {
            defined[f"{name}.{kind}"]
            for kind in ("default", "formula", "cca", "data.frame", "matrix")
            if f"{name}.{kind}" in defined
        }
        native = {
            symbol
            for f in files
            for symbol in re.findall(
                r"\.(?:Call|C|Fortran|External)\(\s*[\"']?(\w+)", sources[f]
            )
        }
        rows.append(
            "\t".join(
                [
                    name,
                    ported.get(name, "-"),
                    " ".join(sorted(f.name for f in files)) or "-",
                    manual.get(name, "-"),
                    " ".join(sorted(native)) or "-",
                ]
            )
        )
    return "\n".join(rows) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not (VEGAN / "NAMESPACE").exists():
        parser.error(f"vegan sources not found in {VEGAN}; set VEGAN_SRC")
    tables = {"mapu.tsv": mapu_table(), "vegan.tsv": vegan_table()}
    stale = [
        n
        for n, t in tables.items()
        if not (OUT / n).exists() or (OUT / n).read_text() != t
    ]
    if args.check:
        print(f"stale: {', '.join(stale)}" if stale else "index is up to date")
        return int(bool(stale))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in tables.items():
        (OUT / name).write_text(text)
    print(f"updated: {', '.join(stale) or 'nothing'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
