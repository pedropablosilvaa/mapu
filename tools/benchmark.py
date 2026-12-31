"""Time mapu against the locally installed vegan under equal conditions.

    python tools/benchmark.py [--sizes 20 200] [--only bray] [--json out.json]

Both languages read the same matrix, run single-threaded, get one warm-up
call, auto-calibrate the loop count to at least ``--min-time`` seconds and
report the median of ``--repeats`` samples, or of 3 if a sample takes over
0.3 s. Reading data is never timed.
Rows marked ``*`` have a known parity issue: their speed says nothing until the
result is right. The default run takes about two minutes; never run two at once.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for _var in ("OMP", "OPENBLAS", "MKL"):
    os.environ[f"{_var}_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import linkage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapu  # noqa: E402
from mapu import _compiled  # noqa: E402
from tests.parity.cases import CASES, KNOWN_ISSUES  # noqa: E402

# Samples longer than this many seconds are precise with fewer repeats
LONG_CALL = 0.3

# id: (parity case id, R expression, Python expression). Both sides must do the
# same work: same arguments, same number of permutations.
BENCHMARKS = {
    "vegdist-bray": ("vegdist-bray", 'vegdist(x, "bray")', 'm.vegdist(X, "bray")'),
    "vegdist-gower": ("vegdist-gower", 'vegdist(x, "gower")', 'm.vegdist(X, "gower")'),
    "vegdist-kulczynski": (
        "vegdist-kulczynski",
        'vegdist(x, "kulczynski")',
        'm.vegdist(X, "kulczynski")',
    ),
    "designdist": (
        "designdist-minimum",
        'designdist(x, terms="minimum")',
        'm.designdist(X, terms="minimum")',
    ),
    "diversity-shannon": ("diversity-shannon", "diversity(x)", "m.diversity(X)"),
    "rarefy": ("rarefy", "rarefy(x, 10)", "m.rarefy(X, 10)"),
    "renyi": ("renyi", "renyi(x)", "m.renyi(X)"),
    "decostand-hellinger": (
        "decostand-hellinger-1",
        'decostand(x, "hellinger")',
        'm.decostand(X, "hellinger")',
    ),
    "nestednodf": ("nestednodf", "nestednodf(x)", "m.nestednodf(X)"),
    "rda": ("rda-pca", "rda(x)", "m.rda(X)"),
    "cca": ("cca-ca", "cca(x)", "m.cca(X)"),
    "anosim-99": (
        "anosim",
        "anosim(x, g, permutations=99)",
        "m.anosim(X, g, permutations=99)",
    ),
    "adonis-99": (
        "adonis-ndarray",
        "adonis2(x ~ g, permutations=99)",
        "m.adonis(X, g, permutations=99)",
    ),
    "mantel-99": (
        "mantel",
        "mantel(d, d2, permutations=99)",
        "m.mantel(d, d2, permutations=99)",
    ),
    **{
        f"vegdist-{index}": (
            f"vegdist-{index}",
            f'vegdist(x, "{index}")',
            f'm.vegdist(X, "{index}")',
        )
        for index in ("chao", "cao", "raup", "morisita", "mountford")
    },
    "decostand-rclr": (
        "decostand-rclr-1",
        'decostand(x, "rclr")',
        'm.decostand(X, "rclr")',
    ),
    "rda-partial": ("rda-partial", "rda(x, e, z)", "m.rda(X, e, z)"),
    "cca-partial": ("cca-partial", "cca(x, e, z)", "m.cca(X, e, z)"),
    "anova_rda-99": (
        "anova_rda-partial-F",
        "anova(rda(x, e, z), permutations=99)",
        "m.anova_rda(X, e, 99, Z=z)",
    ),
    "varpart": ("varpart-3", "varpart(x, e, z, w)", "m.varpart(X, e, z, w)"),
    "envfit-99": (
        "envfit-r2",
        "envfit(p, e, permutations=99)",
        "m.envfit(p, e, permutations=99)",
    ),
    "mrpp-99": (
        "mrpp-ndarray",
        "mrpp(d, g, permutations=99)",
        "m.mrpp(X, g, permutations=99)",
    ),
    "metaMDS": (
        "metaMDS-stress",
        "metaMDS(x, try=20, trymax=20, trace=0)",
        "m.metaMDS(X)",
    ),
    "r2dtable-9": (
        "permatfull-both-both",
        "permatfull(x, times=9)",
        "m.permatfull(X, 9)",
    ),
    "quasiswap-9": (
        "oecosimu-quasiswap",
        'permatswap(x, "quasiswap", mtype="prab", times=9)',
        'm.permatswap(X, 9, mtype="prab")',
    ),
    "quasiswap_count-9": ("permatswap", "permatswap(x, times=9)", "m.permatswap(X, 9)"),
    "raupcrick-99": (
        "raupcrick",
        "raupcrick(x, nsimul=99)",
        "m.raupcrick(X, nsimul=99)",
    ),
    "anova_cca-terms-99": (
        "anova_cca-rda-terms-reduced",
        "anova(rda(x ~ g + a, ed), by='terms', permutations=99)",
        "m.anova_cca(m.rda(X, ed), 99, by='terms')",
    ),
    "adonis2-terms-99": (
        "adonis2-terms",
        "adonis2(x ~ g * a, ed, by='terms', permutations=99)",
        "m.adonis2(X, ed, 'g * a', by='terms', permutations=99)",
    ),
    "dbrda": ("dbrda", "dbrda(d ~ g + a, ed)", "m.dbrda(d, ed)"),
    "decorana": ("decorana-default", "decorana(x)", "m.decorana(X)"),
    "monoMDS": ("monoMDS-global", "monoMDS(d, p)", "m.monoMDS(d, y=p)"),
    "envfit-factors-99": (
        "envfit-factors",
        "envfit(p, ed, permutations=99)",
        "m.envfit(p, ed, 99)",
    ),
    "ordisurf": (
        "ordisurf-A1",
        "ordisurf(p, e[, 1], plot=FALSE)",
        "m.ordisurf(p, e[:, 0])",
    ),
    "protest-99": (
        "protest",
        "protest(p, e, permutations=99)",
        "m.protest(p, e, 99)",
    ),
    "mantel_partial-99": (
        "mantel_partial-pearson",
        "mantel.partial(d, d2, dist(e), permutations=99)",
        "m.mantel_partial(d, d2, m.vegdist(e, 'euclidean'), permutations=99)",
    ),
    "permutest_betadisper-99": (
        "permutest_betadisper",
        "permutest(betadisper(d, g), pairwise=TRUE, permutations=99)",
        "m.permutest_betadisper(m.betadisper(X, g), True, 99)",
    ),
    "betadiver": ("betadiver-w", "betadiver(x, 'w')", "m.betadiver(X, 'w')"),
    "nestedtemp": ("nestedtemp", "nestedtemp(x)", "m.nestedtemp(X)"),
    "rarecurve": ("rarecurve", "rarecurve(x, 20, tidy=TRUE)", "m.rarecurve(X, 20)"),
    "specaccum-exact": ("specaccum-exact", "specaccum(x)", "m.specaccum(X)"),
    "treedive": (
        "treedive",
        "treedive(x, hclust(dist(t(x)), 'average'), verbose=FALSE)",
        "m.treedive(X, linkage(m.vegdist(X.T, 'euclidean'), 'average'))",
    ),
}

R_TEMPLATE = """
suppressPackageStartupMessages(library(vegan))
x <- as.matrix(read.csv({csv}))
n <- nrow(x); rownames(x) <- seq_len(n); g <- factor(rep(1:4, length.out = n))
d <- vegdist(x); d2 <- dist(x); p <- cmdscale(d)
e <- cbind(a = seq_len(n) %% 7, b = seq_len(n) %% 5); z <- cbind(c = seq_len(n) %% 3)
w <- cbind(d = seq_len(n)); ed <- data.frame(g = g, a = e[, 1])
elapsed <- function(f, n) {{
    t0 <- Sys.time(); for (i in seq_len(n)) f()
    as.numeric(Sys.time() - t0, units = "secs")
}}
bench <- function(f) {{
    f(); n <- 1
    while ((t <- elapsed(f, n)) < {min_time})
        n <- ceiling(n * min(10, max(2, 1.2 * {min_time} / max(t, 1e-3))))
    repeats <- if (t > {long_call}) min({repeats}, 3) else {repeats}
    median(replicate(repeats, elapsed(f, n) / n))
}}
out <- list()
{calls}
meta <- list(R = as.character(getRversion()),
             vegan = as.character(packageVersion("vegan")))
jsonlite::write_json(list(meta = meta, times = out), {out},
                     auto_unbox = TRUE, digits = NA)
"""


def community(n_sites: int, n_species: int) -> pd.DataFrame:
    """Overdispersed counts without empty sites or species."""
    rng = np.random.default_rng(20240501)
    x = rng.negative_binomial(0.5, 0.1, size=(n_sites, n_species))
    x[np.arange(n_sites), np.arange(n_sites) % n_species] += 10
    x[np.arange(n_species) % n_sites, np.arange(n_species)] += 1
    return pd.DataFrame(x, columns=[f"sp{i}" for i in range(n_species)])


def time_python(expr: str, ns: dict, min_time: float, repeats: int) -> float:
    func = eval(f"lambda: {expr}", ns)

    def elapsed(n: int) -> float:
        start = time.perf_counter()
        for _ in range(n):
            func()
        return time.perf_counter() - start

    func()
    n = 1
    while (t := elapsed(n)) < min_time:
        n = int(np.ceil(n * min(10, max(2, 1.2 * min_time / max(t, 1e-3)))))
    if t > LONG_CALL:
        repeats = min(repeats, 3)
    return statistics.median(elapsed(n) / n for _ in range(repeats))


def time_r(frame: pd.DataFrame, names: list[str], args: argparse.Namespace) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        csv, out, script = (Path(tmp) / f for f in ("x.csv", "out.json", "run.R"))
        frame.to_csv(csv, index=False)
        script.write_text(
            R_TEMPLATE.format(
                csv=json.dumps(str(csv)),
                out=json.dumps(str(out)),
                min_time=args.min_time,
                repeats=args.repeats,
                long_call=LONG_CALL,
                calls="\n".join(
                    f"out[[{json.dumps(n)}]] <- bench(function() {BENCHMARKS[n][1]})"
                    for n in names
                ),
            )
        )
        proc = subprocess.run(
            ["Rscript", "--vanilla", str(script)], capture_output=True, text=True
        )
        if proc.returncode:
            raise SystemExit(f"Rscript failed:\n{proc.stderr}")
        return json.loads(out.read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 200])
    parser.add_argument("--species", type=int, default=100)
    parser.add_argument("--only", default="", help="substring of the benchmark id")
    parser.add_argument("--min-time", type=float, default=0.05)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json", type=Path, help="also write raw results here")
    args = parser.parse_args()
    names = [n for n in BENCHMARKS if args.only in n]
    unknown = {BENCHMARKS[n][0] for n in names} - {case.id for case in CASES}
    if unknown:
        raise SystemExit(f"benchmarks without a parity case: {sorted(unknown)}")
    if not names:
        parser.error(f"no benchmark matches {args.only!r}")

    rows, meta = [], {}
    for size in args.sizes:
        frame = community(size, args.species)
        r = time_r(frame, names, args)
        meta = r["meta"]
        x = frame.to_numpy(dtype=float)
        order = np.arange(1, size + 1)
        ns = {
            "m": mapu,
            "X": x,
            "g": np.arange(size) % 4 + 1,
            "d": mapu.vegdist(x),
            "d2": mapu.vegdist(x, "euclidean"),
            "p": mapu.cmdscale(mapu.vegdist(x))[0],
            "e": np.column_stack([order % 7, order % 5]),
            "z": order[:, None] % 3,
            "w": order[:, None],
            "ed": pd.DataFrame(
                {"g": (np.arange(size) % 4).astype(str), "a": order % 7}
            ),
            "linkage": linkage,
        }
        for name in names:
            case_id, _, expr = BENCHMARKS[name]
            py = time_python(expr, ns, args.min_time, args.repeats)
            rows.append(
                {
                    "benchmark": name,
                    "sites": size,
                    "mapu_ms": py * 1e3,
                    "vegan_ms": r["times"][name] * 1e3,
                    "speedup": r["times"][name] / py,
                    "known_parity_issue": case_id in KNOWN_ISSUES,
                }
            )

    meta.update(
        python=platform.python_version(),
        numpy=np.__version__,
        mapu=mapu.__version__,
        numba=_compiled.HAVE_NUMBA,
        machine=f"{platform.system()} {platform.machine()}",
        species=args.species,
    )
    print(", ".join(f"{k} {v}" for k, v in meta.items()), "\n")
    print("| benchmark | sites | mapu (ms) | vegan (ms) | vegan / mapu |")
    print("|---|--:|--:|--:|--:|")
    for row in rows:
        mark = "*" if row["known_parity_issue"] else ""
        print(
            f"| {row['benchmark']}{mark} | {row['sites']} | {row['mapu_ms']:.3f} "
            f"| {row['vegan_ms']:.3f} | {row['speedup']:.2f}x |"
        )
    if args.json:
        args.json.write_text(json.dumps({"meta": meta, "results": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
