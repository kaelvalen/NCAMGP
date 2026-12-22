"""Turn result-file cells into LaTeX macros, and reject decimals typed by hand.

paper/numbers.csv holds one macro per line: name,file,where,column,scale,digits
where `where` is `col=value;col=value` and must select exactly one row.

Usage: uv run python -m src.experiments.paper_numbers [paper.tex ...]
Writes paper/numbers.tex; exits 1 if a .tex file contains a hand-typed decimal in its body.
A decimal that is not a result (a constant of the method) is written \\const{0.30}.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DECIMAL = re.compile(r"(?<![\w.])\d*\.\d+")
IGNORED = re.compile(
    r"\\const\{[^}]*\}|\\(?:includegraphics|setlength|cmidrule|vspace|hspace|renewcommand)"
    r"(?:\[[^\]]*\]|\([^)]*\)|\{[^}]*\})*|\\begin\{thebibliography\}.*",
    re.S,
)


def macro(spec: pd.Series, root: Path) -> str:
    table = pd.read_csv(root / spec.file, dtype=str)
    for clause in spec["where"].split(";"):
        column, value = clause.split("=")
        table = table[table[column] == value]
    if len(table) != 1:
        raise ValueError(f"{spec['name']}: `{spec['where']}` selects {len(table)} rows")
    value = float(table.iloc[0][spec.column]) * float(spec.scale)
    return f"\\newcommand{{\\{spec['name']}}}{{{value:.{int(spec.digits)}f}}}"


def typed_decimals(tex: str) -> list[str]:
    body = tex.split(r"\begin{document}", 1)[-1]
    body = re.sub(r"(?<!\\)%.*", "", body)
    return DECIMAL.findall(IGNORED.sub("", body))


def main() -> int:
    specs = pd.read_csv(ROOT / "paper/numbers.csv", dtype=str)
    lines = [macro(row, ROOT / "results") for _, row in specs.iterrows()]
    (ROOT / "paper/numbers.tex").write_text("\\newcommand{\\const}[1]{#1}\n" + "\n".join(lines) + "\n")
    bad = {path: typed_decimals(Path(path).read_text()) for path in sys.argv[1:]}
    for path, numbers in bad.items():
        print(f"{path}: {len(numbers)} hand-typed decimals {numbers[:20]}")
    return int(any(bad.values()))


if __name__ == "__main__":
    sys.exit(main())
