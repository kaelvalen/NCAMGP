"""Turn result-file cells into LaTeX macros, and reject decimals typed by hand.

paper/numbers.csv holds one macro per line: name,file,where,column,scale,digits
where `where` is `col=value;col=value` and must select exactly one row. The column `count:x` instead counts the
selected rows in which x is True. A file that does not exist yet gives \\pending, printed as ?? in the paper.
A missing row or column is an error, unless the file is written `later:file` because a later run adds it.
p-values (columns p and p_*) carry their relation, "=0.012" or "<0.001"; integers get a thousands separator.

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
    r"(?:\[[^\]]*\]|\([^)]*\)|\{[^}]*\})*|\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}|\\begin\{thebibliography\}.*",
    re.S,
)


def macro(spec: pd.Series, root: Path) -> str:
    is_p = re.match(r"p$|p_|wilcoxon_p$", spec.column)
    later, file = spec.file.startswith("later:"), spec.file.removeprefix("later:")
    if not (root / file).exists():
        return f"\\newcommand{{\\{spec['name']}}}{{{'=' if is_p else ''}\\pending}}"
    table = pd.read_csv(root / file, dtype=str)
    for clause in spec["where"].split(";"):
        column, value = clause.split("=")
        table = table[table[column] == value]
    if spec.column.startswith("count:"):
        return f"\\newcommand{{\\{spec['name']}}}{{{(table[spec.column[6:]] == 'True').sum()}}}"
    if later and (table.empty or spec.column not in table):
        return f"\\newcommand{{\\{spec['name']}}}{{{'=' if is_p else ''}\\pending}}"
    if len(table) != 1:
        raise ValueError(f"{spec['name']}: `{spec['where']}` selects {len(table)} rows")
    value = float(table.iloc[0][spec.column]) * float(spec.scale)
    text = f"{value:,.{int(spec.digits)}f}"
    if not text.strip("-0.,"):  # no "-0.00"
        text = text.lstrip("-")
    if is_p:
        smallest = 10 ** -int(spec.digits)
        text = f"<{smallest:g}" if value < smallest else "=" + text
    elif text.startswith("-"):
        text = f"\\ensuremath{{{text}}}"
    return f"\\newcommand{{\\{spec['name']}}}{{{text}}}"


def typed_decimals(tex: str) -> list[str]:
    body = tex.split(r"\begin{document}", 1)[-1]
    body = re.sub(r"(?<!\\)%.*", "", body)
    return DECIMAL.findall(IGNORED.sub("", body))


def main() -> int:
    specs = pd.read_csv(ROOT / "paper/numbers.csv", dtype=str)
    lines = [macro(row, ROOT / "results") for _, row in specs.iterrows()]
    (ROOT / "paper/numbers.tex").write_text(
        "\\newcommand{\\const}[1]{#1}\n\\newcommand{\\pending}{\\textbf{??}}\n"
        + "\n".join(lines)
        + "\n"
    )
    print("pending:", sum("pending" in line for line in lines), "of", len(lines))
    bad = {path: typed_decimals(Path(path).read_text()) for path in sys.argv[1:]}
    for path, numbers in bad.items():
        print(f"{path}: {len(numbers)} hand-typed decimals {numbers[:20]}")
    return int(any(bad.values()))


if __name__ == "__main__":
    sys.exit(main())
