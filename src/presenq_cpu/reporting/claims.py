"""Every number of results/claims.json is looked up in its result file.

python -m presenq_cpu.reporting.claims            compare the printed values with the files
python -m presenq_cpu.reporting.claims --write    also write docs/CLAIM_EVIDENCE_MAP.md
"""
import csv
import json
import sys

from presenq_cpu.utils.paths import ROOT

DOC = ROOT / "docs/CLAIM_EVIDENCE_MAP.md"


def load() -> list:
    return json.loads((ROOT / "results/claims.json").read_text())


def stored(claim) -> float:
    rows = [r for r in csv.DictReader(open(ROOT / claim["file"])) if all(r[k] == v for k, v in claim["where"].items())]
    if len(rows) != 1:
        raise ValueError(f"{claim['claim']}: {len(rows)} rows match")
    return float(rows[0][claim["column"]])


def holds(claim) -> bool:
    digits = len(claim["value"].partition(".")[2])
    return f"{stored(claim):.{digits}f}" == claim["value"]


def report() -> int:
    claims = load()
    bad = [c for c in claims if not holds(c)]
    for c in bad:
        print(f"FAIL {c['claim']}: {c['value']} is written, {stored(c)} is stored")
    print(f"{'FAIL' if bad else 'ok  '} {len(claims) - len(bad)} of {len(claims)} claims agree with their result files")
    return int(bool(bad))


def table() -> str:
    esc = lambda s: s.replace("|", "\\|")
    rows = [f"| {esc(c['claim'])} | {'< 0.001' if c['value'] == '0.000' else c['value']} | `{c['file'].removeprefix('results/')}` ({', '.join(f'{k} = {v or chr(39) * 2}' for k, v in c['where'].items())}; {c['column']}) | {c['kind']} | `{c['program'].removeprefix('presenq_cpu.experiments.')}` | {c['shown_in']} |" for c in load()]
    return "\n".join(["| Claim | Value | Result file (row; column) | Kind | Program | Shown in |", "| --- | --- | --- | --- | --- | --- |", *rows])


def write():
    head, _, rest = DOC.read_text().partition("<!-- table start -->")
    DOC.write_text(head + "<!-- table start -->\n" + table() + "\n<!-- table end -->" + rest.partition("<!-- table end -->")[2])


if __name__ == "__main__":
    code = report()
    if "--write" in sys.argv:
        write()
    sys.exit(code)
