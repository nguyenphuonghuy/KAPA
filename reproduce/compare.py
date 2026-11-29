"""Compare regenerated tables (results/...) with the released copies (reproduce/ref/results/...), cell by cell."""
import csv
import pathlib

T = pathlib.Path(__file__).resolve().parent.parent
REF = T / "reproduce" / "ref"


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


n_diff = 0
for ref in sorted(REF.rglob("*.csv")):
    rel = ref.relative_to(REF)
    new = T / rel
    if not new.exists():
        print(f"MISSING  {rel}")
        n_diff += 1
        continue
    a = list(csv.reader(open(ref, newline="")))
    b = list(csv.reader(open(new, newline="")))
    if len(a) != len(b) or a[:1] != b[:1]:
        print(f"SHAPE    {rel}: {len(a)} vs {len(b)} rows")
        n_diff += 1
        continue
    equal, num_diff, text_diff, maxd = 0, 0, 0, 0.0
    for ra, rb in zip(a, b):
        for x, y in zip(ra, rb):
            if x == y:
                equal += 1
                continue
            fx, fy = num(x), num(y)
            if fx is not None and fy is not None and abs(fx - fy) <= 1e-9 * max(1.0, abs(fx)):
                equal += 1
            elif fx is not None and fy is not None:
                num_diff += 1
                maxd = max(maxd, abs(fx - fy))
            else:
                text_diff += 1
    tag = "MATCH" if num_diff == 0 and text_diff == 0 else "DIFF"
    n_diff += tag == "DIFF"
    print(f"{tag:9s}{rel}: {len(a)} rows, {equal} cells equal, {num_diff} numeric cells differ (max {maxd:.3g}), "
          f"{text_diff} text cells differ")
raise SystemExit(1 if n_diff else 0)
