#!/usr/bin/env python3
"""Compare glcc (-fbackend=native) against gcc/clang on benchmarks/cases/*.c.

Usage: python3 benchmarks/bench.py [--reps N] [--only name,...] [--opt 2]
       [--march-native] [--json out.json]

Times each binary (median of --reps runs), verifies stdout matches gcc's,
and prints a table of ratios (compiler time / gcc time; >1 means slower).
Also reports .text size, a rough code-size proxy.
"""
import argparse, json, os, statistics, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = os.path.join(ROOT, "benchmarks", "cases")
GLCC = os.environ.get("GLCC", os.path.join(ROOT, "target/debug/glcc"))

def run_timed(path, reps):
    times, out = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        r = subprocess.run([path], capture_output=True, text=True)
        times.append(time.perf_counter() - t0)
        out = r.stdout
        if r.returncode != 0:
            raise RuntimeError(f"{path} exited {r.returncode}: {r.stderr[:500]}")
    return statistics.median(times), out

def text_size(cmd, src, keep, case, name):
    """User-code .text bytes from a -c object (excludes runtime/CRT)."""
    obj = os.path.join(keep, f"{case}.{name}.o")
    cc = [cmd[0]] + [a for a in cmd[1:] if not a.startswith("-no-pie") and not a.startswith("-fno-pie")]
    r = subprocess.run(cc + ["-c", src, "-o", obj], capture_output=True, text=True)
    if r.returncode != 0:
        return -1
    r = subprocess.run(["size", "-A", obj], capture_output=True, text=True)
    total = 0
    for line in r.stdout.splitlines():
        p = line.split()
        if len(p) >= 2 and p[0].startswith(".text"):
            total += int(p[1])
    return total

def build(cmd, src, out):
    r = subprocess.run(cmd + [src, "-o", out], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"build failed: {' '.join(cmd)}\n{r.stderr[:2000]}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--only", default="")
    ap.add_argument("--opt", default="2")
    ap.add_argument("--march-native", action="store_true", help="also build gcc/clang with -march=native")
    ap.add_argument("--json", default="")
    ap.add_argument("--keep", default="")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    opt = args.opt
    cases = sorted(f[:-2] for f in os.listdir(CASES) if f.endswith(".c"))
    if only: cases = [c for c in cases if c in only]
    compilers = {
        "glcc": [GLCC, f"-O{opt}", "-fbackend=native", "-fno-pie", "-no-pie"],
        "gcc":  ["gcc", f"-O{opt}", "-fno-pie", "-no-pie"],
        "clang": ["clang", f"-O{opt}", "-fno-pie", "-no-pie"],
    }
    if args.march_native:
        compilers["gcc-native"] = ["gcc", f"-O{opt}", "-march=native", "-fno-pie", "-no-pie"]
        compilers["clang-native"] = ["clang", f"-O{opt}", "-march=native", "-fno-pie", "-no-pie"]
    results = {}
    keep = args.keep or tempfile.mkdtemp(prefix="glcc-bench-")
    os.makedirs(keep, exist_ok=True)
    print(f"build dir: {keep}  reps={args.reps} opt=-O{opt}")
    print(f"{'case':10s} " + " ".join(f"{n:>16s}" for n in compilers) + "   glcc/gcc  (times in s, median; ' (sz)' = .text bytes)")
    for case in cases:
        src = os.path.join(CASES, case + ".c")
        row = {}
        ref_out = None
        for name, cmd in compilers.items():
            out = os.path.join(keep, f"{case}.{name}")
            try:
                build(cmd, src, out)
                t, stdout = run_timed(out, args.reps)
                if name == "gcc": ref_out = stdout
                ok = (ref_out is None or stdout == ref_out)
                row[name] = {"time": t, "size": text_size(cmd, src, keep, case, name), "ok": ok, "stdout": stdout.strip()}
                if not ok:
                    print(f"  !! {case}/{name} output mismatch: {stdout.strip()!r} != gcc {ref_out.strip()!r}")
            except Exception as e:
                print(f"  !! {case}/{name}: {e}")
                row[name] = {"error": str(e)}
        results[case] = row
        if "stdout" in row.get("glcc", {}) and "stdout" in row.get("gcc", {}) and row["glcc"]["stdout"] != row["gcc"]["stdout"]:
            print(f"  !! {case}/glcc output mismatch: {row['glcc']['stdout']!r} != gcc {row['gcc']['stdout']!r}")
        g = row.get("glcc", {}).get("time"); c = row.get("gcc", {}).get("time")
        ratio = f"{g/c:5.2f}x" if g and c else "  ?  "
        cells = []
        for n in compilers:
            v = row.get(n, {})
            cells.append(f"{v['time']:.3f}({v.get('size',0)}B)" if "time" in v else "     FAIL     ")
        print(f"{case:10s} " + " ".join(f"{x:>16s}" for x in cells) + f"   {ratio}")
    # summary: geomean ratio vs gcc
    import math
    for name in compilers:
        if name == "gcc": continue
        rs = []
        for case, row in results.items():
            if "time" in row.get(name, {}) and "time" in row.get("gcc", {}):
                rs.append(row[name]["time"] / row["gcc"]["time"])
        if rs:
            gm = math.exp(sum(math.log(r) for r in rs) / len(rs))
            print(f"geomean {name}/gcc: {gm:.2f}x  (worst {max(rs):.2f}x, best {min(rs):.2f}x)")
    if args.json:
        with open(args.json, "w") as f: json.dump(results, f, indent=1)
    return 0

if __name__ == "__main__":
    sys.exit(main())
