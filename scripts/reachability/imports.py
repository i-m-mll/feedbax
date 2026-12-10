"""Module import graph for feedbax: who imports each module (prod, tests, scripts, rlrmp3, string refs)."""
import os
import ast, json, re, subprocess, sys
from pathlib import Path
from collections import defaultdict
ROOT = Path(__file__).resolve().parents[2]
RLR = Path(os.environ.get("FEEDBAX_DOWNSTREAM", Path.home() / "dev/rlrmp3"))

def tracked(repo, pat):
    out = subprocess.run(["git", "-C", str(repo), "ls-files", pat], capture_output=True, text=True).stdout.split()
    return [repo / p for p in out if p.endswith(".py")]

def modname(p):
    rel = p.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__": parts = parts[:-1]
    return ".".join(parts)

mods = {modname(p): p for p in tracked(ROOT, "feedbax")}
STR = re.compile(r"""["']((?:feedbax)(?:\.[A-Za-z_][A-Za-z0-9_]*)+)(?::[A-Za-z_]\w*)?["']""")

def imports_of(path, selfmod, is_pkg):
    try: src = path.read_text()
    except Exception: return set(), set()
    try: tree = ast.parse(src)
    except SyntaxError: return set(), set()
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names: out.add(a.name)
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                base = selfmod.split(".") if selfmod else []
                if not is_pkg: base = base[:-1]
                base = base[: len(base) - (n.level - 1)] if n.level > 1 else base
                m = ".".join(base + ([n.module] if n.module else []))
            else:
                m = n.module or ""
            out.add(m)
            for a in n.names: out.add(m + "." + a.name)
    strs = set(m.group(1) for m in STR.finditer(src))
    return out, strs

def resolve(names):
    hit = set()
    for n in names:
        parts = n.split(".")
        for i in range(len(parts), 0, -1):
            c = ".".join(parts[:i])
            if c in mods:
                hit.add(c)
                # importing a.b.c imports packages a, a.b too
                for j in range(1, i):
                    pk = ".".join(parts[:j])
                    if pk in mods: hit.add(pk)
                break
    return hit

graph = defaultdict(set)   # importer -> imported (static)
strref = defaultdict(set)
for m, p in mods.items():
    imps, strs = imports_of(p, m, p.name == "__init__.py")
    graph[m] = resolve(imps) - {m}
    strref[m] = resolve(strs) - {m}

def ext_users(files, label):
    res = defaultdict(set)
    for f in files:
        imps, strs = imports_of(f, "", False)
        for t in resolve(imps | strs): res[t].add(label + ":" + str(f))
    return res

tests = ext_users(tracked(ROOT, "tests"), "test")
scripts = ext_users(tracked(ROOT, "scripts") + [ROOT / "hatch_build.py"], "script")
rlr = ext_users(tracked(RLR, "."), "rlrmp3")
# non-py tracked files referencing modules (makefile, json, yaml, toml, ts)
other = defaultdict(set)
for f in subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True).stdout.split():
    if f.endswith(".py") or f.startswith("feedbax/_vendor"): continue
    fp = ROOT / f
    try: s = fp.read_text()
    except Exception: continue
    for mm in re.finditer(r"feedbax(?:[./][A-Za-z_][A-Za-z0-9_]*)+", s):
        for t in resolve([mm.group(0).replace("/", ".")]): other[t].add(f)

roots = {"feedbax", "feedbax.cli", "feedbax.bin.run", "feedbax.bin.resume", "feedbax.builtins"}
roots |= {m for m in mods if m.endswith("__main__")}
roots |= {m for m in mods if m.startswith("feedbax.builtins.")}   # plugin bootstrap scans every module
roots |= {"feedbax.bin." + n for n in ("check","project_plan","run","resume","side_run","describe","store")}
roots |= {"feedbax.host.launcher", "feedbax.host.worker"}
# sibling files named by literal "x.py"
for m, p in mods.items():
    src = p.read_text(errors="ignore")
    for mm in re.finditer(r"[\"']([a-z_]+)\.py[\"']", src):
        cand = ".".join(m.split(".")[:-1] + [mm.group(1)]) if p.name != "__init__.py" else m + "." + mm.group(1)
        if cand in mods: roots.add(cand)
def reach(seed, edges):
    seen, st = set(), list(seed)
    while st:
        x = st.pop()
        if x in seen or x not in mods: continue
        seen.add(x); st.extend(edges.get(x, ()))
    return seen
both = {m: graph[m] | strref[m] for m in mods}
r_static = reach(roots, graph)
r_all = reach(roots | {m for m, fs in other.items() if any(f in ("makefile", "pyproject.toml") or f.startswith(("desktop/", "web/src/")) and not f.endswith(".md") for f in fs)}, both)
lines = {m: sum(1 for _ in mods[m].open(errors="ignore")) for m in mods}
rows = []
for m in sorted(mods):
    importers = {k for k, v in both.items() if m in v}
    rows.append(dict(mod=m, lines=lines[m], static=m in r_static, reach=m in r_all,
                     prod_importers=sorted(importers), tests=len(tests.get(m, ())), scripts=sorted(scripts.get(m, ())),
                     rlrmp3=sorted(rlr.get(m, ())), other=sorted(other.get(m, ()))[:5]))
json.dump(rows, open(sys.argv[1], "w"), indent=1)
unr = [r for r in rows if not r["reach"] and not r["mod"].startswith("feedbax._vendor")]
print("modules", len(rows), "unreachable(all edges)", len(unr), "lines", sum(r["lines"] for r in unr))
for r in sorted(unr, key=lambda r: -r["lines"]):
    print(f'{r["lines"]:6} {r["mod"]:70} imp={len(r["prod_importers"])} tests={r["tests"]} scripts={len(r["scripts"])} rlr={len(r["rlrmp3"])}')

# What else becomes unreachable when the given modules are deleted (argv[2:])
if len(sys.argv) > 2:
    gone = set(sys.argv[2:])
    pruned = {m: (v - gone) for m, v in both.items() if m not in gone}
    roots2 = (roots | {m for m, fs in other.items() if any(f in ("makefile", "pyproject.toml") or f.startswith(("desktop/", "web/src/")) and not f.endswith(".md") for f in fs)}) - gone
    r2 = reach(roots2, pruned)
    lost = sorted(m for m in r_all if m not in r2)
    print("DELETING", sorted(gone), "makes unreachable:")
    for m in lost: print(f"  {lines[m]:5} {m}  tests={len(tests.get(m, ()))} rlr={len(rlr.get(m, ()))}")
    print("  total", sum(lines[m] for m in lost))
