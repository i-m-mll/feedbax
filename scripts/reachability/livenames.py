"""Name-level liveness over production code.
Units: top-level defs/classes of every prod module. Roots: module-level code that is not an import or __all__,
decorated defs (registrations, routes, validators), everything in feedbax/builtins (scanned by the plugin bootstrap),
CLI/host entry modules' main, names rlrmp3 or web/src/desktop mention. Liveness spreads by identifier occurrence
(docstrings stripped), so a name shared by two units keeps both alive: the result under-reports."""
import os
import ast, re, subprocess, collections, sys, json
from pathlib import Path
R = Path(__file__).resolve().parents[2]; RL = Path(os.environ.get("FEEDBAX_DOWNSTREAM", Path.home() / "dev/rlrmp3"))
def ls(repo, *p): return [repo / f for f in subprocess.run(["git", "-C", str(repo), "ls-files", *p], capture_output=True, text=True).stdout.split()]
W = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
prod = [f for f in ls(R, "feedbax", "scripts", "hatch_build.py") if f.suffix == ".py" and "_vendor" not in str(f)]
def strip_docs(node):
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    return node
units = {}  # (file, name) -> (tokens, size, root)
defs = collections.defaultdict(list)
root_tokens = collections.Counter()
def cnt(files): return collections.Counter(w for f in files if f.is_file() for w in W.findall(f.read_text(errors="ignore")))
ext = cnt([f for f in ls(RL, ".") if f.suffix in (".py", ".toml", ".yaml", ".json")]) + cnt([f for f in ls(R, "web/src", "desktop") if f.suffix in (".ts", ".tsx", ".json", ".py", ".swift")]) + cnt([R / "pyproject.toml", R / "makefile"])
for f in prod:
    rel = str(f.relative_to(R))
    src = f.read_text(); tree = ast.parse(src)
    builtin = rel.startswith("feedbax/builtins/") or rel.startswith("scripts/") or rel == "hatch_build.py"
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            seg = ast.unparse(strip_docs(n))
            toks = collections.Counter(W.findall(seg)); toks[n.name] -= 1
            root = bool(n.decorator_list) or builtin or n.name in ("main",) or ext[n.name] > 0 or n.name.startswith("__")
            units[(rel, n.name)] = (toks, n.end_lineno - n.lineno + 1, root)
            defs[n.name].append((rel, n.name))
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            continue
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets):
            continue
        elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant):
            continue
        else:
            root_tokens.update(W.findall(ast.unparse(n)))
alive = set(); stack = [u for u, v in units.items() if v[2]]
for name in root_tokens:
    stack.extend(defs.get(name, ()))
while stack:
    u = stack.pop()
    if u in alive: continue
    alive.add(u)
    for name in units[u][0]:
        if units[u][0][name] > 0: stack.extend(defs.get(name, ()))
dead = [(v[1], u) for u, v in units.items() if u not in alive]
tests = cnt([f for f in ls(R, "tests") if f.suffix == ".py"])
bymod = collections.defaultdict(list)
for size, (rel, name) in dead: bymod[rel].append((size, name))
modsize = {str(f.relative_to(R)): sum(1 for _ in f.open()) for f in prod}
print(f"dead units {len(dead)}, {sum(s for s, _ in dead)} lines; units with no test mention {sum(s for s,(r,n) in dead if not tests[n])} lines")
rows = sorted(bymod.items(), key=lambda kv: -sum(s for s, _ in kv[1]))
for rel, items in rows:
    tot = sum(s for s, _ in items)
    print(f"{tot:5} / {modsize[rel]:5}  {rel}")
    for s, n in sorted(items, reverse=True): print(f"        {s:4} {n} tests={tests[n]}")
