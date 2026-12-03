#!/usr/bin/env python3
"""Prepare the repository for GitHub and Zenodo, and check it before pushing.

    python prepare_release.py --user <github-user> --repo <repo-name>
    python prepare_release.py --user <github-user> --repo <repo-name> --doi 10.5281/zenodo.NNNNNNN

The first form pins requirements.txt from the active environment, fills the
README and CITATION.cff placeholders (Python version, URLs, date, folder tree,
the list of other runners) and runs the checks. Run the second form after
Zenodo has minted the DOI: it adds the DOI to the README badge and to
CITATION.cff. Nothing is pushed; the script only edits files and reports.
"""
from __future__ import annotations

import argparse, ast, datetime, json, os, platform, re, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DOCUMENTED = {"run_revision.py", "run_regimes.py", "run_cubico.py"}
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "Dataset",
             "figures", ".idea", ".vscode"}
SKIP_PREFIX = ("rev_", "a6_", "regimes_", "ramps_", "model_", "ablation_",
               "capacity_", "transfer_", "causal_")
problems: list[str] = []


def path(*p): return os.path.join(ROOT, *p)


def read(p): return open(path(p), encoding="utf-8").read()


def write(p, s): open(path(p), "w", encoding="utf-8", newline="\n").write(s)


def _ignore_patterns():
    pats = []
    p = os.path.join(ROOT, ".gitignore")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#"):
                pats.append(line)
    return pats


IGNORE = _ignore_patterns()


def ignored(rel, is_dir):
    """Approximate .gitignore matching on a path relative to the repository root."""
    import fnmatch
    rel = rel.replace(os.sep, "/")
    parts = rel.split("/")
    for pat in IGNORE:
        dir_only = pat.endswith("/")
        pp = pat.strip("/")
        if "/" in pp:                                   # anchored path pattern
            if fnmatch.fnmatch(rel, pp) or rel.startswith(pp + "/"):
                if is_dir or not dir_only or rel.startswith(pp + "/"):
                    return True
            continue
        for i, part in enumerate(parts):
            last = i == len(parts) - 1
            if fnmatch.fnmatch(part, pp) and (not dir_only or not last or is_dir):
                return True
    return False


def skipped(d): return d in SKIP_DIRS or d.startswith(SKIP_PREFIX)


def walk():
    """os.walk over the files git would track."""
    for d, ds, fs in os.walk(ROOT):
        reld = os.path.relpath(d, ROOT)
        reld = "" if reld == "." else reld
        ds[:] = [x for x in ds if not skipped(x) and not ignored(os.path.join(reld, x), True)]
        yield d, [f for f in fs if not ignored(os.path.join(reld, f), False)]


def pin_requirements():
    out = subprocess.run([sys.executable, "-m", "pip", "freeze", "--exclude-editable"],
                         capture_output=True, text=True, check=True).stdout
    lines = [l for l in out.splitlines() if l and not l.startswith(("-e ", "#"))]
    write("requirements.txt", "\n".join(lines) + "\n")
    print(f"requirements.txt: {len(lines)} pinned packages")


def tree():
    out = []
    for name in sorted(os.listdir(ROOT)):
        full = path(name)
        if os.path.isdir(full):
            if skipped(name) or name.startswith(".") or ignored(name, True):
                continue
            n = sum(len([f for f in fs if f.endswith(".py")])
                    for d, ds, fs in os.walk(full) if not any(skipped(x) for x in d.split(os.sep)))
            out.append(f"{name}/".ljust(28) + (f"{n} Python files" if n else ""))
        elif name.endswith((".py", ".md", ".txt", ".cff", ".json")) or name == "LICENSE":
            out.append(name)
    return "\n".join(out)


def other_runners():
    blocks = []
    for name in sorted(os.listdir(ROOT)):
        if not (name.startswith("run_") and name.endswith(".py")) or name in DOCUMENTED:
            continue
        try:
            doc = ast.get_docstring(ast.parse(read(name))) or ""
        except SyntaxError:
            doc = ""
        first = doc.strip().splitlines()[0] if doc.strip() else ""
        usage = [l.strip() for l in doc.splitlines() if l.strip().startswith("python ")]
        b = [f"### {name}", ""]
        if first:
            b += [first, ""]
        if usage:
            b += ["```powershell", *usage, "```", ""]
        b += [f"Run `python {name} --help` for all options.", ""]
        blocks.append("\n".join(b))
        if not first:
            problems.append(f"{name} has no docstring; add one line saying what it produces")
    if not blocks:
        return ""
    return "### Other runners\n\n" + "\n".join(blocks)


def fill(user, repo):
    pyver = platform.python_version()
    today = datetime.date.today().isoformat()
    rd = read("README.md")
    for k, v in {"{{PYTHON_VERSION}}": pyver, "{{GITHUB_USER}}": user,
                 "{{REPO_NAME}}": repo, "{{TREE}}": tree(),
                 "{{OTHER_RUNNERS}}": other_runners()}.items():
        rd = rd.replace(k, v)
    write("README.md", rd)
    cff = read("CITATION.cff").replace("{{GITHUB_USER}}", user).replace("{{REPO_NAME}}", repo)
    cff = cff.replace("{{DATE}}", today)
    write("CITATION.cff", cff)
    print(f"README.md and CITATION.cff filled (Python {pyver}, {today})")


def add_doi(doi):
    rd = read("README.md").replace("{{ZENODO_DOI}}", doi)
    write("README.md", rd)
    cff = read("CITATION.cff")
    if "\ndoi:" not in cff:
        cff = cff.replace("license: MIT", f"license: MIT\ndoi: {doi}")
    write("CITATION.cff", cff)
    print(f"DOI {doi} added to README.md and CITATION.cff")


def checks():
    # large files GitHub rejects (>100 MB) or warns about (>50 MB)
    for d, fs in walk():
        for f in fs:
            size = os.path.getsize(os.path.join(d, f)) / 2**20
            if size > 50:
                problems.append(f"{os.path.relpath(os.path.join(d, f), ROOT)} is {size:.0f} MB; "
                                "add it to .gitignore or move it out")
    # local absolute paths in the configuration
    cfg = path("config", "paths.json")
    if os.path.exists(cfg):
        txt = open(cfg, encoding="utf-8").read()
        if re.search(r'"[A-Za-z]:[\\/]', txt) or re.search(r'"/(home|Users)/', txt):
            problems.append("config/paths.json holds absolute local paths; use paths relative "
                            "to the repository root, e.g. \"Dataset/HillOfTowie\"")
    else:
        problems.append("config/paths.json not found; README tells readers to edit it")
    # credentials and personal paths in code
    pat = re.compile(r"(api[_-]?key|secret|password|token)\s*=\s*['\"][^'\"]+['\"]|C:\\\\Users\\\\", re.I)
    for d, fs in walk():
        for f in fs:
            if f.endswith((".py", ".json", ".md", ".txt", ".cfg", ".ini", ".yaml", ".yml")) \
                    and f != "prepare_release.py":
                p = os.path.join(d, f)
                try:
                    for i, line in enumerate(open(p, encoding="utf-8", errors="ignore"), 1):
                        if pat.search(line):
                            problems.append(f"{os.path.relpath(p, ROOT)}:{i} may hold a secret "
                                            "or a personal path")
                except OSError:
                    pass
    left = [k for k in ("{{GITHUB_USER}}", "{{REPO_NAME}}", "{{PYTHON_VERSION}}", "{{TREE}}")
            if k in read("README.md")]
    if left:
        problems.append(f"README.md still has placeholders {left}")
    json.load(open(path(".zenodo.json"), encoding="utf-8"))
    # tests
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT,
                       capture_output=True, text=True)
    if "No module named pytest" in r.stderr:
        problems.append("pytest is not installed: run  pip install pytest  and run this again")
        return
    out = (r.stdout + r.stderr).strip().splitlines()
    print(f"tests: {out[-1] if out else '(no output)'}")
    if r.returncode != 0:
        fails = [l for l in out if l.startswith(("FAILED", "ERROR"))][:15]
        problems.append("tests fail; first failures:\n      " + "\n      ".join(fails or out[-15:]))


def fix_paths():
    cfg = path("config", "paths.json")
    raw = open(cfg, encoding="utf-8").read()
    data = json.loads(raw)
    root = os.path.normcase(os.path.abspath(ROOT))
    outside, changed = [], 0

    def conv(v):
        nonlocal changed
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        if isinstance(v, list):
            return [conv(x) for x in v]
        if isinstance(v, str) and os.path.isabs(v):
            av = os.path.normcase(os.path.abspath(v))
            if av == root or av.startswith(root + os.sep):
                changed += 1
                return os.path.relpath(v, ROOT).replace(os.sep, "/")
            outside.append(v)
        return v

    new = conv(data)
    open(cfg + ".bak", "w", encoding="utf-8").write(raw)
    json.dump(new, open(cfg, "w", encoding="utf-8"), indent=2)
    print(f"config/paths.json: {changed} paths made relative (backup: paths.json.bak)")
    missing = []

    def check(v):
        if isinstance(v, dict):
            [check(x) for x in v.values()]
        elif isinstance(v, list):
            [check(x) for x in v]
        elif isinstance(v, str) and ("/" in v or "\\" in v) and not os.path.isabs(v):
            if not os.path.exists(path(v)):
                missing.append(v)
    check(new)
    for v in outside:
        print(f"  OUTSIDE the repository, left unchanged: {v}  (move the data under Dataset/)")
    for v in missing:
        print(f"  not found from the repository root: {v}")
    return 1 if outside or missing else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="GitHub user or organization")
    ap.add_argument("--repo", required=True, help="repository name")
    ap.add_argument("--doi", help="Zenodo version DOI, after the release")
    ap.add_argument("--fix-paths", action="store_true",
                    help="rewrite absolute paths inside the repository in config/paths.json "
                         "as relative paths, keeping a backup")
    a = ap.parse_args()
    if a.fix_paths:
        return fix_paths()
    if "YOUR_" in a.user.upper() or "YOUR_" in a.repo.upper():
        print("Use your real GitHub user name, not the placeholder.")
        return 2
    if "{{GITHUB_USER}}" not in read("README.md") and not a.doi:
        print("README.md was already filled. Restore README.md and CITATION.cff from the kit "
              "zip, then run this again.")
        return 2
    if a.doi:
        add_doi(a.doi)
        return 0

    pin_requirements()
    fill(a.user, a.repo)
    checks()
    print()
    if problems:
        print("FIX BEFORE PUSHING:")
        for p in problems:
            print("  -", p)
        return 1
    print("All checks passed. Commit and push.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
