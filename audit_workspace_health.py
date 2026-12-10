#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — PROJECT INTELLIGENCE & ARCHITECTURE AUDITOR
Performs static AST analysis, data-lineage mapping, secret/hygiene scanning,
and generates an actionable Markdown report (PROJECT_INTELLIGENCE_REPORT.md).
"""

import ast
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
REPORT_PATH = BASE_DIR / "PROJECT_INTELLIGENCE_REPORT.md"
IGNORE_DIRS = {"nbanv", "__pycache__", ".git", ".venv", "venv", "node_modules"}

# Regexes for hygiene & security checks
SECRET_PATTERNS = [
    (r'(?i)(api[_-]?key|subscription[_-]?key|token|secret)\s*[:=]\s*["\'][a-zA-Z0-9_\-]{16,}["\']', "Hardcoded API Key/Secret"),
    (r'["\'][0-9a-f]{32}["\']', "Possible 32-char Hex Key"),
]
LEGACY_PATH_PATTERNS = [
    r"/home/configurenv/",
    r"NBA Logic Engine",
    r"C:\\Users\\",
    r"\\\\wsl\.localhost",
]
DATA_FILE_RE = re.compile(r'["\']([^"\']+\.(?:csv|json))["\']', re.IGNORECASE)
STALE_DATE_RE = re.compile(r"\b2026-(?:0[1-9]|10)-\d{2}\b")


def analyze_python_file(file_path: Path) -> dict:
    """Uses Python AST + regex to extract structure, lineage, and code-quality issues."""
    rel = str(file_path.relative_to(BASE_DIR))
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    info = {
        "path": rel,
        "lines": len(lines),
        "classes": [],
        "functions": [],
        "imports": set(),
        "reads": set(),
        "writes": set(),
        "referenced_data": set(),
        "issues": [],
    }

    # 1. AST Structural Analysis
    try:
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                info["classes"].append(node.name)
            elif isinstance(node, ast.FunctionDef):
                info["functions"].append(node.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    info["imports"].add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                info["imports"].add(node.module.split(".")[0])
            elif isinstance(node, ast.ExceptHandler) and node.type is None:
                info["issues"].append(f"Line {node.lineno}: Bare 'except:' clause (hides bugs)")
    except SyntaxError as exc:
        info["issues"].append(f"SYNTAX ERROR line {exc.lineno}: {exc.msg}")

    # 2. Data File Lineage (heuristic read vs write detection)
    for match in DATA_FILE_RE.finditer(text):
        fname = os.path.basename(match.group(1))
        info["referenced_data"].add(fname)

    for idx, line in enumerate(lines, start=1):
        for match in DATA_FILE_RE.finditer(line):
            fname = os.path.basename(match.group(1))
            lower_line = line.lower()
            if any(w in lower_line for w in ("to_csv", "json.dump", "output", "write", "mode='w'", 'mode="w"')):
                info["writes"].add(fname)
            elif any(r in lower_line for r in ("read_csv", "json.load", "load_model", "open(")):
                info["reads"].add(fname)

    # 3. Security & Hygiene Scans
    for pattern, label in SECRET_PATTERNS:
        if re.search(pattern, text):
            info["issues"].append(f"SECURITY: {label} detected (move to .env)")

    for pat in LEGACY_PATH_PATTERNS:
        if re.search(pat, text):
            info["issues"].append(f"LEGACY PATH: Matches '{pat}'")

    stale_dates = sorted(set(STALE_DATE_RE.findall(text)))
    if stale_dates:
        info["issues"].append(f"STALE DATES: Hardcoded {stale_dates[:4]}")

    if len(lines) > 300:
        info["issues"].append(f"COMPLEXITY: Large script ({len(lines)} lines) — consider modularizing")

    return info


def profile_data_file(file_path: Path) -> dict:
    """Profiles CSV or JSON asset size, shape, freshness, and health."""
    rel = str(file_path.relative_to(BASE_DIR))
    stat = file_path.stat()
    mtime = datetime.fromtimestamp(stat.st_mtime)
    age_days = (datetime.now() - mtime).days

    profile = {
        "path": rel,
        "name": file_path.name,
        "ext": file_path.suffix.lower(),
        "size_kb": round(stat.st_size / 1024, 1),
        "modified": mtime.strftime("%Y-%m-%d"),
        "age_days": age_days,
        "rows_or_keys": 0,
        "cols": 0,
        "null_pct": 0.0,
        "status": "OK",
    }

    if stat.st_size == 0:
        profile["status"] = "EMPTY"
        return profile

    try:
        if profile["ext"] == ".csv":
            df = pd.read_csv(file_path, encoding="utf-8-sig", low_memory=False)
            profile["rows_or_keys"] = len(df)
            profile["cols"] = len(df.columns)
            total = df.shape[0] * df.shape[1]
            profile["null_pct"] = round((df.isna().sum().sum() / total) * 100, 1) if total else 0.0
        elif profile["ext"] == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            profile["rows_or_keys"] = len(data) if isinstance(data, (dict, list)) else 1
    except Exception as exc:
        profile["status"] = f"ERROR: {str(exc)[:40]}"

    return profile


def main() -> None:
    py_results = []
    data_profiles = []
    all_referenced_files = set()
    producers = defaultdict(list)
    consumers = defaultdict(list)

    for root, dirs, files in os.walk(BASE_DIR):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        for fname in sorted(files):
            fpath = Path(root) / fname
            if fpath.name == Path(__file__).name:
                continue
            ext = fpath.suffix.lower()
            if ext == ".py":
                res = analyze_python_file(fpath)
                py_results.append(res)
                all_referenced_files.update(res["referenced_data"])
                for f in res["writes"]:
                    producers[f].append(res["path"])
                for f in res["reads"]:
                    consumers[f].append(res["path"])
            elif ext in {".csv", ".json"}:
                data_profiles.append(profile_data_file(fpath))

    # Build Markdown Report
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_py_lines = sum(r["lines"] for r in py_results)
    total_data_mb = sum(d["size_kb"] for d in data_profiles) / 1024
    orphaned_data = [d for d in data_profiles if d["name"] not in all_referenced_files]
    security_flags = [r for r in py_results if any("SECURITY:" in i for i in r["issues"])]

    md = [
        f"# NBA Logic Engine — Project Intelligence Report",
        f"Generated: `{now_str}` | Root: `{BASE_DIR}`",
        "",
        "## 1. Executive Summary",
        f"- **Python Scripts:** {len(py_results)} files ({total_py_lines:,} total lines of code)",
        f"- **Data & Model Assets:** {len(data_profiles)} files ({total_data_mb:.2f} MB total)",
        f"- **Orphaned Data Files (unreferenced in any script):** {len(orphaned_data)}",
        f"- **Scripts with Security/Secret Warnings:** {len(security_flags)}",
        "",
        "## 2. Codebase Architecture & Quality Audit",
        "| Script | Lines | Classes | Functions | Key Issues / Improvement Flags |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]

    for r in py_results:
        issues_str = "; ".join(r["issues"]) if r["issues"] else "Clean"
        md.append(
            f"| `{r['path']}` | {r['lines']} | {len(r['classes'])} | {len(r['functions'])} | {issues_str} |"
        )

    md.extend([
        "",
        "## 3. Data Asset Inventory & Lineage",
        "| Asset Path | Rows/Keys | Size (KB) | Modified | Null % | Referenced? |",
        "| :--- | ---: | ---: | :--- | ---: | :--- |",
    ])

    for d in data_profiles:
        ref_status = "Active" if d["name"] in all_referenced_files else "ORPHANED"
        stale = " (STALE)" if d["age_days"] > 7 else ""
        md.append(
            f"| `{d['path']}` | {d['rows_or_keys']:,} | {d['size_kb']} | {d['modified']}{stale} | {d['null_pct']}% | {ref_status} |"
        )

    md.extend([
        "",
        "## 4. Recommended Architectural Improvements",
        "1. **Centralize Secrets:** Move all hardcoded API keys (Odds API, NBA APIM) into a `.env` file loaded via `os.getenv()` and add `.env` to `.gitignore`.",
        "2. **Prune Orphaned / Duplicate Files:** Archive or delete unreferenced simulation CSVs and duplicate root files (e.g., root `active_prop_slate.csv`) to prevent scripts from reading stale copies.",
        "3. **Unify Entry Points:** Create a single `run_pipeline.py` orchestrator that runs `extract_player_stats.py` -> `prepare_quantum_intel_v2.py` -> `fetch_dual_book_props.py` -> `run_daily_apex_ev.py` in sequence with exit-code checks.",
        "4. **Replace Bare `except:` Clauses:** Catch specific exceptions (`requests.RequestException`, `ValueError`, `KeyError`) so silent data drops surface immediately.",
    ])

    REPORT_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")

    # Print concise terminal summary
    print("=" * 78)
    print(f"PROJECT INTELLIGENCE AUDIT COMPLETE -> {REPORT_PATH.name}")
    print("=" * 78)
    print(f"  Python Scripts Analyzed:  {len(py_results)} ({total_py_lines:,} lines)")
    print(f"  Data/Model Assets:        {len(data_profiles)} ({total_data_mb:.2f} MB)")
    print(f"  Orphaned Data Files:      {len(orphaned_data)}")
    print(f"  Scripts w/ Security Flag: {len(security_flags)}")
    print("=" * 78)
    print(f"View full report: cat {REPORT_PATH}")


if __name__ == "__main__":
    main()