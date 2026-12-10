#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — AI AGENT CONTEXT PACKER (V2.0)
Generates a secret-redacted, LLM-optimized dossier (AGENT_CONTEXT_PACK.md)
using only the Python standard library and pandas (zero extra dependencies).
"""

import ast
import fnmatch
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "AGENT_CONTEXT_PACK.md"

BASE_IGNORE_DIRS = {
    "nbanv",
    "__pycache__",
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "archive",
    ".mypy_cache",
    ".pytest_cache",
}
IGNORE_REL_PATHS = {
    "Logs/Simulations/archive",
    "tree.txt",
    OUTPUT_FILE.name,
}
TEXT_CONFIG_EXTS = {".sh", ".md", ".txt", ".yaml", ".yml", ".toml", ".ini", ".cfg"}
CORE_PACKAGES = ["pandas", "numpy", "xgboost", "scipy", "nba_api", "curl_cffi", "requests"]

# Regexes for structured secret redaction
SECRET_PATTERNS = [
    (
        re.compile(
            r'(?i)(api[_-]?key|subscription[_-]?key|access[_-]?token|auth[_-]?token|secret|password|passwd)\s*([:=])\s*(["\'])[^"\'\r\n]{8,}\3'
        ),
        r'\1\2 \3<REDACTED_SECRET>\3',
    ),
    (re.compile(r'(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*'), r'\1<REDACTED_BEARER_TOKEN>'),
    (re.compile(r'\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b'), '<REDACTED_JWT>'),
    (re.compile(r'(https?://)([^:@/\s]+):([^@/\s]+)@'), r'\1<REDACTED_USER>:<REDACTED_PASS>@'),
    (re.compile(r'(["\'])[0-9a-fA-F]{32,64}\1'), r'\1<REDACTED_HEX_KEY>\1'),
]
QUOTED_STR_RE = re.compile(r'(["\'])([A-Za-z0-9+/=_\-]{20,})\1')


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def redact_secrets(text: str) -> str:
    for pattern, repl in SECRET_PATTERNS:
        text = pattern.sub(repl, text)

    def _entropy_repl(match: re.Match) -> str:
        quote, val = match.group(1), match.group(2)
        if val.startswith("<REDACTED"):
            return match.group(0)
        if re.fullmatch(r"[A-Z0-9_]+", val) or "/" in val or val.count("_") >= 3:
            return match.group(0)
        if shannon_entropy(val) > 4.5:
            return f"{quote}<REDACTED_HIGH_ENTROPY>{quote}"
        return match.group(0)

    return QUOTED_STR_RE.sub(_entropy_repl, text)


def load_gitignore_patterns(root: Path) -> list[str]:
    gi = root / ".gitignore"
    patterns: list[str] = []
    if gi.exists():
        for raw in gi.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue
            patterns.append(line.rstrip("/"))
    return patterns


def is_ignored(rel_path: Path, is_dir: bool, gi_patterns: list[str]) -> bool:
    rel_posix = rel_path.as_posix()
    if rel_posix == ".":
        return False
    if rel_path.name in BASE_IGNORE_DIRS or rel_posix in IGNORE_REL_PATHS:
        return True
    if any(part in BASE_IGNORE_DIRS for part in rel_path.parts):
        return True
    for pat in gi_patterns:
        clean_pat = pat.lstrip("/")
        if fnmatch.fnmatch(rel_path.name, clean_pat) or fnmatch.fnmatch(rel_posix, clean_pat):
            return True
        if is_dir and fnmatch.fnmatch(f"{rel_posix}/", f"{clean_pat}/"):
            return True
    return False


def run_git_cmd(args: list[str]) -> str:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return ""


def build_overview_and_git() -> str:
    py_ver = sys.version.split()[0]
    venv_path = os.getenv("VIRTUAL_ENV", sys.prefix)
    pkg_versions = []
    for pkg in CORE_PACKAGES:
        try:
            ver = importlib_metadata.version(pkg)
            pkg_versions.append(f"`{pkg}=={ver}`")
        except importlib_metadata.PackageNotFoundError:
            continue

    branch = run_git_cmd(["rev-parse", "--abbrev-ref", "HEAD"]) or "N/A"
    commits = run_git_cmd(["log", "-n", "5", "--oneline"]) or "No git commit history available."
    status = run_git_cmd(["status", "-s"]) or "Working tree clean (or git not initialized)."
    diff_stat = run_git_cmd(["diff", "--stat"])

    lines = [
        f"- **Python Runtime:** `{py_ver}` (`{venv_path}`)",
        f"- **Core Packages:** {', '.join(pkg_versions) if pkg_versions else 'Standard library'}",
        f"- **Git Branch:** `{branch}`",
        "",
        "**Recent Commits (`git log -n 5 --oneline`):**",
        "```text",
        commits,
        "```",
        "",
        "**Working Tree Status (`git status -s`):**",
        "```text",
        status,
        "```",
    ]
    if diff_stat:
        lines.extend(["", "**Uncommitted Diff Summary (`git diff --stat`):**", "```text", diff_stat, "```"])
    return "\n".join(lines)


def build_tree(root: Path, gi_patterns: list[str]) -> str:
    lines = [f"{root.name}/"]
    for current, dirs, files in os.walk(root):
        cur_path = Path(current)
        rel_cur = cur_path.relative_to(root)
        dirs[:] = sorted(
            d for d in dirs if not is_ignored((rel_cur / d) if rel_cur != Path(".") else Path(d), True, gi_patterns)
        )
        depth = 0 if rel_cur == Path(".") else len(rel_cur.parts)
        indent = "  " * depth
        if rel_cur != Path("."):
            lines.append(f"{indent}{rel_cur.name}/")
        for f in sorted(files):
            rel_f = (rel_cur / f) if rel_cur != Path(".") else Path(f)
            if is_ignored(rel_f, False, gi_patterns):
                continue
            lines.append(f"{indent}  {f}")
    return "\n".join(lines)


def build_ast_architecture_map(root: Path, gi_patterns: list[str]) -> str:
    local_modules = {
        "ingestion",
        "process",
        "Scripts",
        "Core",
        "utils",
        "audit_workspace_health",
        "build_agent_context",
        "run_pipeline",
    }
    rows = [
        "| Script | Entry / CLI Flags | Local Imports | Data Reads | Data Writes | External APIs |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for current, dirs, files in os.walk(root):
        cur_path = Path(current)
        rel_cur = cur_path.relative_to(root)
        dirs[:] = sorted(
            d for d in dirs if not is_ignored((rel_cur / d) if rel_cur != Path(".") else Path(d), True, gi_patterns)
        )
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            rel_f = (rel_cur / f) if rel_cur != Path(".") else Path(f)
            if is_ignored(rel_f, False, gi_patterns):
                continue

            fpath = cur_path / f
            src = fpath.read_text(encoding="utf-8", errors="ignore")
            try:
                tree = ast.parse(src, filename=rel_f.as_posix())
            except SyntaxError as exc:
                rows.append(f"| `{rel_f.as_posix()}` | SyntaxError L{exc.lineno} | — | — | — | — |")
                continue

            has_main = False
            cli_flags: list[str] = []
            imports: set[str] = set()
            reads: set[str] = set()
            writes: set[str] = set()
            apis: set[str] = set()

            for node in ast.walk(tree):
                if isinstance(node, ast.If):
                    test_src = ast.unparse(node.test) if hasattr(ast, "unparse") else ""
                    if "__name__" in test_src and "__main__" in test_src:
                        has_main = True
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in local_modules:
                            imports.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top in local_modules:
                        imports.add(node.module)
                elif isinstance(node, ast.Call):
                    func_name = ""
                    if isinstance(node.func, ast.Attribute):
                        func_name = node.func.attr
                    elif isinstance(node.func, ast.Name):
                        func_name = node.func.id

                    if func_name == "add_argument":
                        flags = [
                            arg.value
                            for arg in node.args
                            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-")
                        ]
                        if flags:
                            cli_flags.append("/".join(flags))
                    elif func_name in {"read_csv", "read_parquet", "load", "load_model", "connect"}:
                        reads.add(func_name)
                    elif func_name in {"to_csv", "to_parquet", "dump", "save_model"}:
                        writes.add(func_name)
                    elif func_name in {"get", "post"}:
                        apis.add(f"http.{func_name}")

            # Extract referenced CSV/JSON/DB filenames & nba_api endpoints from string literals
            for m in re.finditer(r'["\']([^"\'\s]+\.(?:csv|json|parquet|sqlite|db))["\']', src, re.IGNORECASE):
                fname = os.path.basename(m.group(1))
                # Classify by nearby line context
                line_start = src.rfind("\n", 0, m.start()) + 1
                line_end = src.find("\n", m.end())
                line_txt = src[line_start : line_end if line_end != -1 else len(src)].lower()
                if any(k in line_txt for k in ("to_csv", "json.dump", "save_model", "output", "write")):
                    writes.add(fname)
                else:
                    reads.add(fname)

            for m in re.finditer(r"nba_api\.stats\.endpoints\.([a-zA-Z0-9_]+)", src):
                apis.add(f"nba_api:{m.group(1)}")
            if "api.the-odds-api.com" in src:
                apis.add("the-odds-api.com")

            entry_str = ("`__main__`" + (f" ({', '.join(cli_flags[:5])})" if cli_flags else "")) if has_main else "Library"
            imp_str = ", ".join(f"`{i}`" for i in sorted(imports)) or "—"
            read_str = ", ".join(f"`{r}`" for r in sorted(reads) if not r.startswith("read_") and r != "load") or "—"
            write_str = ", ".join(f"`{w}`" for w in sorted(writes) if not w.startswith("to_") and w != "dump") or "—"
            api_str = ", ".join(f"`{a}`" for a in sorted(apis)) or "—"

            rows.append(f"| `{rel_f.as_posix()}` | {entry_str} | {imp_str} | {read_str} | {write_str} | {api_str} |")

    return "\n".join(rows)


def inspect_env_and_configs(root: Path, gi_patterns: list[str]) -> str:
    blocks: list[str] = []

    # 1. .env structure (keys only, never values)
    for env_name in [".env", ".env.example"]:
        env_path = root / env_name
        if env_path.exists():
            keys = []
            for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                status = "<SET>" if v.strip() else "<EMPTY>"
                keys.append(f"{k.strip()}={status}")
            blocks.append(f"### `{env_name}` (Keys Only — Values Redacted)\n```text\n" + ("\n".join(keys) or "(empty)") + "\n```")

    # 2. Shell, Markdown, requirements, TOML/YAML configs
    for current, dirs, files in os.walk(root):
        cur_path = Path(current)
        rel_cur = cur_path.relative_to(root)
        dirs[:] = sorted(
            d for d in dirs if not is_ignored((rel_cur / d) if rel_cur != Path(".") else Path(d), True, gi_patterns)
        )
        for f in sorted(files):
            fpath = cur_path / f
            rel_f = (rel_cur / f) if rel_cur != Path(".") else Path(f)
            if is_ignored(rel_f, False, gi_patterns):
                continue
            if fpath.suffix.lower() not in TEXT_CONFIG_EXTS:
                continue

            raw = fpath.read_text(encoding="utf-8", errors="ignore")
            clean = redact_secrets(raw).strip()
            line_count = len(raw.splitlines())
            numbered = "\n".join(f"{idx:>4} | {ln}" for idx, ln in enumerate(clean.splitlines(), start=1))
            blocks.append(f'<file path="{rel_f.as_posix()}" lines="{line_count}">\n{numbered}\n</file>')

    return "\n\n".join(blocks) if blocks else "_No config or documentation files found._"


def count_csv_rows_binary(fpath: Path) -> int:
    newlines = 0
    with open(fpath, "rb") as bf:
        while chunk := bf.read(1024 * 1024):
            newlines += chunk.count(b"\n")
    return max(0, newlines - 1)


def summarize_xgboost_json(obj: dict) -> str:
    learner = obj.get("learner", {})
    version = obj.get("version", "unknown")
    feat_names = learner.get("feature_names", [])
    feat_types = learner.get("feature_types", [])
    objective = learner.get("objective", {}).get("name", "unknown")
    model_param = learner.get("learner_model_param", {})
    trees = learner.get("gradient_booster", {}).get("model", {}).get("trees", [])
    return (
        f"- **XGBoost Version:** `{version}` | **Objective:** `{objective}` | **Trees:** `{len(trees)}`\n"
        f"- **Model Params:** `{model_param}`\n"
        f"- **Feature Names ({len(feat_names)}):** `{feat_names}`\n"
        f"- **Feature Types:** `{feat_types[:10]}{'...' if len(feat_types) > 10 else ''}`"
    )


def summarize_data_files(root: Path, gi_patterns: list[str]) -> str:
    sections: list[str] = []
    data_exts = {".csv", ".json", ".parquet", ".sqlite", ".db"}

    for current, dirs, files in os.walk(root):
        cur_path = Path(current)
        rel_cur = cur_path.relative_to(root)
        dirs[:] = sorted(
            d for d in dirs if not is_ignored((rel_cur / d) if rel_cur != Path(".") else Path(d), True, gi_patterns)
        )
        for f in sorted(files):
            fpath = cur_path / f
            rel_f = (rel_cur / f) if rel_cur != Path(".") else Path(f)
            if is_ignored(rel_f, False, gi_patterns):
                continue
            ext = fpath.suffix.lower()
            if ext not in data_exts:
                continue

            stat = fpath.stat()
            mod = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
            size_kb = round(stat.st_size / 1024, 1)

            if ext == ".csv":
                try:
                    total_rows = count_csv_rows_binary(fpath)
                    read_kwargs = {"encoding": "utf-8-sig", "low_memory": False}
                    if size_kb > 15000:
                        read_kwargs["nrows"] = 5000
                    df = pd.read_csv(fpath, **read_kwargs)
                    dtype_summary = ", ".join(f"{col}:{dt}" for col, dt in df.dtypes.items())
                    null_counts = df.isna().sum()
                    null_summary = ", ".join(
                        f"{col}={cnt} ({cnt / max(1, len(df)) * 100:.1f}%)"
                        for col, cnt in null_counts.items()
                        if cnt > 0
                    ) or "None (0% nulls)"
                    sample = df.head(2).to_csv(index=False).strip()
                    sections.append(
                        f"### `{rel_f.as_posix()}` ({total_rows:,} rows x {len(df.columns)} cols | {size_kb} KB | Mod: {mod})\n"
                        f"- **Dtypes:** `{dtype_summary}`\n"
                        f"- **Nulls:** `{null_summary}`\n"
                        f"```csv\n{sample}\n```"
                    )
                except Exception as exc:
                    sections.append(f"### `{rel_f.as_posix()}` ({size_kb} KB | Mod: {mod}) — ERROR: `{exc}`")

            elif ext == ".parquet":
                try:
                    df = pd.read_parquet(fpath)
                    dtype_summary = ", ".join(f"{col}:{dt}" for col, dt in df.dtypes.items())
                    sample = df.head(2).to_csv(index=False).strip()
                    sections.append(
                        f"### `{rel_f.as_posix()}` ({len(df):,} rows x {len(df.columns)} cols | {size_kb} KB | Mod: {mod})\n"
                        f"- **Dtypes:** `{dtype_summary}`\n"
                        f"```csv\n{sample}\n```"
                    )
                except Exception as exc:
                    sections.append(f"### `{rel_f.as_posix()}` ({size_kb} KB | Mod: {mod}) — ERROR: `{exc}`")

            elif ext in {".sqlite", ".db"}:
                try:
                    with sqlite3.connect(fpath) as conn:
                        tables = conn.execute(
                            "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
                        ).fetchall()
                    schema_txt = "\n".join(f"-- {name}\n{sql};" for name, sql in tables) or "-- (no tables)"
                    sections.append(
                        f"### `{rel_f.as_posix()}` ({len(tables)} tables | {size_kb} KB | Mod: {mod})\n"
                        f"```sql\n{schema_txt}\n```"
                    )
                except Exception as exc:
                    sections.append(f"### `{rel_f.as_posix()}` ({size_kb} KB | Mod: {mod}) — ERROR: `{exc}`")

            elif ext == ".json":
                try:
                    with open(fpath, "r", encoding="utf-8") as jf:
                        obj = json.load(jf)
                    if isinstance(obj, dict) and "learner" in obj and "version" in obj:
                        sections.append(
                            f"### `{rel_f.as_posix()}` (XGBoost Model JSON | {size_kb} KB | Mod: {mod})\n"
                            + summarize_xgboost_json(obj)
                        )
                    elif size_kb <= 50:
                        pretty = redact_secrets(json.dumps(obj, indent=2))
                        sections.append(
                            f"### `{rel_f.as_posix()}` (Full JSON | {size_kb} KB | Mod: {mod})\n"
                            f"```json\n{pretty}\n```"
                        )
                    elif isinstance(obj, dict):
                        sections.append(
                            f"### `{rel_f.as_posix()}` (dict, {len(obj)} keys | {size_kb} KB | Mod: {mod})\n"
                            f"- **Top Keys:** `{list(obj.keys())[:20]}`"
                        )
                    elif isinstance(obj, list):
                        sections.append(
                            f"### `{rel_f.as_posix()}` (list, {len(obj)} items | {size_kb} KB | Mod: {mod})"
                        )
                except Exception as exc:
                    sections.append(f"### `{rel_f.as_posix()}` ({size_kb} KB | Mod: {mod}) — ERROR: `{exc}`")

    return "\n\n".join(sections) if sections else "_No data or model files found._"


def inspect_latest_log(root: Path, gi_patterns: list[str]) -> str:
    log_files: list[Path] = []
    for current, dirs, files in os.walk(root):
        cur_path = Path(current)
        rel_cur = cur_path.relative_to(root)
        dirs[:] = sorted(
            d for d in dirs if not is_ignored((rel_cur / d) if rel_cur != Path(".") else Path(d), True, gi_patterns)
        )
        for f in files:
            if f.endswith(".log"):
                rel_f = (rel_cur / f) if rel_cur != Path(".") else Path(f)
                if not is_ignored(rel_f, False, gi_patterns):
                    log_files.append(cur_path / f)

    if not log_files:
        return "_No `.log` files present in workspace._"

    latest = max(log_files, key=lambda p: p.stat().st_mtime)
    rel_latest = latest.relative_to(root).as_posix()
    tail_lines = redact_secrets(latest.read_text(encoding="utf-8", errors="ignore")).splitlines()[-40:]
    return f"**Latest Log (`{rel_latest}`, last {len(tail_lines)} lines):**\n```text\n" + "\n".join(tail_lines) + "\n```"


def dump_python_sources(root: Path, gi_patterns: list[str]) -> tuple[str, list[tuple[str, int, int]]]:
    blocks: list[str] = []
    token_stats: list[tuple[str, int, int]] = []

    for current, dirs, files in os.walk(root):
        cur_path = Path(current)
        rel_cur = cur_path.relative_to(root)
        dirs[:] = sorted(
            d for d in dirs if not is_ignored((rel_cur / d) if rel_cur != Path(".") else Path(d), True, gi_patterns)
        )
        for f in sorted(files):
            if not f.endswith(".py") or f == Path(__file__).name:
                continue
            fpath = cur_path / f
            rel_f = (rel_cur / f) if rel_cur != Path(".") else Path(f)
            if is_ignored(rel_f, False, gi_patterns):
                continue

            raw = fpath.read_text(encoding="utf-8", errors="ignore")
            clean = redact_secrets(raw).strip()
            line_count = len(clean.splitlines())
            est_tokens = len(clean) // 4
            token_stats.append((rel_f.as_posix(), line_count, est_tokens))

            numbered = "\n".join(f"{idx:>4} | {ln}" for idx, ln in enumerate(clean.splitlines(), start=1))
            blocks.append(f'<file path="{rel_f.as_posix()}" lines="{line_count}">\n{numbered}\n</file>')

    return "\n\n".join(blocks), token_stats


def main() -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gi_patterns = load_gitignore_patterns(BASE_DIR)

    overview_sec = build_overview_and_git()
    tree_sec = build_tree(BASE_DIR, gi_patterns)
    ast_sec = build_ast_architecture_map(BASE_DIR, gi_patterns)
    config_sec = inspect_env_and_configs(BASE_DIR, gi_patterns)
    data_sec = summarize_data_files(BASE_DIR, gi_patterns)
    log_sec = inspect_latest_log(BASE_DIR, gi_patterns)
    src_sec, token_stats = dump_python_sources(BASE_DIR, gi_patterns)

    # Top largest Python files by token budget
    total_py_tokens = sum(t for _, _, t in token_stats) or 1
    top_files = sorted(token_stats, key=lambda x: x[2], reverse=True)[:6]
    token_table = [
        "| File Path | Lines | Est. Tokens | Share of Code Context |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for path_str, n_lines, est_tok in top_files:
        pct = (est_tok / total_py_tokens) * 100
        token_table.append(f"| `{path_str}` | {n_lines:,} | ~{est_tok:,} | {pct:.1f}% |")

    md = [
        "# AI AGENT CONTEXT PACK — NBA LOGIC ENGINE",
        f"Generated: `{now}` | Root: `{BASE_DIR}`",
        "",
        "## Agent Instructions",
        "Use this dossier to audit architecture, trace data lineage, identify bugs/redundancies, and propose line-accurate refactors. All credentials and `.env` values are redacted.",
        "",
        "## 1. Project Overview & Git Status",
        overview_sec,
        "",
        "## 2. Directory Tree & Token Breakdown",
        "```text",
        tree_sec,
        "```",
        "",
        "### Top Python Files by Token Budget",
        "\n".join(token_table),
        "",
        "## 3. Static AST Architecture & Data I/O Lineage",
        ast_sec,
        "",
        "## 4. Config, Environment Keys & Repo Docs",
        config_sec,
        "",
        "## 5. Data & Model Schemas (Dtypes, Nulls & Sample Rows)",
        data_sec,
        "",
        "## 6. Recent Logs",
        log_sec,
        "",
        "## 7. Line-Numbered Python Source Code (Secret-Redacted)",
        src_sec,
    ]

    content = "\n\n".join(md) + "\n"
    OUTPUT_FILE.write_text(content, encoding="utf-8")
    est_tokens = len(content) // 4
    print(f"[+] Wrote {OUTPUT_FILE.name} ({round(len(content) / 1024, 1)} KB | ~{est_tokens:,} est. tokens)")


if __name__ == "__main__":
    main()