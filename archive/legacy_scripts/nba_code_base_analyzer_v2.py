#!/usr/bin/env python3
"""
NBA LOGIC ENGINE - WORKSPACE INVENTORY & DIRECTORY AUDITOR (DECOUPLED BUILD)
Analyzes all files in /home/configurehnv/WSL_Backups/nba_logic_engine/ and generates
WORKSPACE_INVENTORY_AUDIT.json and DIRECTORY_MAP.md for clean migration.
"""

import os
import json
import glob
import pandas as pd
import ast

# Re-routed to the new decoupled workspace
BASE_DIR = "/home/configurehnv/WSL_Backups/nba_logic_engine"
OUTPUT_JSON = os.path.join(BASE_DIR, "WORKSPACE_INVENTORY_AUDIT.json")
OUTPUT_MD = os.path.join(BASE_DIR, "DIRECTORY_MAP.md")

def analyze_python_file(file_path):
    """Parses Python files to extract functions, classes, and imported modules."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            tree = ast.parse(f.read(), filename=file_path)
        
        functions = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        classes = [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
        return {"functions": functions, "classes": classes}
    except Exception as e:
        return {"error": f"Failed to parse AST: {str(e)}"}

def analyze_csv_file(file_path):
    """Reads CSV files to extract column headers and total row counts."""
    try:
        df = pd.read_csv(file_path, nrows=5)
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            row_count = sum(1 for _ in f) - 1
        return {"columns": list(df.columns), "approx_rows": max(0, row_count)}
    except Exception as e:
        return {"error": f"Failed to parse CSV: {str(e)}"}

def analyze_json_file(file_path):
    """Extracts top-level keys and structure from JSON files."""
    try:
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        if size_mb > 50:  # Skip full load for massive files to avoid memory crash
            return {"note": f"Large JSON payload ({size_mb:.2f} MB), top keys skipped for performance"}
        
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
        
        if isinstance(data, dict):
            return {"type": "dict", "top_keys": list(data.keys())[:15], "total_keys": len(data)}
        elif isinstance(data, list):
            sample_keys = list(data[0].keys()) if len(data) > 0 and isinstance(data[0], dict) else []
            return {"type": "list", "record_count": len(data), "sample_item_keys": sample_keys}
        return {"type": type(data).__name__}
    except Exception as e:
        return {"error": f"Failed to parse JSON: {str(e)}"}

def execute_workspace_audit():
    print(f"🔍 Initiating Workspace Inventory Audit for: {BASE_DIR}")
    inventory = []

    for root, dirs, files in os.walk(BASE_DIR):
        # Exclude hidden git or venv directories
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for file in files:
            if file.endswith('.Zone.Identifier'):
                continue  # Skip stream metadata
            
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, BASE_DIR)
            file_size_kb = round(os.path.getsize(full_path) / 1024, 2)
            
            file_meta = {
                "relative_path": rel_path,
                "file_name": file,
                "size_kb": file_size_kb,
                "extension": os.path.splitext(file)[1].lower(),
                "details": {}
            }
            
            ext = file_meta["extension"]
            if ext == ".py":
                file_meta["details"] = analyze_python_file(full_path)
            elif ext == ".csv":
                file_meta["details"] = analyze_csv_file(full_path)
            elif ext == ".json":
                file_meta["details"] = analyze_json_file(full_path)
            
            inventory.append(file_meta)

    # Save JSON Report
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(inventory, f, indent=4)
    
    # Save Markdown Summary
    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write("# NBA LOGIC ENGINE - WORKSPACE INVENTORY DIRECTORY MAP\n\n")

        f.write("| Relative Path | Size (KB) | Type | Structure / Summary |\n")
        f.write("|---|---|---|---|\n")
        for item in inventory:
            details_str = str(item["details"]).replace("|", "-")
            if len(details_str) > 120:
                details_str = details_str[:117] + "..."
            f.write(f"| `{item['relative_path']}` | {item['size_kb']} | {item['extension']} | {details_str} |\n")

    print(f"✅ Audit Complete! Inventory saved to:\n - {OUTPUT_JSON}\n - {OUTPUT_MD}")

if __name__ == "__main__":
    execute_workspace_audit()