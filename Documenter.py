import os
import fnmatch

# ==============================
# CONFIGURATION
# ==============================

ROOT_DIRECTORY = "sovereign_agent"
OUTPUT_FILE = "project_snapshot.md"

ALLOWED_EXTENSIONS = {".py", ".json", ".yaml", ".yml"}

# Folders to completely ignore
EXCLUDED_DIRECTORIES = {
    "runs",
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
}

# Exact filenames to ignore
EXCLUDED_FILES = {
    "secrets.py",
    "config_local.py",
}

# Wildcard filename patterns to ignore
EXCLUDED_PATTERNS = {
    "*.env",
    "test_*.py"
}

# Relative paths to ignore (from ROOT_DIRECTORY)
EXCLUDED_PATHS = {
    'ui\\app.py',
    "app.py",
    "agents\\optimizer.py",
    "agents\\failure_analyzer.py",
    "core\\orchestrator.py",
    "evaluation\\evaluator.py",
    "execution\\harness_builder.py",
    "tasks\\task_bank.json",
    "learning\\result_template.py",
    "main.py",
    "demo_all.py",
    "memory\\baseline_backup.json",
    "memory\\default_strategy_memory.json",
    "memory\\performance_stats.json"

    
}

# ==============================
# FILTERING HELPERS
# ==============================

def is_allowed_file(filename):
    _, ext = os.path.splitext(filename)
    return ext.lower() in ALLOWED_EXTENSIONS


def should_exclude_dir(dirname):
    return dirname in EXCLUDED_DIRECTORIES


def should_exclude_file(filename):
    if filename in EXCLUDED_FILES:
        return True

    for pattern in EXCLUDED_PATTERNS:
        if fnmatch.fnmatch(filename, pattern):
            return True

    return False


def should_exclude_path(relative_path):
    return any(relative_path.startswith(path) for path in EXCLUDED_PATHS)


def should_include_file(filename, relative_path):
    return (
        is_allowed_file(filename)
        and not should_exclude_file(filename)
        and not should_exclude_path(relative_path)
    )


def detect_language(filename):
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".py":
        return "python"
    elif ext == ".json":
        return "json"
    elif ext in {".yaml", ".yml"}:
        return "yaml"
    return ""


# ==============================
# DIRECTORY TREE GENERATION
# ==============================

def generate_directory_tree(root_dir):
    tree_lines = []
    root_dir = os.path.abspath(root_dir)

    for root, dirs, files in os.walk(root_dir):
        # Prevent descending into excluded folders
        dirs[:] = [d for d in dirs if not should_exclude_dir(d)]

        level = root.replace(root_dir, "").count(os.sep)
        indent = "│   " * level
        folder_name = os.path.basename(root)

        if level == 0:
            tree_lines.append(folder_name or root_dir)
        else:
            tree_lines.append(f"{indent}├── {folder_name}/")

        sub_indent = "│   " * (level + 1)

        for file in files:
            full_path = os.path.join(root, file)
            relative_path = os.path.relpath(full_path, root_dir)

            if should_include_file(file, relative_path):
                tree_lines.append(f"{sub_indent}└── {file}")

    return "\n".join(tree_lines)


# ==============================
# MAIN SNAPSHOT GENERATOR
# ==============================

def main():
    root_dir = os.path.abspath(ROOT_DIRECTORY)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:

        out.write("# Project Snapshot\n\n")
        out.write("Generated automatically for LLM ingestion.\n\n")

        # ==============================
        # PROJECT STRUCTURE
        # ==============================
        out.write("## Project Structure\n\n")
        out.write("```\n")
        out.write(generate_directory_tree(root_dir))
        out.write("\n```\n\n")

        # ==============================
        # FILE CONTENTS
        # ==============================
        out.write("## File Contents\n\n")

        for root, dirs, files in os.walk(root_dir):
            dirs[:] = [d for d in dirs if not should_exclude_dir(d)]

            for file in files:
                full_path = os.path.join(root, file)
                relative_path = os.path.relpath(full_path, root_dir)

                if should_include_file(file, relative_path):

                    language = detect_language(file)

                    print(f"Processing: {relative_path}")

                    out.write("---\n\n")
                    out.write(f"### File: `{relative_path}`\n\n")
                    out.write(f"```{language}\n")

                    try:
                        with open(full_path, "r", encoding="utf-8") as f:
                            out.write(f.read())
                    except Exception as e:
                        out.write(f"[ERROR READING FILE: {e}]")

                    out.write("\n```\n\n")

    print(f"\n✅ Snapshot created: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
