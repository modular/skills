# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Check that every ``max.*`` reference in the skills exists in MAX.

Run with the interpreter from the skill's own pixi environment:

    pixi run python check_skill_imports.py            # every skill
    pixi run python check_skill_imports.py <dir>      # one directory

Resolves each ``from max.x import y`` in the skills' Python files and
Python-fenced Markdown blocks against the installed MAX. Exits 1 if any
reference does not resolve.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import pathlib
import re
import sys

try:
    from max._core import __version__ as MAX_VERSION
except ImportError:
    MAX_VERSION = "unknown"

PY_FENCE = re.compile(
    r"^[ \t]*```(?:python|py)\b[^\n]*\n(.*?)^[ \t]*```",
    re.MULTILINE | re.DOTALL,
)

# Modules that raised on import, with the exception text. Reported as their
# own category so a broken optional dependency is not misread as a docs
# error.
_import_failures: dict[str, str] = {}


def _is_max_module(name: str) -> bool:
    return name == "max" or name.startswith("max.")


def _walkable(rel: pathlib.PurePath) -> bool:
    """Skip dotfiles and __pycache__ (including local .pixi envs)."""
    return not any(
        part.startswith(".") or part == "__pycache__" for part in rel.parts
    )


def exists(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ModuleNotFoundError, ValueError):
        return False
    except ImportError as exc:
        _import_failures.setdefault(module, str(exc))
        return False


def resolve_name(module: str, name: str) -> bool:
    if exists(f"{module}.{name}"):
        return True
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        _import_failures.setdefault(module, str(exc))
        return False
    except Exception:
        return False
    return hasattr(mod, name)


def _record(
    module: str,
    loc: str,
    fallback: str,
    fallbacks: list[str],
    import_errors: list[str],
) -> None:
    """Files an import failure as ``IMPORT-ERROR``, else appends a fallback.

    The fallback is appended to ``fallbacks`` when the module imported
    without error.
    """
    if module in _import_failures:
        reason = _import_failures[module]
        import_errors.append(
            f"{loc} module {module} failed to import: {reason}"
        )
    else:
        fallbacks.append(f"{loc} {fallback}")


def _extract_md_import_snippets(text: str) -> list[str]:
    """Pull ``max`` import statements out of Python-fenced Markdown blocks."""
    snippets: list[str] = []
    for match in PY_FENCE.finditer(text):
        body = match.group(1)
        # Allow documentation placeholders like ``from max.graph import ops, ...``
        # and ``from max.nn.kernels import ...``.
        cleaned = re.sub(r",\s*\.\.\.", "", body)
        cleaned = re.sub(r"\bimport\s+\.\.\.", "import *", cleaned)
        stmt_lines: list[str] = []
        in_paren = False
        for line in cleaned.splitlines():
            stripped = line.strip()
            if in_paren:
                stmt_lines.append(stripped)
                if ")" in stripped:
                    in_paren = False
            elif stripped.startswith(("from max", "import max")):
                stmt_lines.append(stripped)
                if "(" in stripped and ")" not in stripped:
                    in_paren = True
        if stmt_lines:
            snippets.append("\n".join(stmt_lines))
    return snippets


def _check_tree(
    tree: ast.AST,
    rel: pathlib.PurePath,
    *,
    fenced: bool,
    missing: list[str],
    unresolved: list[str],
    import_errors: list[str],
) -> int:
    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if not _is_max_module(node.module):
                continue
            checked += 1
            loc = f"{rel}: fenced" if fenced else f"{rel}:{node.lineno}:"
            if not exists(node.module):
                _record(
                    node.module,
                    loc,
                    f"module {node.module}",
                    missing,
                    import_errors,
                )
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                if not resolve_name(node.module, alias.name):
                    _record(
                        node.module,
                        loc,
                        f"{node.module}.{alias.name}",
                        unresolved,
                        import_errors,
                    )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_max_module(alias.name):
                    continue
                checked += 1
                loc = f"{rel}: fenced" if fenced else f"{rel}:{node.lineno}:"
                if not exists(alias.name):
                    _record(
                        alias.name,
                        loc,
                        f"module {alias.name}",
                        missing,
                        import_errors,
                    )
    return checked


def check(root: pathlib.Path) -> tuple[list[str], list[str], list[str], int]:
    missing: list[str] = []
    unresolved: list[str] = []
    import_errors: list[str] = []
    _import_failures.clear()
    checked = 0

    for path in sorted(root.rglob("*")):
        if path.suffix not in (".py", ".md"):
            continue
        rel = path.relative_to(root)
        if not _walkable(rel):
            continue
        text = path.read_text(errors="ignore")
        if path.suffix == ".md":
            for snippet in _extract_md_import_snippets(text):
                try:
                    tree = ast.parse(snippet)
                except SyntaxError as exc:
                    missing.append(f"{rel}: fenced syntax error: {exc}")
                    continue
                checked += _check_tree(
                    tree,
                    rel,
                    fenced=True,
                    missing=missing,
                    unresolved=unresolved,
                    import_errors=import_errors,
                )
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            missing.append(f"{rel}: syntax error: {exc}")
            continue
        checked += _check_tree(
            tree,
            rel,
            fenced=False,
            missing=missing,
            unresolved=unresolved,
            import_errors=import_errors,
        )
    return missing, unresolved, import_errors, checked


def main(argv: list[str]) -> int:
    default = pathlib.Path(__file__).resolve().parents[2]
    root = pathlib.Path(argv[1]) if len(argv) > 1 else default

    if not exists("max"):
        raise ModuleNotFoundError("No module named 'max'")

    missing, unresolved, import_errors, checked = check(root)
    print(f"MAX version: {MAX_VERSION}")
    print(f"references checked: {checked}")
    print(f"missing modules: {len(missing)}")
    for line in missing:
        print("  MISSING " + line)
    print(f"names not found on their module: {len(unresolved)}")
    for line in unresolved:
        print("  NAME " + line)
    print(f"modules that failed to import: {len(import_errors)}")
    for line in import_errors:
        print("  IMPORT-ERROR " + line)
    ok = not missing and not unresolved and not import_errors
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
