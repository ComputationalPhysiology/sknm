"""The agent skill in plugins/sknm: manifests, portability, and that everything the skill names
exists (sknm objects and their keyword arguments, string choices, membrane parameters, example
scripts, environment variables and repository links)."""

from __future__ import annotations

import ast
import importlib
import importlib.metadata
import inspect
import json
import re
import textwrap
import typing
from pathlib import Path
from typing import Any

import pytest
from packaging.version import Version

import sknm
import sknm.linalg
import sknm.membrane

ROOT = Path(__file__).resolve().parents[1]
REPO = "sknm"
OWNER = "ComputationalPhysiology"
SKILL_NAME = "sknm-simulation"
IMPORT_NAME = "sknm"
FORBIDDEN_TOOL_NAMES = ("AskUserQuestion", "TodoWrite", "Skill tool", "Agent tool", "subagent_type")
# One agent's tool names ("the Bash tool") and slash commands (`/plugin install`) mean nothing to
# another agent reading the same skill.
FORBIDDEN_PATTERNS = (
    r"\b(?:Task|Bash|Read|Write|Edit|Grep|Glob|WebFetch|WebSearch|NotebookEdit) tool\b",
    r"(?<![\w/.])/(?:plugin|skills|agents|mcp|hooks)\b",
)
# The first gotranx with every scheme the skill names (`rush_larsen_2`, `hybrid_rush_larsen_2`).
GOTRANX_SCHEMES_SINCE = Version("2.10")
MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
# Short forms the skill writes after `from sknm import presets, analysis, units`.
ALIASES = {
    "presets": "sknm.presets",
    "analysis": "sknm.analysis",
    "units": "sknm.units",
    "membrane": "sknm.membrane",
}
# What a name in a snippet refers to before any import: the package's own exports and the
# aliases above, so that inline code such as `Simulation(..., splitting="godunov")` is checked.
SNIPPET_NAMESPACE: dict[str, Any] = {
    **{name: getattr(sknm, name) for name in sknm.__all__ if name != "__version__"},
    **{alias: importlib.import_module(module) for alias, module in ALIASES.items()},
    "sknm": sknm,
}
# The example modules the skill calls into from a checkout (`bidomain.run`, `common.Setup`). The
# test configuration puts `examples/` on the path, and both import without dolfinx.
EXAMPLE_MODULES = ("bidomain", "common")
SNIPPET_NAMESPACE.update({name: importlib.import_module(name) for name in EXAMPLE_MODULES})
TRACKED_MODULES = (IMPORT_NAME, *EXAMPLE_MODULES)


def _is_tracked(obj: Any) -> bool:
    """Whether `obj` (a module, class or function) belongs to sknm or to an example module."""
    name = obj.__name__ if inspect.ismodule(obj) else getattr(obj, "__module__", None) or ""
    return name.split(".")[0] in TRACKED_MODULES


def _marketplace() -> dict:
    return json.loads(MARKETPLACE.read_text(encoding="utf-8"))


def _plugin_dir() -> Path:
    (entry,) = _marketplace()["plugins"]
    return (ROOT / entry["source"]).resolve()


def _skill_dir() -> Path:
    return _plugin_dir() / "skills" / SKILL_NAME


def _skill_files() -> list[Path]:
    return sorted(_skill_dir().glob("*.md"))


def _skill_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in _skill_files())


def _python_blocks(text: str) -> list[str]:
    # Blocks inside a list item are indented in the Markdown source.
    return [textwrap.dedent(b) for b in re.findall(r"```python\n(.*?)```", text, flags=re.S)]


def _inline_code(text: str) -> list[str]:
    without_blocks = re.sub(r"```.*?```", "", text, flags=re.S)
    # Inline code may wrap onto the next line in the Markdown source.
    return [" ".join(s.split()) for s in re.findall(r"`([^`]+)`", without_blocks)]


def _code_spans(text: str) -> list[str]:
    """Fenced code blocks and inline code: where the skill names API, commands and paths."""
    return re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S) + _inline_code(text)


def _frontmatter(text: str) -> dict[str, str]:
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    block = text.split("---\n", 2)[1]
    out = {}
    for line in block.splitlines():
        if line.strip():
            key, _, value = line.partition(":")
            out[key.strip()] = value.strip()
    return out


# --- Manifests and portability ---------------------------------------------------------------


def test_marketplace_manifest():
    data = _marketplace()
    assert data["name"] == REPO
    assert data["owner"]["name"]
    (entry,) = data["plugins"]
    assert entry["name"] == REPO
    assert entry["source"] == f"./plugins/{REPO}"
    assert (_plugin_dir() / ".claude-plugin" / "plugin.json").is_file()


def test_plugin_manifest_has_no_version():
    """Without a version, plugin installs follow the repository's commits; a version would hold
    users on it until someone remembers to change it at release."""
    plugin = json.loads(
        (_plugin_dir() / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
    )
    assert plugin["name"] == REPO
    assert "version" not in plugin
    (entry,) = _marketplace()["plugins"]
    assert "version" not in entry


def test_skill_frontmatter_is_portable_and_small():
    text = (_skill_dir() / "SKILL.md").read_text(encoding="utf-8")
    meta = _frontmatter(text)
    assert set(meta) <= {"name", "description", "license", "metadata"}, set(meta)
    assert meta["name"] == SKILL_NAME
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", meta["name"]) and len(meta["name"]) <= 64
    assert 0 < len(meta["description"]) <= 1024
    assert len(text.splitlines()) < 500
    assert (_skill_dir() / "gotchas.md").is_file()


def test_skill_portable_wording():
    text = _skill_text()
    hits = [name for name in FORBIDDEN_TOOL_NAMES if name in text]
    hits += [m.group(0) for pattern in FORBIDDEN_PATTERNS for m in re.finditer(pattern, text)]
    assert not hits, f"agent-specific tool names or commands in the skill: {hits}"


def test_skill_checks_this_checkout():
    """The skill is read from this checkout, so the API it is checked against must be this
    checkout's too, not another installation of sknm that happens to be importable."""
    assert Path(sknm.__file__).resolve().is_relative_to(ROOT / "src"), (
        f"sknm is imported from {sknm.__file__}, not from {ROOT / 'src'}; install this checkout"
    )


def test_skill_relative_links_resolve():
    for path in _skill_files():
        for target in re.findall(r"\]\(([^)\s#]+)(?:#[^)]*)?\)", path.read_text(encoding="utf-8")):
            if re.match(r"[a-z]+:", target):
                continue
            assert (path.parent / target).exists(), f"{path.name}: broken link {target}"


def test_skill_repo_links_exist():
    """Every link to a file in this repository on GitHub points to a file that exists."""
    pattern = rf"github\.com/{OWNER}/{REPO}/(?:blob|tree)/main/([^)\s>#`]+)"
    paths = set(re.findall(pattern, _skill_text()))
    missing = sorted(p for p in paths if not (ROOT / p.rstrip("/")).exists())
    assert not missing, f"links to files that do not exist: {missing}"


def test_skill_repo_paths_exist():
    """Every backticked path into the repository (`examples/...`, `tools/...`, a figure script)
    exists."""
    names = set()
    for span in _code_spans(_skill_text()):
        names |= set(re.findall(r"(?<![\w/.-])((?:examples|tools|tests)/[\w./-]*\w)", span))
        names |= {f"examples/{s}" for s in re.findall(r"(?<![\w/])(fig\d\d_\w+\.py)", span)}
        # The bundled models' sources at the repository root (a path such as `models/x.ode`, or
        # `my_model.ode`, is the user's own).
        names |= {
            s for s in re.findall(r"(?<![\w/.-])(\w+\.ode)\b", span) if not s.startswith("my_")
        }
    assert names, "the skill should name example scripts"
    # Folders the scripts write into (`examples/figures/`, `examples/results/`) are git-ignored
    # and need not exist in a fresh clone.
    ignored = [
        line.strip().rstrip("/")
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if "/" in line and not line.startswith("#")
    ]
    missing = sorted(n for n in names if not (ROOT / n).exists() and n.rstrip("/") not in ignored)
    assert not missing, f"paths that do not exist: {missing}"


def test_skill_environment_variables_exist():
    """Every `SKNM_*` variable the skill sets is one the examples read."""
    named = set(re.findall(r"\bSKNM_[A-Z_]+\b", _skill_text()))
    assert named, "the skill should name the examples' environment variables"
    source = (ROOT / "examples" / "common.py").read_text(encoding="utf-8")
    missing = sorted(n for n in named if f'"{n}"' not in source)
    assert not missing, f"environment variables the examples do not read: {missing}"


# --- Names, signatures and choices -----------------------------------------------------------


def _resolve(dotted: str) -> Any:
    head, *rest = dotted.split(".")
    if head in ALIASES:
        parts = ALIASES[head].split(".") + rest
    elif head in SNIPPET_NAMESPACE and head not in ("sknm", *EXAMPLE_MODULES):
        parts = ["sknm", head, *rest]
    else:
        parts = [head, *rest]
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for attr in parts[i:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(dotted)


def test_skill_package_names_resolve():
    """Every dotted name the skill writes in code (`sknm.X`, `presets.X`, `Simulation.run`,
    `Variant.KNM`, ...) exists."""
    heads = "|".join(sorted(set(SNIPPET_NAMESPACE) | set(ALIASES), key=len, reverse=True))
    pattern = rf"(?<![\w/.-])((?:{heads})(?:\.[A-Za-z_]\w*)+)"
    names = {n for span in _code_spans(_skill_text()) for n in re.findall(pattern, span)}
    # `common.py` and `bidomain.py` are file names, not attributes.
    names = {n for n in names if not n.endswith(".py")}
    assert names, f"the skill should name {IMPORT_NAME} objects"
    bad = []
    for name in sorted(names):
        try:
            _resolve(name)
        except (ImportError, AttributeError):
            bad.append(name)
    assert not bad, f"unknown {IMPORT_NAME} names: {bad}"


def _snippets() -> list[tuple[str, ast.Module]]:
    """The skill's Python: every fenced block, and every inline span that parses as Python and
    calls something."""
    out = []
    text = _skill_text()
    for block in _python_blocks(text):
        out.append((block, ast.parse(block)))  # a block that does not parse fails here
    for span in _inline_code(text):
        try:
            tree = ast.parse(span)
        except SyntaxError:
            continue
        # A call or an import, or an attribute read from a name such as `sim.t` or
        # `result.u_e`; not a bare word or a dotted file name.
        if any(isinstance(n, (ast.Call, ast.ImportFrom, ast.Import)) for n in ast.walk(tree)) or (
            any(isinstance(n, ast.Attribute) for n in ast.walk(tree)) and not span.endswith(".py")
        ):
            out.append((span, tree))
    return out


# Names the skill uses for instances without always showing where they come from.
CONVENTIONAL_INSTANCES = {
    "sim": sknm.Simulation,
    "network": sknm.CellNetwork,
    "recorder": sknm.analysis.ActivationRecorder,
    "result": sknm.Result,
}


class _Checker(ast.NodeVisitor):
    """Track what names refer to (imports, and variables assigned a class instance), and check
    every call to an sknm callable against its signature and its string choices, and every
    attribute read from an sknm instance."""

    def __init__(self) -> None:
        self.env: dict[str, Any] = dict(SNIPPET_NAMESPACE)
        self.env.update({k: _Instance(v) for k, v in CONVENTIONAL_INSTANCES.items()})
        self.problems: list[str] = []
        self.calls = 0

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and node.module.split(".")[0] in TRACKED_MODULES:
            module = importlib.import_module(node.module)
            for alias in node.names:
                try:
                    self.env[alias.asname or alias.name] = getattr(module, alias.name)
                except AttributeError:
                    self.problems.append(f"from {node.module} import {alias.name}: no such name")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] in TRACKED_MODULES:
                self.env[alias.asname or alias.name.split(".")[0]] = importlib.import_module(
                    alias.name.split(".")[0]
                )

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        cls = None
        if isinstance(node.value, ast.Call):
            target = self._lookup(node.value.func)
            if inspect.isclass(target):
                cls = target
            elif callable(target) and not isinstance(target, _Instance) and _is_tracked(target):
                cls = _return_class(target)
        for name in node.targets:
            if isinstance(name, ast.Name):
                # A name rebound to something untracked no longer means what it did.
                if cls is None:
                    self.env.pop(name.id, None)
                else:
                    self.env[name.id] = _Instance(cls)

    def _lookup(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Name):
            return self.env.get(node.id)
        if isinstance(node, ast.Attribute):
            base = self._lookup(node.value)
            if base is None:
                return None
            cls = base.cls if isinstance(base, _Instance) else base
            if not _is_tracked(cls):
                return None
            try:
                return getattr(cls, node.attr)
            except AttributeError:
                if isinstance(base, _Instance) and node.attr in _instance_fields(cls):
                    return None  # an instance attribute, such as an array the skill reads
                self.problems.append(f"{ast.unparse(node)}: no attribute {node.attr}")
                return None
        return None

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.generic_visit(node)
        base = self._lookup(node.value)
        if isinstance(base, _Instance) and not hasattr(base.cls, node.attr):
            if node.attr not in _instance_fields(base.cls):
                self.problems.append(f"{ast.unparse(node)}: {base.cls.__name__} has no {node.attr}")

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        target = self._lookup(node.func)
        if target is None or not callable(target) or isinstance(target, _Instance):
            return
        if not _is_tracked(target):
            return
        self.calls += 1
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            return
        params = signature.parameters
        takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
        for kw in node.keywords:
            if kw.arg is None:
                continue
            if kw.arg not in params and not takes_any:
                self.problems.append(f"{ast.unparse(node)}: no keyword argument {kw.arg!r}")
            elif isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                problem = _check_choice(target, kw.arg, kw.value.value)
                if problem:
                    self.problems.append(f"{ast.unparse(node)}: {problem}")
        if getattr(target, "__name__", "") == "set_parameter" and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and first.value not in _membrane_parameters():
                self.problems.append(f"{ast.unparse(node)}: no membrane parameter {first.value!r}")
        if target is getattr(sknm.Simulation, "run", None):
            for kw in node.keywords:
                if kw.arg == "record" and isinstance(kw.value, (ast.Tuple, ast.List)):
                    for element in kw.value.elts:
                        if isinstance(element, ast.Constant) and element.value not in _recordable():
                            self.problems.append(
                                f"{ast.unparse(node)}: cannot record {element.value!r}"
                            )


class _Instance:
    def __init__(self, cls: type) -> None:
        self.cls = cls


def _instance_attributes(cls: type) -> set[str]:
    """Public attributes a class's `__init__` assigns (`self.x = ...`)."""
    try:
        source = textwrap.dedent(inspect.getsource(cls.__init__))
    except (TypeError, OSError):
        return set()
    return {n for n in re.findall(r"self\.(\w+)\s*[:=]", source) if not n.startswith("_")}


def _instance_fields(cls: type) -> set[str]:
    """What an instance has beyond its class's attributes: dataclass fields and attributes its
    `__init__` assigns."""
    return set(getattr(cls, "__dataclass_fields__", {})) | _instance_attributes(cls)


def _return_class(function: Any) -> type | None:
    """The tracked class a function is annotated to return (`presets.hipsc_conduction_path`
    returns a `ConductionPath`), so that attributes of its result can be checked."""
    try:
        returned = typing.get_type_hints(function).get("return")
    except Exception:  # an annotation that does not resolve outside its module
        return None
    return returned if inspect.isclass(returned) and _is_tracked(returned) else None


def _recordable() -> set[str]:
    """What `Simulation.run(record=...)` accepts with the bundled models: the membrane
    potential, the extracellular potential, and any membrane state."""
    names = {"v", "u_e"}
    for module in (sknm.membrane.base_model_IM, sknm.membrane.PBM):
        names |= set(module.state)
    return names


def _membrane_parameters() -> set[str]:
    """The parameters of the bundled membrane models, the ones the skill stimulates through."""
    names = set(sknm.membrane.base_model_IM.parameter) | set(sknm.membrane.PBM.parameter)
    fhn = sknm.membrane.fitzhugh_nagumo()
    for name in ("stim_amplitude",):
        fhn.parameter_index(name)  # raises if FitzHugh-Nagumo lost it
        names.add(name)
    return names


def _scheme_names() -> set[str]:
    """The installed gotranx's schemes. Raises `ImportError` without a gotranx recent enough
    to have every scheme the skill names, so that an old one skips the check instead of failing
    it."""
    import gotranx.schemes

    if Version(importlib.metadata.version("gotranx")) < GOTRANX_SCHEMES_SINCE:
        raise ImportError(f"gotranx older than {GOTRANX_SCHEMES_SINCE}")
    return {s.name for s in gotranx.schemes.Scheme}


def _check_choice(target: Any, keyword: str, value: str) -> str | None:
    """The string choices the skill passes by keyword: model variant, solver, splitting and
    membrane scheme."""
    if keyword == "variant":
        allowed = {v.value for v in sknm.Variant}
    elif keyword == "solver":
        try:
            sknm.linalg.as_solver(value)
        except (ValueError, KeyError):
            return f"solver={value!r} is not a solver"
        return None
    elif keyword == "splitting":
        from sknm.simulation import Splitting

        allowed = set(Splitting.__args__)
    elif keyword == "scheme":
        try:
            allowed = _scheme_names()
        except ImportError:  # no gotranx, or one without the newer schemes (Python 3.11)
            return None
    else:
        return None
    return None if value in allowed else f"{keyword}={value!r} is not one of {sorted(allowed)}"


def test_skill_python_uses_existing_api():
    """Every import, attribute, keyword argument, string choice and membrane parameter the
    skill's Python uses exists."""
    problems = []
    calls = 0
    for source, tree in _snippets():
        checker = _Checker()
        checker.visit(tree)
        problems += [f"{p}  [in: {source.strip().splitlines()[0][:60]}]" for p in checker.problems]
        calls += checker.calls
    assert calls, "the skill should show calls into sknm"
    assert not problems, "\n".join(problems)


def test_skill_scheme_names_exist():
    """Every gotranx scheme the skill names in code (`--scheme X`, `scheme="X"`, `Scheme.X`, or
    on its own, as in `rush_larsen_2`) exists in the installed gotranx (skipped without a gotranx
    that has them all, which needs Python 3.12)."""
    pytest.importorskip("gotranx", minversion=str(GOTRANX_SCHEMES_SINCE))
    names = set()
    for span in _code_spans(_skill_text()):
        names |= set(re.findall(r"--scheme[ =]([a-z_0-9]+)", span))
        names |= set(re.findall(r"scheme=\"([a-z_0-9]+)\"", span))
        names |= set(re.findall(r"Scheme\.([a-z_0-9]+)", span))
    for span in _inline_code(_skill_text()):
        if re.fullmatch(r"[a-z_0-9]*(?:rush_larsen|euler)[a-z_0-9]*", span):
            names.add(span)
    assert names, "the skill should name gotranx schemes"
    missing = sorted(names - _scheme_names())
    assert not missing, f"unknown gotranx schemes: {missing}"


def test_skill_string_choices_exist():
    """Every `variant=`, `solver=`, `splitting=` or `scheme=` string the skill writes on its own in
    inline code (`solver="cg"`) is a valid choice."""
    found = []
    for span in _inline_code(_skill_text()):
        for keyword, value in re.findall(r"\b(variant|solver|splitting|scheme)=\"(\w+)\"", span):
            found.append((keyword, value))
    assert found, "the skill should name string choices"
    problems = [p for k, v in found if (p := _check_choice(None, k, v))]
    assert not problems, problems
