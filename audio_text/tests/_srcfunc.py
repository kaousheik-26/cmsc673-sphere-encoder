"""Test helpers: load ONE function (top-level or nested) from a source file without running the rest of the file.

Several audio_text scripts do all their work at import time (read fixed data dirs, write pages), and some useful
helpers are nested inside main(). load_func() parses the file with ast, compiles only the named function and
execs it in a namespace you provide (the globals / closure variables it needs).
run_script() execs a whole short script with string substitutions applied to its source (e.g. a fixed data dir
replaced by tmp_path); the file on disk is never modified.
Usage: from _srcfunc import load_func, run_script
"""
import ast
import os.path as osp

AUDIO_TEXT = osp.dirname(osp.dirname(osp.abspath(__file__)))


def _src(module_file):
    path = module_file if osp.isabs(module_file) else osp.join(AUDIO_TEXT, module_file)
    with open(path) as f:
        return f.read(), path


def load_func(module_file, name, namespace=None):
    """Return function `name` defined anywhere in module_file (first match, breadth-first), exec'd in namespace."""
    src, path = _src(module_file)
    tree = ast.parse(src)
    node = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if node is None:
        raise LookupError(f"{name} not found in {path}")
    node.decorator_list = []  # e.g. @torch.no_grad(): not needed for the tests
    mod = ast.Module(body=[node], type_ignores=[])
    ns = dict(namespace or {})
    exec(compile(mod, path, "exec"), ns)
    return ns[name]


def run_script(module_file, replace=None, namespace=None):
    """Exec the whole script module_file with source substitutions {old: new}; return its globals."""
    src, path = _src(module_file)
    for old, new in (replace or {}).items():
        assert old in src, f"{old!r} not in {path}"
        src = src.replace(old, new)
    ns = {"__name__": "__script_under_test__", "__file__": path}
    ns.update(namespace or {})
    exec(compile(src, path, "exec"), ns)
    return ns
