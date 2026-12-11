"""Single-pass deployment-variable expansion for dataset YAML files."""

import os
import re

import yaml


_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_environment(value, *, where):
    """Expand ``${NAME}`` values once; leave other dollar signs untouched."""
    if isinstance(value, dict):
        return {
            key: expand_environment(item, where=where)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [expand_environment(item, where=where) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match):
        name = match.group(1)
        if name not in os.environ:
            raise ValueError(f"Undefined environment variable {name!r} in {where}")
        return os.environ[name]

    return _ENV_REFERENCE.sub(replace, value)


def load_dataset_yaml(path):
    """Expand a YAML source once, then parse it with the safe loader."""
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    expanded = expand_environment(source, where=os.fspath(path))
    return yaml.safe_load(expanded) or {}


def resolve_dataset_path(value, base_dir):
    """Resolve an already-expanded path against its owning YAML directory."""
    path = os.path.expanduser(os.fspath(value))
    if not os.path.isabs(path):
        path = os.path.join(base_dir, path)
    return os.path.normpath(path)


def resolve_include_path(value, base_dir):
    """Resolve an already-expanded include path or inline path list."""
    if isinstance(value, (list, tuple)):
        return [resolve_include_path(item, base_dir) for item in value]
    return resolve_dataset_path(value, base_dir)
