"""Read an experiment .ini file into a nested dict, the way PufferLib does.

PufferLib fills every key an experiment file leaves out from its own
config/default.ini, so the same happens here: the default file of the PufferLib
checkout on PYTHONPATH is read first and the experiment file second. Values go
through ast.literal_eval, so `100_000` becomes an int and `None` becomes None.
Anything that is not a Python literal stays a string.
"""
from __future__ import annotations

import ast
import configparser
from pathlib import Path
from typing import Any


def load_config(config_path: Path) -> dict[str, Any]:
    """Return {section: {key: value}} plus the [base] keys at the top level."""
    import pufferlib

    default = Path(pufferlib.__file__).resolve().parents[1] / "config" / "default.ini"
    paths = [default, Path(config_path)]
    parser = configparser.ConfigParser()
    assert parser.read(paths) == [str(p) for p in paths], f"cannot read {paths}"
    result: dict[str, Any] = {}
    for section in parser.sections():
        result[section] = {}
        for key, raw in parser[section].items():
            try:
                value = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                value = raw
            result[section][key] = value
    # PufferLib flattens [base] into the top-level argument dictionary.
    result.update(result["base"])
    result["env_name"] = result["base"]["env_name"]
    return result
