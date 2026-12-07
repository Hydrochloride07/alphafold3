"""Load measured SM80 BF16 Grid configurations by AF3 bucket and head shape."""

import ast
import json
from pathlib import Path


TABLE_PATH = Path(__file__).with_name("grid_triattn_a100_autotune.json")
ARCHITECTURE = "sm80"
HEADS = 4
DEPTHS = (16, 32)


def default_buckets():
    source = Path(__file__).resolve().parents[1] / "run_alphafold.py"
    for statement in ast.parse(source.read_text()).body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_BUCKETS" for target in statement.targets
        ):
            return tuple(map(int, ast.literal_eval(statement.value.args[1])))
    raise ValueError(f"Default AF3 buckets were not found in {source}")


def load_table(path=TABLE_PATH):
    table = json.loads(Path(path).read_text())
    if table["version"] != 1 or table["architecture"] != ARCHITECTURE or table["dtype"] != "bfloat16":
        raise ValueError(f"Incompatible Grid autotune table {path}")
    entries = {}
    for entry in table["entries"]:
        key = (entry["bucket"], entry["heads"], entry["depth"])
        if key in entries:
            raise ValueError(f"Duplicate Grid autotune key {key} in {path}")
        entries[key] = entry["configuration"]
    return entries
