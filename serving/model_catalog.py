"""Single-source-of-truth model catalog loader for DGX Spark serving and sparkctl."""
import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_MANIFEST_PATH = os.path.join(_HERE, "models.json")


def load_catalog(path=_MANIFEST_PATH):
    """Load the model catalog dictionary from models.json."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


MODELS = load_catalog()
CO_PROFILES = {
    k: tuple(v["components"])
    for k, v in MODELS.items()
    if "components" in v
}
SINGLE_VALID = {k for k, v in MODELS.items() if "components" not in v}
VALID_MODELS = set(MODELS.keys())
FLOOR_GB = {k: v["floor_gb"] for k, v in MODELS.items()}


def active_models_for(model_key):
    """Return list of constituent model keys for a single or co-resident key."""
    if model_key in CO_PROFILES:
        return list(CO_PROFILES[model_key])
    if model_key in SINGLE_VALID:
        return [model_key]
    return []


def required_disk_gb(model_key):
    """Compute recommended Vast disk allocation in GB for a model key."""
    entry = MODELS[model_key]
    return max(int(entry.get("disk_min_gb", 120)), int(entry.get("size_gb", 40)) + 80)
