"""Load declarative settings only; never evaluate expressions or Python tags."""
import math

import yaml

from econ_interp.shared.paths import package_root


class DataLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Configuration keys must be unique strings: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


DataLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def validate_data(value, ancestors=frozenset()):
    """Reject recursive aliases, nonfinite numbers and non-JSON YAML types."""
    if isinstance(value, (dict, list)):
        if id(value) in ancestors:
            raise ValueError("Recursive configuration alias")
        ancestors = ancestors | {id(value)}
        if isinstance(value, dict) and any(not isinstance(k, str) for k in value):
            raise ValueError("Configuration keys must be strings")
        for item in value.values() if isinstance(value, dict) else value:
            validate_data(item, ancestors)
    elif type(value) not in (str, int, float, bool, type(None)):
        raise ValueError("Configuration must contain only JSON-compatible data")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite configuration value")


def parse_data(raw):
    try:
        value = yaml.load(raw, Loader=DataLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid declarative YAML/JSON configuration") from exc
    validate_data(value)
    return value


def system_defaults():
    value = parse_data((package_root() / "config/runtime/system-defaults.yaml").read_text())
    if set(value) != {"schema_version", "enabled_steps", "additional_model_configs",
                       "parallel", "fleet", "upload", "capture"} or value["schema_version"] != 1:
        raise ValueError("Unsupported system-defaults configuration")
    if not value["enabled_steps"] or any(type(v) is not bool for v in value["enabled_steps"].values()):
        raise ValueError("Execution switches must be booleans")
    return value
