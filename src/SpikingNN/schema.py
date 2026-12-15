"""
JSON Schema validation for SpikingNN configuration files.

This module provides validation for network and simulation configurations
using JSON Schema. It ensures that configuration files meet the required
format and constraints before being used by the simulation engine.
"""

import math

import jsonschema


class ConfigurationError(Exception):
    """
    Raised when a configuration file fails validation.
    
    Attributes:
        message: Human-readable error message
        path: JSON path to the invalid field
        schema_path: Path in the schema that failed
    """
    def __init__(self, message: str, path: tuple = None, schema_path: tuple = None):
        super().__init__(message)
        self.message = message
        self.path = path
        self.schema_path = schema_path


class ValidationError(Exception):
    """
    Raised when signal parameters are invalid.
    
    Attributes:
        message: Human-readable error message
        field: The invalid field name
    """
    def __init__(self, message: str, field: str = None):
        super().__init__(message)
        self.message = message
        self.field = field


class SimulationError(Exception):
    """
    Raised when a simulation encounters a runtime error.
    
    Attributes:
        message: Human-readable error message
        timestep: The timestep where the error occurred (if known)
    """
    def __init__(self, message: str, timestep: int = None):
        super().__init__(message)
        self.message = message
        self.timestep = timestep


AFFERENT_SCHEMA = {
    "type": "object",
    "properties": {
        **{name: {"type": "number", "exclusiveMinimum": 0}
           for name in ("L_th", "F_th", "p_v")},
        **{name: {"type": "number"}
           for name in ("k_v", "k_dI", "k_dII", "k_nI", "k_nII", "k_f", "const_I", "const_II")},
    },
    "additionalProperties": False,
}


SCHEMA = {
    "type": "object",
    "properties": {
        "system_type": {
            "type": "string",
            "enum": ["onlynet", "fullsys"],
            "description": "Type of system to simulate: 'onlynet' for network only, 'fullsys' for network with limbs"
        },
        "network": {
            "type": "object",
            "properties": {
                "neuron_count": {"type": "integer", "minimum": 1},
                "neuron_types": {"type": "array", "items": {"type": "string"}},
                "neuron_params": {
                    "type": "object",
                    "properties": {
                        name: {"type": "array", "items": {"type": "number"}}
                        for name in ("a", "b", "c", "d")
                    },
                    "additionalProperties": False
                },
                "connectivity": {"type": "array", "items": {"type": "array"}},
                "weights": {"type": "array", "items": {"type": "array"}},
                "tau_syn": {"type": "array", "items": {"type": "array"}},
                "input_size": {"type": "integer", "minimum": 1},
                "output_size": {"type": "integer", "minimum": 1},
                "afferent_size": {"type": "integer", "minimum": 0},
                "Q_app": {"type": "array", "items": {"type": "array"}},
                "Q_aff": {"type": "array", "items": {"type": "array"}},
                "P": {"type": "array", "items": {"type": "array"}}
            },
            "required": ["neuron_count"],
            "additionalProperties": False
        },
        "simulation": {
            "type": "object",
            "properties": {
                "dt": {"type": "number", "minimum": 0.001},
                "duration": {"type": "number", "exclusiveMinimum": 0},
                "record_traces": {"type": "boolean"},
                "input_currents": {
                    "type": "array",
                    "items": {"$ref": "#/properties/simulation/properties/input_current"}
                },
                "input_current": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["constant", "sine", "square", "ramp", "noise"]},
                        "amplitude": {"oneOf": [
                            {"type": "number"},
                            {"type": "array", "minItems": 1, "items": {"type": "number"}}
                        ]},
                        "frequency": {"type": "number", "minimum": 0},
                        "phase": {"type": "number"},
                        "duty": {"type": "number", "minimum": 0, "maximum": 1},
                        "noise": {
                            "type": "object",
                            "properties": {
                                "mean": {"type": "number"},
                                "std": {"type": "number", "minimum": 0},
                                "seed": {"type": "integer", "minimum": 0}
                            },
                            "additionalProperties": False
                        },
                        "neurons": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                        "amplitude_range": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": "Range [min, max] for parameter sweep"
                        },
                        "frequency_range": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": "Range [min, max] for parameter sweep"
                        }
                    },
                    "required": ["type", "amplitude"]
                }
            },
            "required": ["dt", "duration"],
            "not": {"required": ["input_current", "input_currents"]},
            "additionalProperties": False
        },
        "limbs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "mechanics": {
                        "type": "object",
                        "properties": {
                            "mass": {"type": "number", "minimum": 0},
                            "length": {"type": "number", "minimum": 0},
                            "viscosity": {"type": "number", "minimum": 0},
                            "gravity": {"type": "number", "exclusiveMinimum": 0},
                            "q0": {"type": "number"},
                            "w0": {"type": "number"},
                            "tendon_a1": {"type": "number", "minimum": 0},
                            "tendon_a2": {"type": "number", "minimum": 0}
                        }
                    },
                    "flexor": {
                        "type": "object",
                        "properties": {
                            "w": {"type": "number", "minimum": 0},
                            "N": {"type": "number", "minimum": 1},
                            "A": {"type": "number", "minimum": 0},
                            "tau_c": {"type": "number", "minimum": 0},
                            "tau_1": {"type": "number", "minimum": 0},
                            "m": {"type": "number", "exclusiveMinimum": 0},
                            "k": {"type": "number", "exclusiveMinimum": 0}
                        }
                    },
                    "afferents": {
                        "type": "object",
                        "properties": {side: AFFERENT_SCHEMA for side in ("flexor", "extensor")},
                        "additionalProperties": False
                    },
                    "extensor": {
                        "type": "object",
                        "properties": {
                            "w": {"type": "number", "minimum": 0},
                            "N": {"type": "number", "minimum": 1},
                            "A": {"type": "number", "minimum": 0},
                            "tau_c": {"type": "number", "minimum": 0},
                            "tau_1": {"type": "number", "minimum": 0},
                            "m": {"type": "number", "exclusiveMinimum": 0},
                            "k": {"type": "number", "exclusiveMinimum": 0}
                        }
                    }
                }
            }
        },
        "output_files": {
            "type": "array",
            "items": {"type": "string"},
            "description": "List of output file paths to save results (CSV format)"
        }
    },
    "required": ["system_type", "network", "simulation"],
    "additionalProperties": False
}


def validate_config(config: dict) -> None:
    """
    Validate a configuration dictionary against the SpikingNN schema.
    
    Args:
        config: Configuration dictionary to validate
        
    Raises:
        ConfigurationError: If the configuration is invalid
    """
    try:
        jsonschema.validate(config, SCHEMA)
    except jsonschema.ValidationError as e:
        raise ConfigurationError(
            message=f"Invalid configuration: {e.message}",
            path=e.absolute_path,
            schema_path=e.absolute_schema_path
        ) from e

    network = config["network"]
    for name, values in network.get("neuron_params", {}).items():
        path = ("network", "neuron_params", name)
        if len(values) != network["neuron_count"]:
            raise ConfigurationError(
                f"{name} must contain one value per neuron ({network['neuron_count']})", path=path
            )
        if not all(math.isfinite(value) for value in values):
            raise ConfigurationError(f"{name} must contain finite values", path=path)

    if config["system_type"] == "fullsys":
        limbs = config.get("limbs", [])
        if not limbs:
            raise ConfigurationError("fullsys requires at least one limb", path=("limbs",))
        seen = set()
        for i, limb in enumerate(limbs):
            name = limb.get("name", f"limb_{i}")
            if name in seen:
                raise ConfigurationError(
                    f"Duplicate limb name: {name}", path=("limbs", i, "name")
                )
            seen.add(name)
            # JSON parsers can accept NaN/Infinity; reject them for new fields too.
            groups = [("mechanics", {"gravity"}), ("flexor", {"N", "m", "k"}),
                      ("extensor", {"N", "m", "k"})]
            for section, keys in groups:
                for key in keys & limb.get(section, {}).keys():
                    if not math.isfinite(limb[section][key]):
                        raise ConfigurationError(f"{section}.{key} must be finite",
                                                 path=("limbs", i, section, key))
            for side, parameters in limb.get("afferents", {}).items():
                for key, value in parameters.items():
                    if not math.isfinite(value):
                        raise ConfigurationError(f"afferents.{side}.{key} must be finite",
                                                 path=("limbs", i, "afferents", side, key))
