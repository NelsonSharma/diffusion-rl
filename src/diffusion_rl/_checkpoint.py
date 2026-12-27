"""Versioned learner snapshots. Static functions are rebuilt from trusted configuration."""

from collections.abc import Mapping
from dataclasses import fields
from numbers import Integral, Real
from pathlib import Path
from tempfile import NamedTemporaryFile

import jax
import jax.numpy as jnp
from flax import serialization

from .actions import ActionBounds, ArgmaxDecoder, OrdinalBins
from .config import (
    AdamConfig, DACERConfig, DecodedDPPOConfig, DPMDConfig, DPMDDiffusionConfig, DPPOConfig, DPPODiffusionConfig,
    IDEMConfig, OffPolicyDiffusionConfig, QSMConfig, QVPOConfig, SDACConfig,
)
from .networks import Network, Transformer, UNet1D

_SCHEMA = 1
_FLOWRL = "bae22f4cad3f9ce0a220aceb877b0e979de89808"
_TYPES = {cls.__name__: cls for cls in (
    ActionBounds, AdamConfig, Network, Transformer, UNet1D,
    ArgmaxDecoder, OrdinalBins, DecodedDPPOConfig,
    DPMDDiffusionConfig, DPPODiffusionConfig, OffPolicyDiffusionConfig,
    DACERConfig, DPMDConfig, DPPOConfig, IDEMConfig, QSMConfig, QVPOConfig, SDACConfig,
)}


def _encode(value, objects: Mapping[str, object]):
    if type(value) in _TYPES.values():
        return {"type": type(value).__name__, "fields": {
            f.name: _encode(getattr(value, f.name), objects) for f in fields(value)
        }}
    if isinstance(value, tuple):
        return [_encode(v, objects) for v in value]
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return str(value)
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    for key, obj in objects.items():
        if obj is value and isinstance(key, str) and key:
            return {"custom": key}
    raise ValueError("Register each custom module or factory by identity in custom_objects")


def _decode(value, objects: Mapping[str, object]):
    if isinstance(value, list):
        return tuple(_decode(v, objects) for v in value)
    if not isinstance(value, dict):
        return value
    if set(value) == {"custom"}:
        key = value["custom"]
        if key not in objects:
            raise ValueError(f"Missing custom_objects entry {key!r}")
        return objects[key]
    cls = _TYPES.get(value.get("type"))
    if cls is None or set(value) != {"type", "fields"} or set(value["fields"]) != {f.name for f in fields(cls)}:
        raise ValueError("Unsupported checkpoint configuration")
    return cls(**{k: _decode(v, objects) for k, v in value["fields"].items()})


def _state(agent):
    return {name: getattr(agent, name) for name in agent._state_fields}


def save(agent, path: Path, objects: Mapping[str, object]) -> None:
    data = serialization.msgpack_serialize({
        "schema": _SCHEMA, "flowrl": _FLOWRL, "agent": type(agent).__name__,
        "obs_dim": int(agent.obs_dim), "act_dim": int(agent.act_dim),
        "config": _encode(agent.cfg, objects),
        "state": serialization.to_state_dict(_state(agent)),
    })
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _restore_leaf(template, value):
    if isinstance(template, bool):
        if getattr(value, "shape", None) == () and value.dtype == jnp.bool_ and bool(value) == template:
            return jax.device_put(value)
        if value is not template:
            raise ValueError("Invalid target optimizer state")
        return value
    if isinstance(template, int):
        # Flax initializes TrainState.step as a Python int. JIT returns a scalar array.
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        if getattr(value, "shape", None) == () and value.dtype == jnp.int32 and value >= 0:
            return jax.device_put(int(value))
        raise ValueError("Invalid checkpoint counter")
    if getattr(value, "shape", None) != template.shape or value.dtype != template.dtype:
        raise ValueError("Checkpoint array shape or dtype mismatch")
    return jax.device_put(value)


def load(cls, path: Path, objects: Mapping[str, object]):
    data = serialization.msgpack_restore(path.read_bytes())
    if not isinstance(data, dict) or data.get("schema") != _SCHEMA or data.get("flowrl") != _FLOWRL:
        raise ValueError("Unsupported checkpoint schema or FlowRL revision")
    if set(data) != {"schema", "flowrl", "agent", "config", "obs_dim", "act_dim", "state"}:
        raise ValueError("Invalid checkpoint fields")
    if data.get("agent") != cls.__name__:
        raise ValueError(f"Expected a {cls.__name__} checkpoint")
    cfg = _decode(data["config"], objects)
    agent = cls(data["obs_dim"], data["act_dim"], cfg, seed=0)
    template = _state(agent)
    state = jax.tree.map(_restore_leaf, serialization.to_state_dict(template), data["state"])
    for name, value in serialization.from_state_dict(template, state).items():
        setattr(agent, name, value)
    return agent
