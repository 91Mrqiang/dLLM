"""Inspect a PyTorch zip checkpoint without importing torch or loading tensor data."""

from __future__ import annotations

import argparse
import io
import json
import pickle
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StorageRef:
    key: str
    numel: int


@dataclass(frozen=True)
class TensorRef:
    storage: StorageRef
    storage_offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]

    @property
    def numel(self) -> int:
        value = 1
        for size in self.shape:
            value *= int(size)
        return value


@dataclass(frozen=True)
class ParameterRef:
    tensor: TensorRef


class StubObject:
    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


def _rebuild_tensor_v2(storage, storage_offset, size, stride, *_args, **_kwargs):
    return TensorRef(storage, int(storage_offset), tuple(size), tuple(stride))


def _rebuild_parameter(tensor, *_args, **_kwargs):
    return ParameterRef(tensor)


class _CheckpointUnpickler(pickle.Unpickler):
    def persistent_load(self, pid):
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            return StorageRef(key=str(pid[2]), numel=int(pid[4]))
        raise pickle.UnpicklingError(f"Unsupported persistent id: {pid!r}")

    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module in {"collections", "builtins", "__builtin__"}:
            return super().find_class(module, name)
        if module == "torch" and name.endswith("Storage"):
            return object
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        return StubObject


def load_structure(path: str | Path) -> Any:
    with zipfile.ZipFile(path) as archive:
        payload = archive.read("archive/data.pkl")
    return _CheckpointUnpickler(io.BytesIO(payload)).load()


def tensor_ref(value: Any) -> TensorRef | None:
    if isinstance(value, TensorRef):
        return value
    if isinstance(value, ParameterRef):
        return value.tensor
    return None


def inspect_state_dict(state_dict: OrderedDict[str, Any]) -> dict[str, Any]:
    entries = []
    total = 0
    unique_storage: dict[str, int] = {}
    for name, value in state_dict.items():
        ref = tensor_ref(value)
        if ref is None:
            continue
        entries.append({"name": name, "shape": list(ref.shape), "numel": ref.numel})
        total += ref.numel
        unique_storage[ref.storage.key] = ref.storage.numel

    return {
        "tensor_count": len(entries),
        "parameter_count": total,
        "unique_storage_parameter_count": sum(unique_storage.values()),
        "unique_storage_count": len(unique_storage),
        "first_tensors": entries[:12],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()

    structure = load_structure(args.checkpoint)
    if not isinstance(structure, dict) or "state_dict" not in structure:
        raise SystemExit("Checkpoint does not contain a top-level state_dict")
    state = structure["state_dict"]
    if not isinstance(state, OrderedDict):
        raise SystemExit(f"Unexpected state_dict type: {type(state).__name__}")

    summary = inspect_state_dict(state)
    summary["top_level_keys"] = list(structure.keys())
    summary["state_dict_entries"] = len(state)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
