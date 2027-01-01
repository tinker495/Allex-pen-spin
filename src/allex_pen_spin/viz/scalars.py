"""Scalar histories of jax-baseline runs.

Reads both TensorBoard ``events.out.tfevents*`` files (using ``tensorboard`` when available,
with a zero-dependency pure-Python TFRecord/protobuf fallback) and CSV logs.
"""

from __future__ import annotations

import csv
import math
import struct
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated varint in protobuf message")


def _iter_proto_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        tag_var, pos = _read_varint(buf, pos)
        field_num = tag_var >> 3
        wire_type = tag_var & 0x7
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            val = buf[pos : pos + 8]
            pos += 8
            yield field_num, wire_type, val
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
            yield field_num, wire_type, val
        elif wire_type == 5:
            val = buf[pos : pos + 4]
            pos += 4
            yield field_num, wire_type, val
        else:
            break


def _parse_summary_value(buf: bytes) -> tuple[str | None, float | None]:
    tag: str | None = None
    simple_val: float | None = None
    tensor_val: float | None = None
    for fnum, wtype, val in _iter_proto_fields(buf):
        if fnum == 1 and wtype == 2:
            tag = val.decode("utf-8", errors="replace")
        elif fnum == 2 and wtype == 5 and len(val) == 4:
            simple_val = struct.unpack("<f", val)[0]
        elif fnum == 8 and wtype == 2:
            # TensorProto: field 4 (tensor_content) or field 5 (float_val)
            for tfnum, twtype, tval in _iter_proto_fields(val):
                if tfnum == 4 and twtype == 2 and len(tval) == 4:
                    tensor_val = struct.unpack("<f", tval)[0]
                elif tfnum == 5 and twtype == 5 and len(tval) == 4:
                    tensor_val = struct.unpack("<f", tval)[0]
                elif tfnum == 5 and twtype == 2 and len(tval) >= 4:
                    tensor_val = struct.unpack("<f", tval[:4])[0]
    return tag, simple_val if simple_val is not None else tensor_val


def _read_tfevents_pure_python(
    event_file: Path,
    tags: set[str] | None = None,
) -> dict[str, list[tuple[int, float]]]:
    series: dict[str, list[tuple[int, float]]] = {}
    with event_file.open("rb") as handle:
        while True:
            header = handle.read(12)
            if len(header) < 12:
                break
            length = struct.unpack("<Q", header[:8])[0]
            payload = handle.read(length)
            footer = handle.read(4)
            if len(payload) < length or len(footer) < 4:
                break
            step = 0
            summary_bytes: bytes | None = None
            for fnum, wtype, val in _iter_proto_fields(payload):
                if fnum == 2 and wtype == 0:
                    step = int(val)
                elif fnum == 5 and wtype == 2:
                    summary_bytes = val
            if not summary_bytes:
                continue
            for fnum, wtype, val in _iter_proto_fields(summary_bytes):
                if fnum == 1 and wtype == 2:
                    tag, scalar = _parse_summary_value(val)
                    if tag is None or scalar is None or not math.isfinite(scalar):
                        continue
                    if tags is not None and tag not in tags:
                        continue
                    series.setdefault(tag, []).append((step, float(scalar)))
    return series


# --- Public scalar loaders ------------------------------------------------------------------------
def load_tensorboard_scalars(
    path: str | Path,
    *,
    tags: Sequence[str] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load scalar series ``tag -> (steps, values)`` from a TensorBoard run dir or event file."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"TensorBoard path does not exist: {target}")
    tag_filter = set(tags) if tags is not None else None

    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        acc = EventAccumulator(str(target), size_guidance={"scalars": 0})
        acc.Reload()
        available = acc.Tags().get("scalars", [])
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for tag in available:
            if tag_filter is not None and tag not in tag_filter:
                continue
            events = acc.Scalars(tag)
            if not events:
                continue
            steps = np.array([e.step for e in events], dtype=np.float64)
            vals = np.array([e.value for e in events], dtype=np.float64)
            order = np.argsort(steps, kind="stable")
            out[tag] = (steps[order], vals[order])
        return out
    except ImportError:
        pass

    files = [target] if target.is_file() else sorted(target.glob("events.out.tfevents*"))
    merged: dict[str, list[tuple[int, float]]] = {}
    for ev_file in files:
        for tag, pairs in _read_tfevents_pure_python(ev_file, tag_filter).items():
            merged.setdefault(tag, []).extend(pairs)
    out = {}
    for tag, pairs in merged.items():
        arr = np.asarray(pairs, dtype=np.float64)
        order = np.argsort(arr[:, 0], kind="stable")
        out[tag] = (arr[order, 0], arr[order, 1])
    return out


def load_csv_scalars(
    csv_path: str | Path,
    *,
    step_col: str | None = None,
    tags: Sequence[str] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load numeric scalar series ``column -> (steps, values)`` from a CSV log."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return {}
        rows = list(reader)
    if not rows:
        return {}

    fieldnames = [f for f in reader.fieldnames if f is not None]
    if step_col is None:
        for cand in ("step", "env_steps", "progress/env_steps", "steps", "timestep", "global_step"):
            if cand in fieldnames:
                step_col = cand
                break
        if step_col is None:
            step_col = fieldnames[0]

    tag_filter = set(tags) if tags is not None else None
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for col in fieldnames:
        if col == step_col:
            continue
        if tag_filter is not None and col not in tag_filter:
            continue
        steps_list: list[float] = []
        vals_list: list[float] = []
        for row in rows:
            try:
                s = float(row[step_col])
                v = float(row[col])
            except (TypeError, ValueError, KeyError):
                continue
            if math.isfinite(s) and math.isfinite(v):
                steps_list.append(s)
                vals_list.append(v)
        if steps_list:
            steps_arr = np.asarray(steps_list, dtype=np.float64)
            vals_arr = np.asarray(vals_list, dtype=np.float64)
            order = np.argsort(steps_arr, kind="stable")
            out[col] = (steps_arr[order], vals_arr[order])
    return out


def load_run_scalars(
    path: str | Path,
    *,
    tags: Sequence[str] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Auto-detect TensorBoard event file/dir or CSV log and return ``tag -> (steps, values)``."""
    target = Path(path)
    if target.is_file():
        if target.suffix.lower() == ".csv":
            return load_csv_scalars(target, tags=tags)
        return load_tensorboard_scalars(target, tags=tags)
    if target.is_dir():
        if list(target.glob("events.out.tfevents*")):
            return load_tensorboard_scalars(target, tags=tags)
        csvs = sorted(target.glob("*.csv"))
        if csvs:
            return load_csv_scalars(csvs[0], tags=tags)
    raise FileNotFoundError(f"No TensorBoard event files or CSV logs found at {target}")
