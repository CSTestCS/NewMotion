"""Equivalent but leaner versions of two of the networks.

As published, the motion network always processes 243 frames and the character
detector always a square picture, so short appearances and widescreen footage
are padded with nothing.  Neither design needs that.  The weights are untouched;
only the sizes written into the files change.  Results are kept on disk.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

VERSION = 1


def _motion_any_length(m):
    from onnx import helper, numpy_helper as nh

    g = m.graph
    for n in g.node:
        if n.op_type == "Constant":
            t = n.attribute[0].t
            a = nh.to_array(t)
            if a.dtype == np.int64 and a.ndim == 1 and 243 in a.tolist():
                shape = a.tolist()
                shape = [512 if x == -1 and i == len(shape) - 1 else 1 if x == -1 else -1 if x == 243 else x for i, x in enumerate(shape)]
                t.CopyFrom(nh.from_array(np.array(shape, np.int64), t.name))
    table = next(i.name for i in g.initializer if list(i.dims) == [1, 243, 1, 512])  # learned position in time
    user = next(n for n in g.node if table in n.input)
    user.input[list(user.input).index(table)] = "time_cut"
    g.initializer.extend([nh.from_array(np.array([v], np.int64), f"time_{v}") for v in (0, 1)])
    at = list(g.node).index(user)
    g.node.insert(at, helper.make_node("Slice", [table, "time_0", "time_len", "time_1"], ["time_cut"]))
    g.node.insert(at, helper.make_node("Shape", [g.input[0].name], ["time_len"], start=1, end=2))
    for v in (*g.input, *g.output):
        v.type.tensor_type.shape.dim[1].dim_param = "frames"


def _detector_size(m, w, h):
    from onnx import numpy_helper as nh

    g = m.graph
    keep = np.concatenate([np.add.outer(np.arange(h // s) * (640 // s), np.arange(w // s)).ravel() + first for s, first in ((8, 0), (16, 6400), (32, 8000))])
    seen = 0
    for i in g.initializer:
        a = nh.to_array(i)
        if a.shape == (8400, 2):  # the grid of candidate positions
            i.CopyFrom(nh.from_array(a[keep], i.name))
            seen += 1
        elif a.dtype == np.int64 and a.ndim == 1 and 320 in a.tolist():
            b = a.copy()
            b[2] = h // 2
            if b[3] == 320:
                b[3] = w // 2
            i.CopyFrom(nh.from_array(b, i.name))
            seen += 1
    if seen != 4:
        raise ValueError("unexpected detector layout")
    d = g.input[0].type.tensor_type.shape.dim
    d[2].dim_value, d[3].dim_value = h, w


def build(source: Path, variant: str) -> Path:
    """Return the file of ``variant`` of a model, creating it when needed."""
    dest = source.with_name(f"{source.stem}.{variant}.v{VERSION}.onnx")
    if dest.is_file() and dest.stat().st_mtime >= source.stat().st_mtime:
        return dest
    import onnx

    m = onnx.load(str(source))
    if variant == "any":
        _motion_any_length(m)
    else:
        _detector_size(m, *(int(x) for x in variant.split("x")))
    del m.graph.value_info[:]
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
    tmp.write_bytes(m.SerializeToString())
    os.replace(tmp, dest)
    return dest
