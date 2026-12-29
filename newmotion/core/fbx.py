"""Reading and writing FBX documents without the Autodesk SDK.

``parse`` produces a tree of :class:`Node` objects that can be written back
verbatim, so an imported character keeps its meshes, skin weights, materials
and embedded textures when an animation is added to it.
"""
from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path

import numpy as np

MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
KTIME = 46186158000  # ticks per second
_ARRAY = {"f": "<f4", "d": "<f8", "i": "<i4", "l": "<i8", "b": "u1", "c": "u1"}
# The footer checksum depends on the creation time and file id, so all three are fixed together.
_FILE_ID = b"\x28\xb3\x2a\xeb\xb6\x24\xcc\xc2\xbf\xc8\xb0\x2a\xa9\x2b\xfc\xf1"
_TIME_ID = "1970-01-01 10:00:00:000"
_FOOT_ID = b"\xfa\xbc\xab\x09\xd0\xc8\xd4\x66\xb1\x76\xfb\x83\x1c\xf7\x26\x7e"
_FOOT_MAGIC = b"\xf8\x5a\x8c\x6a\xde\xf5\xd9\x7e\xec\xe9\x0c\xe3\x75\x8f\x29\x0b"


class FbxError(RuntimeError):
    pass


class Node:
    """An FBX record.  ``props`` is a list of ``(type_code, value)``."""

    __slots__ = ("name", "props", "children")

    def __init__(self, name, props=(), children=()):
        self.name = name
        self.props = list(props)
        self.children = list(children)

    def find(self, name) -> "Node | None":
        for c in self.children:
            if c.name == name:
                return c
        return None

    def all(self, name) -> "list[Node]":
        return [c for c in self.children if c.name == name]

    def value(self, i=0, default=None):
        return self.props[i][1] if i < len(self.props) else default

    def child_value(self, name, default=None):
        c = self.find(name)
        return c.value(0, default) if c else default

    def add(self, name, *props, children=()) -> "Node":
        n = Node(name, [auto(p) for p in props], children)
        self.children.append(n)
        return n

    def __repr__(self):
        return f"<{self.name} {[p[1] if not isinstance(p[1], np.ndarray) else '…' for p in self.props][:4]} +{len(self.children)}>"


def auto(p):
    if isinstance(p, tuple):
        return p
    if isinstance(p, bool):
        return ("C", p)
    if isinstance(p, str):
        return ("S", p)
    if isinstance(p, (bytes, bytearray)):
        return ("R", bytes(p))
    if isinstance(p, (int, np.integer)):
        return ("L", int(p)) if abs(int(p)) > 0x7FFFFFFF else ("I", int(p))
    if isinstance(p, (float, np.floating)):
        return ("D", float(p))
    if isinstance(p, np.ndarray):
        code = {"f4": "f", "f8": "d", "i4": "i", "i8": "l"}[p.dtype.str[1:]]
        return (code, p.ravel())
    raise TypeError(type(p))


def L(v):
    return ("L", int(v))


# -- binary -------------------------------------------------------------------
def _parse_binary(data: bytes) -> tuple[Node, int]:
    version = struct.unpack_from("<I", data, 23)[0]
    wide = version >= 7500
    head = struct.Struct("<QQQB" if wide else "<IIIB")
    unpack = struct.unpack_from

    def read(pos):
        end, count, _, nlen = head.unpack_from(data, pos)
        if end == 0:
            return None, pos + head.size
        if end > len(data) or end <= pos:
            raise FbxError("The FBX file is damaged (bad record offset).")
        pos += head.size
        node = Node(data[pos : pos + nlen].decode("utf-8", "replace"))
        pos += nlen
        for _ in range(count):
            t = chr(data[pos])
            pos += 1
            if t in "SR":
                n = unpack("<I", data, pos)[0]
                raw = data[pos + 4 : pos + 4 + n]
                node.props.append((t, raw.decode("utf-8", "surrogateescape") if t == "S" else raw))
                pos += 4 + n
            elif t in "YCIFDLB":
                fmt, size = {"Y": ("<h", 2), "C": ("<?", 1), "B": ("<?", 1), "I": ("<i", 4), "F": ("<f", 4), "D": ("<d", 8), "L": ("<q", 8)}[t]
                node.props.append((t, unpack(fmt, data, pos)[0]))
                pos += size
            elif t in _ARRAY:
                n, enc, size = unpack("<III", data, pos)
                pos += 12
                raw = data[pos : pos + size]
                pos += size
                if enc:
                    raw = zlib.decompress(raw)
                node.props.append((t, np.frombuffer(raw, _ARRAY[t], n)))
            else:
                raise FbxError(f"The FBX file uses an unknown property type {t!r}.")
        while pos < end:
            child, pos = read(pos)
            if child is None:
                break
            node.children.append(child)
        return node, end

    root, pos = Node(""), 27
    while pos < len(data) - head.size:
        node, pos = read(pos)
        if node is None:
            break
        root.children.append(node)
    return root, version


def _write_binary(root: Node, version=7400) -> bytes:
    out = bytearray(MAGIC + struct.pack("<I", version))

    def prop(t, v):
        out.append(ord(t))
        if t in "SR":
            raw = v.encode("utf-8", "surrogateescape") if isinstance(v, str) else bytes(v)
            out.extend(struct.pack("<I", len(raw)) + raw)
        elif t in _ARRAY:
            raw = np.asarray(v, _ARRAY[t]).tobytes()
            n = len(raw) // np.dtype(_ARRAY[t]).itemsize
            enc = 0
            if len(raw) > 128:
                raw, enc = zlib.compress(raw, 1), 1
            out.extend(struct.pack("<III", n, enc, len(raw)) + raw)
        else:
            fmt = {"Y": "<h", "C": "<?", "B": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}[t]
            out.extend(struct.pack(fmt, v))

    def write(node):
        start = len(out)
        name = node.name.encode()
        out.extend(b"\0" * 12 + bytes([len(name)]) + name)
        p0 = len(out)
        for t, v in node.props:
            prop(t, v)
        plen = len(out) - p0
        for c in node.children:
            write(c)
        if node.children or not node.props or node.name in ("AnimationStack", "AnimationLayer"):
            out.extend(b"\0" * 13)
        struct.pack_into("<III", out, start, len(out), len(node.props), plen)

    for c in root.children:
        write(c)
    out.extend(b"\0" * 13)
    out.extend(_FOOT_ID + b"\0" * 4)
    out.extend(b"\0" * (16 - len(out) % 16))
    out.extend(struct.pack("<I", version) + b"\0" * 120 + _FOOT_MAGIC)
    return bytes(out)


# -- ASCII ----------------------------------------------------------------------
_TOKEN = re.compile(
    r'\s+|;[^\n]*|(?P<str>"[^"]*")|(?P<arr>\*\d+)|(?P<name>[A-Za-z_][\w|]*\s*:(?!:))|(?P<num>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)|(?P<word>[A-Za-z]\w*)|(?P<sym>[{},])'
)
_INT_ARRAYS = {"KeyTime": "l"}
_FLOAT32 = {"KeyValueFloat", "KeyAttrDataFloat"}


def _parse_ascii(text: str) -> tuple[Node, int]:
    root = Node("")
    stack, cur, expect, depth_array = [root], None, None, None
    pos, n = 0, len(text)
    while pos < n:
        m = _TOKEN.match(text, pos)
        if not m:
            raise FbxError("The ASCII FBX file could not be parsed.")
        pos = m.end()
        kind = m.lastgroup
        if kind is None:
            continue
        tok = m.group(kind)
        if kind == "name":
            name = tok[:-1].strip()
            if name == "a" and depth_array is not None:
                end = text.index("}", pos)
                raw = text[pos:end]
                is_float = any(ch in raw for ch in ".eE")
                name = depth_array.name
                code = "f" if name in _FLOAT32 else _INT_ARRAYS.get(name) or ("d" if is_float or name in ("Vertices", "Normals", "UV", "Weights", "Transform", "TransformLink", "Matrix") else "i")
                arr = np.array(raw.replace("\n", "").split(","), dtype=np.float64 if code in "fd" else np.int64) if raw.strip() else np.zeros(0)
                depth_array.props = [(code, arr.astype(_ARRAY[code]))]
                pos, depth_array = end + 1, None
                cur = None
                continue
            cur = Node(name)
            stack[-1].children.append(cur)
        elif kind == "arr":
            expect = "array"
        elif kind == "sym":
            if tok == "{":
                if expect == "array":
                    depth_array, expect = cur, None
                else:
                    stack.append(cur)
            elif tok == "}":
                if depth_array is not None:  # empty array
                    depth_array.props, depth_array = [("i", np.zeros(0, "<i4"))], None
                elif len(stack) > 1:
                    stack.pop()
        elif cur is not None:
            if kind == "str":
                s = tok[1:-1].replace("&quot;", '"')
                if "::" in s:
                    cls, _, nm = s.partition("::")
                    s = f"{nm}\x00\x01{cls}"
                cur.props.append(("S", s))
            elif kind == "num":
                if re.fullmatch(r"[-+]?\d+", tok):
                    v = int(tok)
                    cur.props.append(("L" if abs(v) > 0x7FFFFFFF else "I", v))
                else:
                    cur.props.append(("D", float(tok)))
            else:
                cur.props.append(("C", tok in ("Y", "T", "W", "true")))
    head = root.find("FBXHeaderExtension")
    version = int(head.child_value("FBXVersion", 0)) if head else 0
    # Match binary typing: identifiers are 64 bit and numeric property values follow their declared type.
    obj = root.find("Objects")
    for o in obj.children if obj else []:
        if o.props and o.props[0][0] == "I":
            o.props[0] = ("L", o.props[0][1])
    con = root.find("Connections")
    for c in con.children if con else []:
        c.props = [("L", v) if t == "I" else (t, v) for t, v in c.props]

    def fix(node):
        for c in node.children:
            if c.name == "P" and len(c.props) > 4:
                kind = c.props[1][1]
                real = kind not in ("int", "bool", "enum", "Integer", "KTime", "ULongLong", "Short", "object")
                c.props = c.props[:4] + [
                    ("D", float(v)) if real and t in "IL" else (("L", v) if kind in ("KTime", "ULongLong") and t == "I" else (t, v)) for t, v in c.props[4:]
                ]
            else:
                fix(c)

    fix(root)
    return root, version


def parse(path) -> Node:
    data = Path(path).read_bytes()
    try:
        if data.startswith(b"Kaydara FBX Binary"):
            root, version = _parse_binary(data)
        else:
            text = data.decode("utf-8", "replace")
            if "FBXHeaderExtension" not in text[:4000]:
                raise FbxError("This is not an FBX file.")
            root, version = _parse_ascii(text)
    except (struct.error, zlib.error, IndexError, ValueError) as exc:
        raise FbxError(f"The FBX file is damaged: {exc}") from exc
    if version < 7000:
        raise FbxError(f"FBX version {version / 1000:g} is too old. Please re-export the model as FBX 2011 or newer.")
    return root


def save(root: Node, path):
    """Write ``root`` as a binary FBX 7.4 document (readable by every current DCC and engine)."""
    root = Node("", (), [c for c in root.children if c.name not in ("FileId", "CreationTime")])
    head = root.find("FBXHeaderExtension")
    if head:
        for c in head.children:
            if c.name == "FBXVersion":
                c.props = [("I", 7400)]
        head.children = [c for c in head.children if c.name != "EncryptionType"] + [Node("EncryptionType", [("I", 0)])]
    at = root.children.index(head) + 1 if head else 0
    root.children[at:at] = [Node("FileId", [("R", _FILE_ID)]), Node("CreationTime", [("S", _TIME_ID)])]
    Path(path).write_bytes(_write_binary(root))


# -- typed access ------------------------------------------------------------------
def obj_name(node: Node) -> str:
    v = node.value(1, "")
    return v.split("\x00\x01")[0] if isinstance(v, str) else ""


def props70(node: Node) -> dict:
    p = node.find("Properties70")
    out = {}
    for c in p.children if p else []:
        if c.name == "P" and len(c.props) >= 5:
            v = [q[1] for q in c.props[4:]]
            out[c.props[0][1]] = v[0] if len(v) == 1 else v
    return out


def set_prop(node: Node, name, kind, label, flags, *values):
    p = node.find("Properties70")
    if p is None:
        p = Node("Properties70")
        node.children.append(p)
    p.children = [c for c in p.children if not (c.props and c.props[0][1] == name)]
    p.add("P", name, kind, label, flags, *values)
