"""Characters stored in FBX files: hierarchy, rest pose, skinning, retargeting and export."""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

import numpy as np

from . import fbx, rot
from .fbx import KTIME, FbxError, L, Node

_ALIASES = {
    "pelvis": "Hips", "hip": "Hips", "spine01": "Spine", "spine02": "Spine1", "spine03": "Spine2", "chest": "Spine1", "upperchest": "Spine2",
    "neck01": "Neck", "claviclel": "LeftShoulder", "clavicler": "RightShoulder", "upperarml": "LeftArm", "upperarmr": "RightArm",
    "lowerarml": "LeftForeArm", "lowerarmr": "RightForeArm", "handl": "LeftHand", "handr": "RightHand", "thighl": "LeftUpLeg", "thighr": "RightUpLeg",
    "calfl": "LeftLeg", "calfr": "RightLeg", "footl": "LeftFoot", "footr": "RightFoot", "balll": "LeftToeBase", "ballr": "RightToeBase",
    "leftupperarm": "LeftArm", "rightupperarm": "RightArm", "leftlowerarm": "LeftForeArm", "rightlowerarm": "RightForeArm",
    "leftupperleg": "LeftUpLeg", "rightupperleg": "RightUpLeg", "leftlowerleg": "LeftLeg", "rightlowerleg": "RightLeg", "lefttoes": "LeftToeBase", "righttoes": "RightToeBase",
}  # fmt: skip


def canonical_bone(name: str) -> str | None:
    """Map a bone name to its Mixamo name, or ``None``."""
    from .skeleton import INDEX

    base = re.split(r"[:|]", name)[-1]
    base = re.sub(r"^mixamorig\d*_?", "", base)
    if base in INDEX:
        return base
    key = re.sub(r"[^a-z0-9]", "", base.lower())
    for n in INDEX:
        if n.lower().replace("_", "") == key:
            return n
    return _ALIASES.get(key)


@dataclass
class SceneNode:
    id: int
    name: str
    kind: str
    node: Node
    parent: int = -1  # index into ``FbxCharacter.nodes``
    props: dict = field(default_factory=dict)

    def vec(self, key, default=(0.0, 0.0, 0.0)):
        v = self.props.get(key)
        return np.array(v if isinstance(v, list) and len(v) >= 3 else default, float)[:3]

    @property
    def rotation_active(self):
        return bool(self.props.get("RotationActive", 0))

    @property
    def order(self):
        return int(self.props.get("RotationOrder", 0) or 0) if self.rotation_active else 0

    @property
    def pre(self):
        return rot.from_euler(self.vec("PreRotation")) if self.rotation_active else np.eye(3)

    @property
    def post(self):
        return rot.from_euler(self.vec("PostRotation")) if self.rotation_active else np.eye(3)

    def local(self, t=None, r=None) -> np.ndarray:
        """Local matrix; ``t`` (…,3) and ``r`` (…,3,3 raw Lcl rotation) override the stored pose."""
        t = self.vec("Lcl Translation") if t is None else t
        r = rot.from_euler(self.vec("Lcl Rotation"), self.order) if r is None else r
        s = self.vec("Lcl Scaling", (1, 1, 1))
        m = self.pre @ r @ np.linalg.inv(self.post)
        rp, ro = self.vec("RotationPivot"), self.vec("RotationOffset")
        sp, so = self.vec("ScalingPivot"), self.vec("ScalingOffset")
        # T Roff Rp Rpre R Rpost^-1 Rp^-1 Soff Sp S Sp^-1
        inner = -rp + so + sp - s * sp
        out = np.zeros(np.broadcast_shapes(m.shape[:-2], np.shape(t)[:-1]) + (4, 4))
        out[..., :3, :3] = m * s
        out[..., :3, 3] = t + ro + rp + np.einsum("...ij,j->...i", m, inner)
        out[..., 3, 3] = 1
        return out


@dataclass
class SkinnedMesh:
    name: str
    positions: np.ndarray  # (V, 3) expanded triangle corners, already in skin space of their bones
    normals: np.ndarray
    uvs: np.ndarray
    joints: np.ndarray  # (V, 4) node indices
    weights: np.ndarray  # (V, 4)
    offsets: np.ndarray  # (J, 4, 4) geometry -> joint, by node index
    batches: list  # (first, count, colour, texture bytes or None)


def _mat(a):
    return np.asarray(a, float).reshape(4, 4).T


class FbxCharacter:
    """A rigged character.  ``to_world`` maps file coordinates to metres, Y up."""

    def __init__(self, path=None, doc: Node | None = None):
        self.path = str(path or "")
        self.doc = doc if doc is not None else fbx.parse(path)
        self._load()

    # -- loading -----------------------------------------------------------------
    def _load(self):
        objects = self.doc.find("Objects")
        if objects is None:
            raise FbxError("The FBX file contains no objects.")
        self.by_id = {o.value(0): o for o in objects.children if o.props}
        con = self.doc.find("Connections")
        self.links = [(c.value(1), c.value(2), c.value(0), c.value(3)) for c in con.children] if con else []
        self.children_of: dict[int, list] = {}
        self.parents_of: dict[int, list] = {}
        for s, d, kind, prop in self.links:
            self.children_of.setdefault(d, []).append((s, prop))
            self.parents_of.setdefault(s, []).append((d, prop))
        template = self._model_template()
        models = [o for o in objects.children if o.name == "Model"]
        raw = {m.value(0): SceneNode(m.value(0), fbx.obj_name(m), m.value(2, ""), m, props={**template, **fbx.props70(m)}) for m in models}
        parent = {i: next((d for d, p in self.parents_of.get(i, []) if d in raw), None) for i in raw}
        order, seen = [], set()

        def visit(i):
            if i in seen:
                return
            seen.add(i)
            if parent[i] is not None:
                visit(parent[i])
            order.append(i)

        for i in raw:
            visit(i)
        self.nodes = [raw[i] for i in order]
        self.index = {n.id: k for k, n in enumerate(self.nodes)}
        for n in self.nodes:
            n.parent = self.index.get(parent[n.id], -1) if parent[n.id] is not None else -1
        self._axes()
        self._rest_pose()
        self.map = {}
        for k, n in enumerate(self.nodes):
            if n.kind in ("LimbNode", "Limb", "Root", "Null"):
                c = canonical_bone(n.name)
                if c and c not in self.map:
                    self.map[c] = k
        required = ["Hips", "LeftUpLeg", "RightUpLeg", "LeftArm", "RightArm", "LeftLeg", "RightLeg", "LeftForeArm", "RightForeArm"]
        lacking = [r for r in required if r not in self.map]
        if lacking:
            raise FbxError("This model does not have a Mixamo skeleton (missing " + ", ".join(lacking) + "). Upload it to Mixamo's auto-rigger first, then import the downloaded FBX.")
        self.meshes = self._load_meshes()

    def _model_template(self):
        for d in (self.doc.find("Definitions") or Node("")).all("ObjectType"):
            if d.value(0) == "Model":
                t = d.find("PropertyTemplate")
                return fbx.props70(t) if t else {}
        return {}

    def _axes(self):
        g = fbx.props70(self.doc.find("GlobalSettings") or Node(""))
        up, us = int(g.get("UpAxis", 1)), int(g.get("UpAxisSign", 1))
        fr, fs = int(g.get("FrontAxis", 2)), int(g.get("FrontAxisSign", 1))
        co, cs = int(g.get("CoordAxis", 0)), int(g.get("CoordAxisSign", 1))
        b = np.zeros((3, 3))
        b[0, co], b[1, up], b[2, fr] = cs, us, fs
        if abs(np.linalg.det(b) - 1) > 1e-6:
            b = np.eye(3)
        self.unit = float(g.get("UnitScaleFactor", 1.0) or 1.0) * 0.01
        self.axis = b
        self.to_world = np.eye(4)
        self.to_world[:3, :3] = b * self.unit

    def locals_to_globals(self, local):
        """(…, N, 4, 4) local matrices to globals in file space."""
        out = np.empty_like(local)
        for k, n in enumerate(self.nodes):
            out[..., k, :, :] = out[..., n.parent, :, :] @ local[..., k, :, :] if n.parent >= 0 else local[..., k, :, :]
        return out

    def _clusters(self):
        for o in self.by_id.values():
            if o.name == "Deformer" and o.value(2) == "Cluster":
                bone = next((s for s, _ in self.children_of.get(o.value(0), []) if s in self.index), None)
                if bone is not None:
                    yield o, self.index[bone]

    def _rest_pose(self):
        """Bind pose of every node: skin clusters first, then the bind pose record, then node defaults."""
        known = {}
        for o in self.by_id.values():
            if o.name == "Pose" and o.value(2) == "BindPose":
                for pn in o.all("PoseNode"):
                    i = self.index.get(pn.child_value("Node"))
                    m = pn.child_value("Matrix")
                    if i is not None and m is not None and np.size(m) == 16:
                        known[i] = _mat(m)
        for c, i in self._clusters():
            m = c.child_value("TransformLink")
            if m is not None and np.size(m) == 16:
                known[i] = _mat(m)
        n = len(self.nodes)
        self.rest_local = np.stack([k.local() for k in self.nodes]) if n else np.zeros((0, 4, 4))
        self.rest = np.empty((n, 4, 4))
        for i, node in enumerate(self.nodes):
            p = self.rest[node.parent] if node.parent >= 0 else np.eye(4)
            self.rest[i] = known.get(i, p @ self.rest_local[i])
            if i in known:
                self.rest_local[i] = np.linalg.inv(p) @ self.rest[i]

    # -- meshes ----------------------------------------------------------------------
    def _load_meshes(self):
        meshes = []
        for g in self.by_id.values():
            if g.name != "Geometry" or g.value(2) != "Mesh":
                continue
            owner = next((self.index[d] for d, _ in self.parents_of.get(g.value(0), []) if d in self.index), None)
            if owner is None:
                continue
            m = self._load_mesh(g, owner)
            if m is not None:
                meshes.append(m)
        return meshes

    def _load_mesh(self, g, owner):
        verts, poly = g.child_value("Vertices"), g.child_value("PolygonVertexIndex")
        if verts is None or poly is None or len(poly) < 3:
            return None
        verts = np.asarray(verts, float).reshape(-1, 3)
        poly = np.asarray(poly, np.int64)
        ends = np.flatnonzero(poly < 0)
        index = np.where(poly < 0, -poly - 1, poly)
        starts = np.concatenate([[0], ends[:-1] + 1])
        sizes = ends - starts + 1
        # Fan triangulation, expressed as indices into the polygon-corner stream.
        corners, faces = [], []
        for size in np.unique(sizes):
            if size < 3:
                continue
            f = np.flatnonzero(sizes == size)
            k = np.arange(1, size - 1)
            tri = np.stack([np.zeros_like(k), k, k + 1], 1).ravel()
            corners.append((starts[f][:, None] + tri[None]).ravel())
            faces.append(np.repeat(f, len(tri)))
        if not corners:
            return None
        corners, faces = np.concatenate(corners), np.concatenate(faces)

        def layer(name, data, idx, dim):
            el = g.find(name)
            if el is None or el.child_value(data) is None:
                return None
            d = np.asarray(el.child_value(data), float).reshape(-1, dim)
            mapping, ref = el.child_value("MappingInformationType", ""), el.child_value("ReferenceInformationType", "")
            if mapping == "ByPolygonVertex":
                i = corners
            elif mapping in ("ByVertice", "ByVertex"):
                i = index[corners]
            elif mapping == "ByPolygon":
                i = faces
            else:
                i = np.zeros(len(corners), np.int64)
            if ref != "Direct" and el.child_value(idx) is not None:
                i = np.asarray(el.child_value(idx), np.int64)[i]
            return d[np.clip(i, 0, len(d) - 1)]

        node = self.nodes[owner]
        geo = np.eye(4)
        geo[:3, :3] = rot.from_euler(node.vec("GeometricRotation")) * node.vec("GeometricScaling", (1, 1, 1))
        geo[:3, 3] = node.vec("GeometricTranslation")
        pos = verts[index[corners]]
        nrm = layer("LayerElementNormal", "Normals", "NormalsIndex", 3)
        if nrm is None:
            tri = pos.reshape(-1, 3, 3)
            nrm = np.repeat(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), 3, axis=0)
        uv = layer("LayerElementUV", "UV", "UVIndex", 2)
        uv = np.zeros((len(corners), 2)) if uv is None else uv

        nv = len(verts)
        offsets = np.tile(np.eye(4), (len(self.nodes), 1, 1))
        inf_v, inf_j, inf_w = [], [], []
        for skin, _ in self.children_of.get(g.value(0), []):
            s = self.by_id.get(skin)
            if s is None or s.name != "Deformer" or s.value(2) != "Skin":
                continue
            for cid, _ in self.children_of.get(skin, []):
                c = self.by_id.get(cid)
                bone = next((self.index[b] for b, _ in self.children_of.get(cid, []) if b in self.index), None)
                if c is None or bone is None or c.child_value("Transform") is None:
                    continue
                offsets[bone] = _mat(c.child_value("Transform"))
                if c.child_value("Indexes") is not None:
                    i = np.asarray(c.child_value("Indexes"), np.int64)
                    inf_v.append(i)
                    inf_j.append(np.full(len(i), bone))
                    inf_w.append(np.asarray(c.child_value("Weights"), float))
        joints, weights = np.zeros((nv, 4), np.int32), np.zeros((nv, 4))
        if inf_v:
            v, j, w = np.concatenate(inf_v), np.concatenate(inf_j), np.concatenate(inf_w)
            o = np.lexsort((-w, v))
            v, j, w = v[o], j[o], w[o]
            rank = np.arange(len(v)) - np.searchsorted(v, v)
            k = (rank < 4) & (v < nv)
            joints[v[k], rank[k]], weights[v[k], rank[k]] = j[k], w[k]
        loose = weights.sum(1) <= 0
        if loose.any():  # rigid geometry follows its own node
            joints[loose, 0], weights[loose, 0] = owner, 1
            if not inf_v:
                offsets[owner] = geo
        weights /= weights.sum(1, keepdims=True)

        mats = [self.by_id[s] for s, _ in self.children_of.get(node.id, []) if s in self.by_id and self.by_id[s].name == "Material"]
        ml = g.find("LayerElementMaterial")
        mid = np.zeros(len(corners), np.int64)
        if ml is not None and ml.child_value("Materials") is not None:
            ids = np.asarray(ml.child_value("Materials"), np.int64)
            if ml.child_value("MappingInformationType") == "ByPolygon":
                mid = ids[np.clip(faces, 0, len(ids) - 1)]
            elif len(ids):
                mid[:] = ids[0]
        o = np.argsort(mid, kind="stable")
        o = (np.sort(o.reshape(-1, 3)[:, 0])[:, None] + np.arange(3)).ravel() if len(np.unique(mid)) == 1 else o
        batches = []
        for m in np.unique(mid):
            sel = np.flatnonzero(mid[o] == m)
            colour, tex = self._material(mats[m]) if 0 <= m < len(mats) else ((0.7, 0.7, 0.72), None)
            batches.append((int(sel[0]), len(sel), colour, tex))
        vi = index[corners][o]
        return SkinnedMesh(fbx.obj_name(g) or node.name, pos[o].astype("f4"), rot.unit(nrm[o]).astype("f4"), uv[o].astype("f4"), joints[vi], weights[vi].astype("f4"), offsets, batches)

    def _material(self, m):
        p = fbx.props70(m)
        c = p.get("DiffuseColor", p.get("Diffuse", [0.7, 0.7, 0.72]))
        c = tuple(float(v) for v in (c if isinstance(c, list) else [0.7] * 3)[:3])
        for tid, prop in self.children_of.get(m.value(0), []):
            t = self.by_id.get(tid)
            if t is None or t.name != "Texture" or prop not in ("DiffuseColor", "Diffuse", "3dsMax|Parameters|base_color_map", "Maya|baseColor"):
                continue
            for vid, _ in self.children_of.get(tid, []):
                v = self.by_id.get(vid)
                data = v.child_value("Content") if v is not None and v.name == "Video" else None
                if isinstance(data, bytes) and len(data) > 32:
                    return (1.0, 1.0, 1.0), data
            from pathlib import Path

            for key in ("RelativeFilename", "FileName"):
                name = t.child_value(key)
                if name:
                    f = Path(self.path).parent / name.replace("\\", "/").split("/")[-1]
                    if f.is_file():
                        return (1.0, 1.0, 1.0), f.read_bytes()
        return c, None

    # -- retargeting --------------------------------------------------------------------
    def world_rest(self, k):
        """Rest position (metres, Y up) of node ``k``."""
        return (self.to_world @ self.rest[k])[:3, 3]

    def hip_height(self):
        feet = [self.world_rest(self.map[n])[1] for n in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot") if n in self.map]
        return self.world_rest(self.map["Hips"])[1] - (min(feet) if feet else 0.0)

    def _rest_alignment(self):
        """Per mapped bone, the world rotation taking this model's rest pose to the canonical T-pose."""
        from . import skeleton as sk

        across = self.world_rest(self.map["LeftUpLeg"]) - self.world_rest(self.map["RightUpLeg"])
        yaw = rot.exp([0, np.arctan2(across[2], across[0]), 0])
        rest = sk.default_rest_positions()
        out = {}
        for name, k in self.map.items():
            a = yaw
            child = sk.AIM_CHILD.get(name)
            if child and child in self.map and name not in sk.KEEP_REST:
                d = yaw @ (self.world_rest(self.map[child]) - self.world_rest(k))
                if np.linalg.norm(d) > 1e-5:
                    a = rot.between(d, rest[sk.INDEX[child]] - rest[sk.INDEX[name]]) @ yaw
            out[name] = a
        return out

    def retarget(self, rotations, root, source_hip_height):
        """Apply canonical motion.

        ``rotations``: (T, 65, 3, 3) world rotation of each bone relative to the T-pose.
        ``root``: (T, 3) hips position in metres with the floor at y = 0.
        Returns (raw Lcl rotation matrices by node index, hips Lcl translation, globals in file space).
        """
        from . import skeleton as sk

        t = len(root)
        align = self._rest_alignment()
        inv_axis = self.axis.T
        local = np.tile(self.rest_local, (t, 1, 1, 1))
        glob = np.empty((t, len(self.nodes), 4, 4))
        inverse = {k: n for n, k in self.map.items()}
        raw, hips_t = {}, None
        floor = min((self.world_rest(self.map[n])[1] for n in ("LeftToeBase", "RightToeBase") if n in self.map), default=0.0)
        scale = self.hip_height() / max(source_hip_height, 1e-6)
        toe_floor = floor if abs(floor) > 0.25 * self.hip_height() else 0.0  # models not standing on the origin
        for k, n in enumerate(self.nodes):
            parent = glob[:, n.parent] if n.parent >= 0 else np.tile(np.eye(4), (t, 1, 1))
            name = inverse.get(k)
            if name is not None:
                w = rotations[:, sk.INDEX[name]] @ align[name] @ self.axis
                target = inv_axis @ w @ rot.ortho(self.rest[k][:3, :3])
                lr = np.swapaxes(rot.ortho(parent[:, :3, :3]), 1, 2) @ target
                s = np.linalg.norm(self.rest_local[k][:3, :3], axis=0)
                local[:, k, :3, :3] = lr * s
                raw[k] = n.pre.T @ lr @ n.post
                if name == "Hips":
                    wp = root * scale + np.array([0, toe_floor, 0])
                    fp = np.einsum("ij,tj->ti", inv_axis, wp / self.unit)
                    hp = np.einsum("tij,tj->ti", np.linalg.inv(parent), np.c_[fp, np.ones(t)])[:, :3]
                    local[:, k, :3, 3] = hp
                    # Remove what the pivots contribute so the raw channel reproduces ``hp``.
                    hips_t = hp - (n.local(np.zeros(3), raw[k])[:, :3, 3])
            glob[:, k] = parent @ local[:, k]
        return raw, hips_t, glob

    # -- export ---------------------------------------------------------------------------
    def export(self, path, rotations, root, source_hip_height, fps, take="NewMotion", with_mesh=True):
        raw, hips_t, _ = self.retarget(rotations, root, source_hip_height)
        doc = copy.copy(self.doc)
        doc.children = [copy.copy(c) for c in self.doc.children]
        objects, con = doc.find("Objects"), doc.find("Connections")
        drop = {o.value(0) for o in objects.children if o.name.startswith("Animation")}
        if not with_mesh:
            bones = {n.id for n in self.nodes if n.kind in ("LimbNode", "Limb", "Root")}
            keep = set(bones)
            for n in self.nodes:  # keep every ancestor of a bone
                if n.id in bones:
                    p = n.parent
                    while p >= 0:
                        keep.add(self.nodes[p].id)
                        p = self.nodes[p].parent
            for o in objects.children:
                if o.name == "Model" and o.value(0) not in keep:
                    drop.add(o.value(0))
                elif o.name in ("Geometry", "Material", "Texture", "Video", "Deformer", "Pose", "Implementation", "BindingTable", "BindingOperator"):
                    drop.add(o.value(0))
            for o in objects.children:
                if o.name == "NodeAttribute" and all(d in drop for d, _ in self.parents_of.get(o.value(0), [])):
                    drop.add(o.value(0))
        objects.children = [self._posed(o, raw, hips_t) if o.name == "Model" else o for o in objects.children if o.value(0) not in drop]
        con.children = [c for c in con.children if c.value(1) not in drop and c.value(2) not in drop]
        channels = [(self.nodes[k].id, "R", rot.unwrap_euler(rot.to_euler(r, self.nodes[k].order), self.nodes[k].order)) for k, r in raw.items()]
        channels.append((self.nodes[self.map["Hips"]].id, "T", hips_t))
        add_animation(doc, channels, fps, take)
        fbx.save(doc, path)

    def _posed(self, model, raw, hips_t):
        """Copy of a model record whose static pose is the first animated frame."""
        k = self.index.get(model.value(0))
        if k not in raw:
            return model
        model = Node(model.name, model.props, [copy.deepcopy(c) if c.name == "Properties70" else c for c in model.children])
        e = rot.to_euler(raw[k][0], self.nodes[k].order)
        fbx.set_prop(model, "Lcl Rotation", "Lcl Rotation", "", "A", *map(float, e))
        if k == self.map["Hips"]:
            fbx.set_prop(model, "Lcl Translation", "Lcl Translation", "", "A", *map(float, hips_t[0]))
        return model


# -- animation records ------------------------------------------------------------------------
def add_animation(doc: Node, channels, fps: float, take: str):
    """Append one take.  ``channels``: (model id, 'T'|'R', (frames, 3) values)."""
    objects, con = doc.find("Objects"), doc.find("Connections")
    used = {o.value(0) for o in objects.children if o.props}
    counter = [max([i for i in used if isinstance(i, int)] + [1_000_000]) + 1000]

    def new_id():
        counter[0] += 1
        return counter[0]

    frames = len(channels[0][2])
    times = np.round(np.arange(frames) * (KTIME / fps)).astype(np.int64)
    stop = int(times[-1]) if frames else 0
    stack, layer = new_id(), new_id()
    s = objects.add("AnimationStack", L(stack), f"{take}\x00\x01AnimStack", "")
    for key, v in (("LocalStart", 0), ("LocalStop", stop), ("ReferenceStart", 0), ("ReferenceStop", stop)):
        fbx.set_prop(s, key, "KTime", "Time", "", L(v))
    objects.add("AnimationLayer", L(layer), "BaseLayer\x00\x01AnimLayer", "")
    con.add("C", "OO", L(stack), L(0))
    con.add("C", "OO", L(layer), L(stack))
    n_curves = 0
    for model, kind, values in channels:
        prop = "Lcl Translation" if kind == "T" else "Lcl Rotation"
        cn = new_id()
        node = objects.add("AnimationCurveNode", L(cn), f"{kind}\x00\x01AnimCurveNode", "")
        for a, axis in enumerate("XYZ"):
            fbx.set_prop(node, f"d|{axis}", "Number", "", "A", float(values[0, a]))
        con.add("C", "OO", L(cn), L(layer))
        con.add("C", "OP", L(cn), L(model), prop)
        for a, axis in enumerate("XYZ"):
            cid = new_id()
            n_curves += 1
            c = objects.add("AnimationCurve", L(cid), "\x00\x01AnimCurve", "")
            c.add("Default", float(values[0, a]))
            c.add("KeyVer", 4008)
            c.add("KeyTime", times.astype("<i8"))
            c.add("KeyValueFloat", np.asarray(values[:, a], "<f4"))
            c.add("KeyAttrFlags", np.array([0x4], "<i4"))  # linear between per-frame keys
            c.add("KeyAttrDataFloat", np.zeros(4, "<f4"))
            c.add("KeyAttrRefCount", np.array([frames], "<i4"))
            con.add("C", "OP", L(cid), L(cn), f"d|{axis}")

    defs = doc.find("Definitions")
    if defs is not None:
        fresh = Node("Definitions", defs.props, [c for c in defs.children if not (c.name == "ObjectType" and str(c.value(0, "")).startswith("Animation"))])
        doc.children[doc.children.index(defs)] = fresh
        for name, count in (("AnimationStack", 1), ("AnimationLayer", 1), ("AnimationCurveNode", len(channels)), ("AnimationCurve", n_curves)):
            fresh.add("ObjectType", name).add("Count", count)
        tally: dict[str, int] = {}
        for o in objects.children:
            tally[o.name] = tally.get(o.name, 0) + 1
        for i, c in enumerate(fresh.children):
            if c.name == "ObjectType" and c.value(0) in tally:
                fresh.children[i] = Node("ObjectType", c.props, [Node("Count", [("I", tally[c.value(0)])])] + [x for x in c.children if x.name != "Count"])
    takes = Node("Takes")
    takes.add("Current", take)
    tk = takes.add("Take", take)
    tk.add("FileName", f"{take}.tak")
    tk.add("LocalTime", L(0), L(stop))
    tk.add("ReferenceTime", L(0), L(stop))
    doc.children = [takes if c.name == "Takes" else c for c in doc.children]
    if doc.find("Takes") is None:
        doc.children.append(takes)
    gs = doc.find("GlobalSettings")
    if gs is not None:
        gs = copy.deepcopy(gs)
        doc.children = [gs if c.name == "GlobalSettings" else c for c in doc.children]
        mode = {120: 1, 100: 2, 60: 3, 50: 4, 48: 5, 30: 6, 25: 10, 24: 11}.get(round(fps)) if abs(fps - round(fps)) < 1e-3 else (13 if abs(fps - 23.976) < 2e-3 else 14)
        fbx.set_prop(gs, "TimeMode", "enum", "", "", mode or 14)
        fbx.set_prop(gs, "CustomFrameRate", "double", "Number", "", float(fps))
        fbx.set_prop(gs, "TimeSpanStart", "KTime", "Time", "", L(0))
        fbx.set_prop(gs, "TimeSpanStop", "KTime", "Time", "", L(stop))


# -- skeleton-only documents ---------------------------------------------------------------------
def skeleton_document(prop) -> Node:
    """A complete FBX document holding just a Mixamo skeleton with the given proportions."""
    from . import skeleton as sk

    pos = prop.rest_positions()
    root = Node("")
    head = root.add("FBXHeaderExtension")
    head.add("FBXHeaderVersion", 1003)
    head.add("FBXVersion", 7400)
    head.add("Creator", "NewMotion")
    root.add("Creator", "NewMotion")
    gs = root.add("GlobalSettings")
    gs.add("Version", 1000)
    for key, v in (("UpAxis", 1), ("UpAxisSign", 1), ("FrontAxis", 2), ("FrontAxisSign", 1), ("CoordAxis", 0), ("CoordAxisSign", 1), ("OriginalUpAxis", 1), ("OriginalUpAxisSign", 1)):
        fbx.set_prop(gs, key, "int", "Integer", "", v)
    fbx.set_prop(gs, "UnitScaleFactor", "double", "Number", "", 1.0)
    fbx.set_prop(gs, "OriginalUnitScaleFactor", "double", "Number", "", 1.0)
    docs = root.add("Documents")
    docs.add("Count", 1)
    d = docs.add("Document", L(900001), "Scene", "Scene")
    d.add("RootNode", L(0))
    root.add("References")
    defs = root.add("Definitions")
    defs.add("Version", 100)
    defs.add("Count", 2 * sk.N + 1)
    for n, c in (("GlobalSettings", 1), ("Model", sk.N), ("NodeAttribute", sk.N)):
        defs.add("ObjectType", n).add("Count", c)
    objects, con = root.add("Objects"), root.add("Connections")
    world = _bone_frames(pos)
    pose = Node("Pose", [L(950000), ("S", "Rest\x00\x01Pose"), ("S", "BindPose")])
    pose.add("Type", "BindPose")
    pose.add("Version", 100)
    pose.add("NbPoseNodes", sk.N)
    for i, name in enumerate(sk.BONES):
        p = sk.PARENT[i]
        rel = world[p].T @ world[i] if p >= 0 else world[i]
        t = (world[p].T @ (pos[i] - pos[p]) if p >= 0 else pos[i]) * 100
        attr = objects.add("NodeAttribute", L(200000 + i), f"mixamorig:{name}\x00\x01NodeAttribute", "LimbNode")
        attr.add("TypeFlags", "Skeleton")
        m = objects.add("Model", L(100000 + i), f"mixamorig:{name}\x00\x01Model", "LimbNode")
        m.add("Version", 232)
        fbx.set_prop(m, "PreRotation", "Vector3D", "Vector", "", *map(float, rot.to_euler(rel)))
        fbx.set_prop(m, "RotationActive", "bool", "", "", 1)
        fbx.set_prop(m, "InheritType", "enum", "", "", 1)
        fbx.set_prop(m, "Lcl Translation", "Lcl Translation", "", "A", *map(float, t))
        fbx.set_prop(m, "Lcl Rotation", "Lcl Rotation", "", "A", 0.0, 0.0, 0.0)
        fbx.set_prop(m, "Lcl Scaling", "Lcl Scaling", "", "A", 1.0, 1.0, 1.0)
        m.add("Shading", True)
        m.add("Culling", "CullingOff")
        con.add("C", "OO", L(100000 + i), L(100000 + p if p >= 0 else 0))
        con.add("C", "OO", L(200000 + i), L(100000 + i))
        g = np.eye(4)
        g[:3, :3], g[:3, 3] = world[i], pos[i] * 100
        pn = pose.add("PoseNode")
        pn.add("Node", L(100000 + i))
        pn.add("Matrix", g.T.ravel().astype("<f8"))
    objects.children.append(pose)
    root.add("Takes").add("Current", "")
    return root


def _bone_frames(pos):
    """World frames in Mixamo's convention: y along the bone, z towards its front."""
    from . import skeleton as sk

    out = np.tile(np.eye(3), (sk.N, 1, 1))
    for a, b in sk.SEGMENTS:
        if a == 0:
            continue
        y = rot.unit(pos[b] - pos[a])
        z = rot.unit(sk.FRONT[a] - (sk.FRONT[a] @ y) * y)
        out[a] = np.stack([np.cross(y, z), y, z], 1)
    for i in np.flatnonzero(sk.IS_END):
        out[i] = out[sk.PARENT[i]]
    return out
