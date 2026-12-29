import numpy as np
import pytest

from newmotion.core import fbx, fbx_scene, rot, solver
from newmotion.core import skeleton as sk


def random_motion(t=20, seed=0, amount=0.5):
    rng = np.random.default_rng(seed)
    phase, amp = rng.uniform(0, 6, (sk.N, 3)), rng.normal(0, amount, (sk.N, 3))
    u = np.linspace(0, 2, t)[:, None, None]
    local = rot.exp(np.sin(u + phase) * amp)
    root = np.stack([np.linspace(0, 1, t), 1 + 0.05 * np.sin(np.linspace(0, 5, t)), np.linspace(0, -0.5, t)], 1)
    return solver.Pose(local, root)


def test_skeleton_matches_mixamo():
    assert sk.N == 65 and len(sk.SEGMENTS) == 52
    joints, offs, seg, frac = sk.marker_points(sk.Proportions().offsets())
    assert len(joints) == 52 * 3 and set(frac) == {0.25, 0.5, 0.75}
    left, right = sk.INDEX["LeftHandPinky4"], sk.INDEX["RightHandPinky4"]
    p = sk.Proportions().rest_positions()
    assert np.allclose(p[left] * [-1, 1, 1], p[right])


@pytest.mark.parametrize("order", range(6))
def test_euler_round_trip(order):
    m = rot.exp(np.random.default_rng(order).normal(size=(200, 3)))
    assert np.allclose(rot.from_euler(rot.to_euler(m, order), order), m)


def test_unwrap_is_continuous():
    m = rot.exp(np.array([[0, 0, a] for a in np.linspace(0, 12, 200)]))
    e = rot.unwrap_euler(rot.to_euler(m))
    assert np.abs(np.diff(e, axis=0)).max() < 10
    assert np.allclose(rot.from_euler(e), m)


def test_jacobian_matches_finite_differences():
    off = sk.Proportions().offsets()
    pose = random_motion(2)
    j, o, *_ = sk.marker_points(off)
    pts = solver.PointSet(j, o)
    active = sk.BODY + sk.FINGER["Left"]
    g, p = pose.fk(off)
    jac = pts.jacobian(pts.positions(g, p), p, active, True)
    rng = np.random.default_rng(1)
    step = rng.normal(size=(2, jac.shape[-1])) * 1e-6
    a = pts.positions(*solver.apply_step(pose, g, active, step, True).fk(off))
    b = pts.positions(*solver.apply_step(pose, g, active, -step, True).fk(off))
    # simultaneous rotations commute to first order
    assert np.allclose((a - b) / 2e-6, np.einsum("tmkd,td->tmk", jac, step) / 1e-6, atol=1e-4)


def test_solver_recovers_motion(monkeypatch):
    monkeypatch.setattr(solver, "LIMITS", [])  # the random target ignores anatomy
    off = sk.Proportions().offsets()
    truth = random_motion(12, amount=0.12)
    truth.local[:, sk.IS_END] = np.eye(3)  # end joints carry no motion
    pts = solver.PointSet(np.r_[np.arange(sk.N), np.arange(sk.N)], np.r_[np.zeros((sk.N, 3)), sk.FRONT * 0.1])
    goal = pts.positions(*truth.fk(off))

    def build(n, pose, g, p, jac):
        pos, j = jac(pts)
        n.linear(j, np.full(pos.shape[:2], 1e4), pos - goal)
        n.smooth(j, pos, np.full((len(pos) - 2, pos.shape[1]), 1e-3), 2)

    start = solver.Pose.rest(12)
    active = sk.BODY + sk.FINGER["Left"] + sk.FINGER["Right"]
    got, _ = solver.minimise(start, off, active, build, iterations=20, prior=1e-7, tol=1e-9)
    assert np.abs(pts.positions(*got.fk(off)) - goal).max() < 2e-3


def test_banded_solution_equals_dense():
    rng = np.random.default_rng(0)
    t, d = 6, 4
    n = solver.Normal(t, d)
    jac, pos = rng.normal(size=(t, 5, 3, d)), rng.normal(size=(t, 5, 3))
    n.linear(jac, np.ones((t, 5)), pos)
    n.smooth(jac, pos, np.full((t - 2, 5), 0.7), 2)
    n.smooth(jac, pos, np.full((t - 1, 5), 0.3), 1)
    full = np.zeros((t * d, t * d))
    for k in range(3):
        for i in range(t - k):
            full[i * d : i * d + d, (i + k) * d : (i + k) * d + d] = n.h[k][i]
            full[(i + k) * d : (i + k) * d + d, i * d : i * d + d] = n.h[k][i].T
    full += 1e-6 * np.eye(t * d)
    assert np.allclose(n.solve(0).ravel(), -np.linalg.solve(full, n.g.ravel()), atol=1e-6)


def test_fbx_binary_round_trip(tmp_path):
    doc = fbx_scene.skeleton_document(sk.Proportions())
    fbx.save(doc, tmp_path / "a.fbx")
    again = fbx.parse(tmp_path / "a.fbx")
    assert [c.name for c in again.children if c.name not in ("FileId", "CreationTime")] == [c.name for c in doc.children]
    assert len(again.find("Objects").children) == len(doc.find("Objects").children)


def test_fbx_rejects_garbage(tmp_path):
    (tmp_path / "x.fbx").write_bytes(b"hello")
    with pytest.raises(fbx.FbxError):
        fbx.parse(tmp_path / "x.fbx")


def test_ascii_fbx():
    text = """; FBX 7.4.0 project file
FBXHeaderExtension:  {
	FBXVersion: 7400
}
Objects:  {
	Model: 12, "Model::mixamorig:Hips", "LimbNode" {
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",0,99.5,1
		}
		Shading: Y
	}
	Geometry: 13, "Geometry::", "Mesh" {
		Vertices: *6 {
			a: 0,1,2,
3,4,5
		}
	}
}
Connections:  {
	C: "OO",12,0
}
"""
    root, version = fbx._parse_ascii(text)
    assert version == 7400
    m = root.find("Objects").find("Model")
    assert fbx.obj_name(m) == "mixamorig:Hips" and fbx.props70(m)["Lcl Translation"] == [0.0, 99.5, 1.0]
    assert root.find("Objects").find("Geometry").child_value("Vertices").tolist() == [0, 1, 2, 3, 4, 5]


def test_export_reproduces_motion(tmp_path):
    """Export, re-import, evaluate the curves and compare every joint with the source motion."""
    prop = sk.Proportions().rescaled(1.62)
    char = fbx_scene.FbxCharacter(doc=fbx_scene.skeleton_document(prop))
    motion = random_motion(15)
    g, p = motion.fk(prop.offsets())
    _, _, glob = char.retarget(g, motion.root, prop.hip_height)
    k = [char.map[b] for b in sk.BONES]
    assert np.abs(glob[:, k][..., :3, 3] * 0.01 - p).max() < 1e-6
    char.export(tmp_path / "m.fbx", g, motion.root, prop.hip_height, 24)
    assert np.abs(evaluate(tmp_path / "m.fbx")[:, k] - p).max() < 1e-4


def evaluate(path):
    """World joint positions (metres) from the animation curves of an exported file."""
    c = fbx_scene.FbxCharacter(path)
    curves = {}
    for s, d, kind, prop in c.links:
        if c.by_id.get(s) is not None and c.by_id[s].name == "AnimationCurve":
            curves.setdefault(d, {})[prop] = np.asarray(c.by_id[s].child_value("KeyValueFloat"), float)
    t = len(next(iter(curves.values()))["d|X"])
    chan = {}
    for s, d, kind, prop in c.links:
        if s in curves and kind == "OP":
            chan[(d, prop)] = np.stack([curves[s][f"d|{a}"] for a in "XYZ"], 1)
    local = np.empty((t, len(c.nodes), 4, 4))
    for k, n in enumerate(c.nodes):
        r = chan.get((n.id, "Lcl Rotation"))
        local[:, k] = n.local(chan.get((n.id, "Lcl Translation")), rot.from_euler(r, n.order) if r is not None else None)
    return c.locals_to_globals(local)[..., :3, 3] * 0.01


def test_adapted_networks_keep_their_results(tmp_path):
    """The rewrite for shorter clips, on a tiny network laid out like the real one."""
    onnx = pytest.importorskip("onnx")
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
    from newmotion.core import tune

    table = np.random.default_rng(0).normal(size=(1, 243, 1, 512)).astype("f4")
    nodes = [
        helper.make_node("Constant", [], ["shape"], value=numpy_helper.from_array(np.array([-1, 243, 17, 512]), "shape")),
        helper.make_node("Reshape", ["input", "shape"], ["x"]),
        helper.make_node("Add", ["x", "table"], ["output"]),
    ]
    io = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 243, 17, 512]) for n in ("input", "output")]
    m = helper.make_model(helper.make_graph(nodes, "g", io[:1], io[1:], [numpy_helper.from_array(table, "table")]), opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    src = tmp_path / "net.onnx"
    onnx.save(m, str(src))
    path = tune.build(src, "any")
    assert path == tune.build(src, "any") and [p.name for p in tmp_path.glob("*.tmp")] == []
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for t in (5, 243):
        x = np.ones((1, t, 17, 512), "f4")
        assert np.array_equal(s.run(None, {"input": x})[0], x + table[:, :t])


def test_faster_device_is_chosen_and_remembered(monkeypatch, tmp_path):
    from newmotion.core import models

    (tmp_path / models._BENCH).write_bytes(b"")
    monkeypatch.setattr(models, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(models, "_gpu_provider", lambda: "DmlExecutionProvider")
    monkeypatch.setattr(models, "_force", None)
    monkeypatch.setattr(models, "_choice", None)
    monkeypatch.setattr(models, "_make_session", lambda name, device: device)
    timed = []
    monkeypatch.setattr(models, "_time_model", lambda s: timed.append(s) or {"gpu": 900.0, "cpu": 300.0}[s])
    assert models._device() == "cpu" and timed == ["gpu", "cpu"]
    monkeypatch.setattr(models, "_choice", None)
    assert models._device() == "cpu" and len(timed) == 2  # remembered on disk
    monkeypatch.setattr(models, "_hardware_key", lambda: "another computer")
    monkeypatch.setattr(models, "_choice", None)
    monkeypatch.setattr(models, "_time_model", lambda s: 20.0)
    assert models._device() == "gpu"


def test_exported_angles_hold_between_frames():
    """A spinning, slightly leaning body must not swing off its path between two keys."""
    t = np.arange(40)
    yaw = rot.exp(np.stack([0 * t, np.radians(30.0 * t), 0 * t], 1))
    m = yaw @ rot.exp(np.array([0.12, 0.0, 0.2]))
    for order in (0, 1, 4):
        at, e = rot.euler_keys(m, order)
        assert set(t) <= set(at) and (np.diff(at) > 0).all()
        fine = np.linspace(0, 39, 39 * 8 + 1)
        got = rot.from_euler(np.stack([np.interp(fine, at, c) for c in e.T], 1), order)
        i = np.minimum(fine.astype(int), 38)
        true = rot.slerp(m[i], m[i + 1], fine - i)
        off = np.degrees(np.linalg.norm(rot.log(np.swapaxes(got, 1, 2) @ true), axis=1))
        assert off.max() < 1.5
    still = np.tile(np.eye(3), (10, 1, 1))
    assert len(rot.euler_keys(still)[0]) == 10  # nothing extra where it is not needed
