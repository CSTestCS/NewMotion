"""OpenGL preview: character, skeleton, scanned location and camera path."""
from __future__ import annotations

import os
import sys
import time

import cv2
import moderngl
import numpy as np
from PySide6.QtCore import QByteArray, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QOpenGLContext, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..core import rot
from ..core import skeleton as sk

_MESH_VS = """
#version 330
uniform mat4 u_view_proj; uniform mat4 u_world;
layout(std140) uniform Bones { mat4 bones[256]; };
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv; in uvec4 in_joints; in vec4 in_weights;
out vec3 v_nrm; out vec2 v_uv; out vec3 v_pos;
void main() {
    mat4 m = bones[in_joints.x] * in_weights.x + bones[in_joints.y] * in_weights.y + bones[in_joints.z] * in_weights.z + bones[in_joints.w] * in_weights.w;
    vec4 p = u_world * (m * vec4(in_pos, 1.0));
    v_pos = p.xyz; v_uv = in_uv; v_nrm = mat3(u_world) * (mat3(m) * in_nrm);
    gl_Position = u_view_proj * p;
}
"""
_MESH_FS = """
#version 330
uniform vec3 u_colour; uniform bool u_textured; uniform sampler2D u_tex; uniform vec3 u_eye; uniform float u_alpha;
in vec3 v_nrm; in vec2 v_uv; in vec3 v_pos; out vec4 f;
void main() {
    vec3 n = normalize(v_nrm), e = normalize(u_eye - v_pos);
    if (dot(n, e) < 0.0) n = -n;
    vec3 c = u_textured ? texture(u_tex, v_uv).rgb : u_colour;
    float key = max(dot(n, normalize(vec3(0.5, 0.9, 0.6))), 0.0), fill = max(dot(n, e), 0.0);
    f = vec4(c * (0.28 + 0.62 * key + 0.25 * fill), u_alpha);
}
"""
_FLAT_VS = """
#version 330
uniform mat4 u_view_proj; uniform float u_size;
in vec3 in_pos; in vec4 in_col; out vec4 v_col;
void main() { gl_Position = u_view_proj * vec4(in_pos, 1.0); v_col = in_col; gl_PointSize = clamp(u_size / gl_Position.w, 1.0, 9.0); }
"""
_FLAT_FS = "#version 330\nin vec4 v_col; out vec4 f; void main() { f = v_col; }"
_QUAD_VS = "#version 330\nin vec2 in_pos; out vec2 v; uniform vec4 u_rect; void main() { v = vec2(in_pos.x, 1.0 - in_pos.y); gl_Position = vec4(mix(u_rect.xy, u_rect.zw, in_pos), 0.9999, 1.0); }"
_QUAD_FS = "#version 330\nuniform sampler2D u_tex; in vec2 v; out vec4 f; void main() { f = vec4(texture(u_tex, v).rgb, 1.0); }"


class _QtLoader:
    """Lets moderngl resolve functions through Qt, so any GL implementation Qt chose works."""

    def __init__(self):
        self.ctx = QOpenGLContext.currentContext()

    def load_opengl_function(self, name):
        p = self.ctx.getProcAddress(QByteArray(name.encode()))
        return int(p) if p else 0

    load = load_opengl_function

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def release(self):
        pass


def software_rendering() -> bool:
    return os.environ.get("QT_OPENGL") == "software"


def configure_format():
    """Choose the graphics set-up.  Must run before the application object exists."""
    if sys.platform == "win32" and (software_rendering() or QSettings("NewMotion", "NewMotion").value("software_gl", False, bool)):
        # The renderer bundled with Qt works without a graphics driver, but offers an old version unless told otherwise.
        os.environ.update(QT_OPENGL="software", MESA_GL_VERSION_OVERRIDE="3.3", MESA_GLSL_VERSION_OVERRIDE="330")
    f = QSurfaceFormat()
    f.setVersion(3, 3)
    f.setProfile(QSurfaceFormat.CoreProfile)
    f.setDepthBufferSize(24)
    f.setSamples(4)
    QSurfaceFormat.setDefaultFormat(f)


def _perspective(fy, aspect, near=0.05, far=200.0):
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = fy / aspect, fy
    m[2, 2], m[2, 3] = -(far + near) / (far - near), -2 * far * near / (far - near)
    m[3, 2] = -1
    return m


_A, _B = np.array(sk.SEGMENTS).T


def bone_shapes(P, R):
    """Triangles (N, 3) and colours (N, 4) of the bones of one pose."""
    d = P[_B] - P[_A]
    n = np.linalg.norm(d, axis=1)
    k = n >= 1e-6
    a, b, d, n = P[_A][k], P[_B][k], d[k], n[k]
    front = np.einsum("nij,nj->ni", R[_A][k], np.asarray(sk.FRONT)[_A][k])
    side = rot.unit(np.cross(d, front))
    w = np.minimum(0.09 * n, 0.022)[:, None]
    c = a + 0.16 * d
    ring = np.stack([front * w, side * w, -front * w, -side * w], 1)
    after = np.roll(ring, -1, 1)
    mid = (ring + after) / 2
    # The front half is blue and the back half orange, as in the rig editor.
    ahead = np.einsum("nqi,ni->nq", mid, front) > 0
    base = np.where(ahead[..., None], [0.22, 0.78, 0.96], [1.0, 0.54, 0.24])
    lit = 0.55 + 0.45 * np.maximum(rot.unit(mid) @ np.array([0.4, 0.8, 0.45]), 0)
    col = np.concatenate([base * lit[..., None], np.ones((*lit.shape, 1))], 2)
    q, r = c[:, None] + ring, c[:, None] + after
    A, B = (np.broadcast_to(x[:, None], q.shape) for x in (a, b))
    return np.stack([A, q, r, B, r, q], 2).reshape(-1, 3), np.repeat(col.reshape(-1, 4), 6, 0)


class Viewport(QOpenGLWidget):
    key_pressed = Signal(object)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 300)
        self.setFocusPolicy(Qt.StrongFocus)
        self.ctx = None
        self.character = None  # fbx_scene.FbxCharacter
        self.globals = None  # (T, J, 4, 4) file-space node matrices of the retargeted model
        self.bone_pos = self.bone_rot = None  # canonical skeleton (T, 65, 3[,3])
        self.scene, self.shots, self.location = None, [], 0
        self.video_size = (16, 9)
        self.frame = 0
        self.film = False  # look through the tracked camera
        self.follow = True
        self.layers = {"mesh": True, "skeleton": True, "scan": True, "path": True, "video": True, "grid": True}
        self.yaw, self.pitch, self.dist, self.target = 0.5, 0.18, 4.0, np.array([0, 0.9, 0.0])
        self._dirty_mesh = self._dirty_scan = False
        self._video = None
        self._mouse = None
        self._meshes, self._scan, self._remap = [], None, None
        # While things move, slow graphics draw part of the scanned points; a still picture always has all of them.
        self._detail, self._moving = 1.0, False
        self._rest = QTimer(self, singleShot=True, interval=250)
        self._rest.timeout.connect(self._settle)

    def _move(self):
        self._moving = True
        self._rest.start()
        self.update()

    def _settle(self):
        self._moving = False
        if self._detail < 1:
            self.update()

    # -- data --------------------------------------------------------------------------
    def set_motion(self, pos, rots, valid=None):
        self.bone_pos, self.bone_rot, self.valid = pos, rots, valid
        self.update()

    def set_character(self, char, glob):
        if char is not self.character:
            self._dirty_mesh = True
        self.character, self.globals = char, glob
        self.update()

    def set_scene(self, scene, shots, video_size):
        self.scene, self.shots, self.video_size = scene, shots, video_size
        self._dirty_scan = True
        self.update()

    def set_frame(self, f, bgr=None):
        self.frame = f
        self._video = bgr
        if self.scene is not None:
            i = next((i for i, (a, b) in enumerate(self.shots) if a <= f < b), 0)
            li = self.scene.shot_location[i] if i < len(self.scene.shot_location) else 0
            if li != self.location:
                self.location, self._dirty_scan = li, True
        self._move()

    def focus_character(self):
        if self.bone_pos is not None:
            self.target = self.bone_pos[self.frame, 0].copy()
        self.dist = 4.0
        self.update()

    # -- GL --------------------------------------------------------------------------------
    def initializeGL(self):
        try:
            try:
                self.ctx = moderngl.create_context()
            except Exception:
                self.ctx = moderngl.create_context(context=_QtLoader())
            c = self.ctx
            self.mesh_prog = c.program(vertex_shader=_MESH_VS, fragment_shader=_MESH_FS)
            self.flat = c.program(vertex_shader=_FLAT_VS, fragment_shader=_FLAT_FS)
            self.quad = c.program(vertex_shader=_QUAD_VS, fragment_shader=_QUAD_FS)
            self.mesh_prog["Bones"].binding = 0
            self.bones = c.buffer(reserve=256 * 64, dynamic=True)
            self.quad_vao = c.vertex_array(self.quad, c.buffer(np.array([0, 0, 1, 0, 0, 1, 1, 1], "f4").tobytes()), "in_pos")
            self.video_tex = None
            self._dirty_mesh = self.character is not None
            self._dirty_scan = self.scene is not None
            self._meshes, self._scan = [], None
        except Exception as exc:
            self.ctx = None
            if sys.platform == "win32" and not software_rendering():
                QSettings("NewMotion", "NewMotion").setValue("software_gl", True)
                self.failed.emit("This computer's graphics driver cannot show the 3D preview. Restart NewMotion to use the built-in software renderer instead. Exporting works either way.")
            else:
                self.failed.emit(f"3D preview needs OpenGL 3.3: {exc}")

    def _upload_mesh(self):
        for m in self._meshes:
            for r in m[2]:
                r.release()
        self._meshes, self._dirty_mesh = [], False
        if self.character is None:
            return
        for sm in self.character.meshes:
            used, joints = np.unique(sm.joints, return_inverse=True)
            if len(used) > 256:  # keep the most influential bones
                w = np.bincount(sm.joints.ravel(), sm.weights.ravel(), minlength=used.max() + 1)[used]
                keep = np.sort(np.argsort(-w)[:256])
                lut = np.zeros(len(used), int)
                lut[keep] = np.arange(256)
                used, joints = used[keep], lut[joints]
            d = np.zeros(len(sm.positions), [("p", "f4", 3), ("n", "f4", 3), ("t", "f4", 2), ("j", "u4", 4), ("w", "f4", 4)])
            d["p"], d["n"], d["t"], d["j"], d["w"] = sm.positions, sm.normals, sm.uvs, joints.reshape(-1, 4), sm.weights
            vbo = self.ctx.buffer(d.tobytes())
            vao = self.ctx.vertex_array(self.mesh_prog, [(vbo, "3f 3f 2f 4u 4f", "in_pos", "in_nrm", "in_uv", "in_joints", "in_weights")])
            parts, res = [], [vao, vbo]
            for first, count, colour, tex in sm.batches:
                t = self._texture(tex) if tex else None
                if t:
                    res.append(t)
                parts.append((first, count, colour, t))
            self._meshes.append((sm, vao, res, parts, used))

    def _texture(self, data):
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        s = 2048 / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[::-1])
        t = self.ctx.texture((rgb.shape[1], rgb.shape[0]), 3, rgb.tobytes(), alignment=1)
        t.build_mipmaps()
        return t

    def _upload_scan(self):
        self._dirty_scan = False
        if self._scan:
            for r in self._scan[:2]:
                r.release()
        self._scan = None
        if self.scene is None or not self.scene.locations:
            return
        loc = self.scene.locations[self.location]
        if len(loc.points):
            d = np.zeros(len(loc.points), [("p", "f4", 3), ("c", "f4", 4)])
            # In random order, any first part of the points shows the whole place.
            o = np.random.default_rng(0).permutation(len(d))
            d["p"], d["c"][:, :3], d["c"][:, 3] = loc.points[o], loc.colors[o] / 255.0, 1
            vbo = self.ctx.buffer(d.tobytes())
            self._scan = (self.ctx.vertex_array(self.flat, [(vbo, "3f 4f", "in_pos", "in_col")]), vbo, len(d))

    def _draw(self, pos, col, mode, depth=True):
        if not len(pos):
            return
        d = np.concatenate([np.asarray(pos, "f4"), np.broadcast_to(np.asarray(col, "f4"), (len(pos), 4))], 1)
        vbo = self.ctx.buffer(d.astype("f4").tobytes())
        vao = self.ctx.vertex_array(self.flat, [(vbo, "3f 4f", "in_pos", "in_col")])
        if not depth:
            self.ctx.disable(moderngl.DEPTH_TEST)
        vao.render(mode)
        if not depth:
            self.ctx.enable(moderngl.DEPTH_TEST)
        vao.release()
        vbo.release()

    def camera(self):
        """(view matrix, projection, eye, NDC rectangle of the film frame or None)."""
        w, h = max(self.width(), 1), max(self.height(), 1)
        if self.film and self.scene is not None:
            s, f = self.scene, self.frame
            V = np.eye(4)
            flip = np.diag([1.0, -1, -1])
            V[:3, :3], V[:3, 3] = flip @ s.rotation[f], flip @ s.translation[f]
            vw, vh = self.video_size
            k = min(w / vw, h / vh)
            fy = 2 * s.focal[f] * k / h
            rx, ry = vw * k / w, vh * k / h
            return V, _perspective(fy, w / h), s.camera_centers()[f], (-rx, -ry, rx, ry)
        if self.follow and self.bone_pos is not None:
            t = self.bone_pos[min(self.frame, len(self.bone_pos) - 1), 0]
            self.target = np.array([t[0], self.target[1], t[2]])
        back = rot.exp([0, self.yaw, 0]) @ rot.exp([-self.pitch, 0, 0]) @ np.array([0, 0, 1.0])
        eye = self.target + back * self.dist
        right = rot.unit(np.cross([0, 1.0, 0], back))
        R = np.stack([right, np.cross(back, right), back])
        V = np.eye(4)
        V[:3, :3], V[:3, 3] = R, -R @ eye
        return V, _perspective(1 / np.tan(np.radians(21)), w / h), eye, None

    def paintGL(self):
        if self.ctx is None:
            return
        c = self.ctx
        start, moving = time.perf_counter(), self._moving
        ratio = self.devicePixelRatioF()
        fbo = c.detect_framebuffer(self.defaultFramebufferObject())
        fbo.use()
        c.viewport = (0, 0, int(self.width() * ratio), int(self.height() * ratio))
        c.clear(0.062, 0.07, 0.09, 1.0)
        c.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        c.disable(moderngl.CULL_FACE)
        if self._dirty_mesh:
            self._upload_mesh()
        if self._dirty_scan:
            self._upload_scan()
        V, P, eye, rect = self.camera()
        vp = (P @ V).T.astype("f4").tobytes()
        if rect is not None and self.layers["video"] and self._video is not None:
            self._draw_video(rect)
        self.flat["u_view_proj"].write(vp)
        self.flat["u_size"].value = 0.022 * self.height() * ratio
        film = rect is not None
        if self.layers["grid"] and not (film and self.layers["video"]):
            self._grid()
        if self._scan and self.layers["scan"] and not (film and self.layers["video"]):
            part = self._detail if moving else 1.0
            self.flat["u_size"].value = 0.022 * self.height() * ratio * min(part**-0.5, 2.0)
            self._scan[0].render(moderngl.POINTS, max(1, int(self._scan[2] * part)))
        if self.layers["path"] and not film:
            self._path()
        if self.layers["mesh"] and self.character is not None and self.globals is not None:
            self._mesh(vp, eye)
        if self.layers["skeleton"] and self.bone_pos is not None:
            self._skeleton(self.character is not None and self.layers["mesh"])
        if moving:
            c.finish()
            self._pace((time.perf_counter() - start) * 1000)

    def _pace(self, ms):
        """Aim for 25 ms per picture."""
        if ms > 30:
            self._detail = max(0.03, self._detail * max(0.3, 25 / ms))
        elif ms < 16:
            self._detail = min(1.0, self._detail * 1.25)

    def _draw_video(self, rect):
        img = self._video
        size = (img.shape[1], img.shape[0])
        if self.video_tex is None or self.video_tex.size != size:
            if self.video_tex:
                self.video_tex.release()
            self.video_tex = self.ctx.texture(size, 3, alignment=1)
        self.video_tex.write(np.ascontiguousarray(img[:, :, ::-1]).tobytes())
        self.video_tex.use(0)
        self.quad["u_rect"].value = tuple(map(float, rect))
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.quad_vao.render(moderngl.TRIANGLE_STRIP)
        self.ctx.enable(moderngl.DEPTH_TEST)

    def _grid(self):
        n, lines, cols = 10, [], []
        cx, cz = np.round(self.target[[0, 2]])
        for i in range(-n, n + 1):
            for a, b in (((i, -n), (i, n)), ((-n, i), (n, i))):
                lines += [(cx + a[0], 0, cz + a[1]), (cx + b[0], 0, cz + b[1])]
                cols += [(0.3, 0.33, 0.4, 1) if i % 5 else (0.42, 0.46, 0.56, 1)] * 2
        self._draw(lines, cols, moderngl.LINES)

    def _path(self):
        s = self.scene
        if s is None:
            return
        i = next((i for i, (a, b) in enumerate(self.shots) if a <= self.frame < b), 0)
        a, b = self.shots[i]
        eyes = s.camera_centers()
        seg = eyes[a:b]
        if len(seg) > 1:
            self._draw(np.repeat(seg, 2, 0)[1:-1], (1.0, 0.72, 0.3, 1), moderngl.LINES)
        R, c = s.rotation[self.frame], eyes[self.frame]
        w, h = np.array(self.video_size) / 2 / s.focal[self.frame] * 0.35
        k = np.array([[-w, -h, 0.35], [w, -h, 0.35], [w, h, 0.35], [-w, h, 0.35]]) @ R + c
        pts = [p for i in range(4) for p in (c, k[i], k[i], k[(i + 1) % 4])]
        top = (k[0] + k[1]) / 2 - R[1] * h * 0.5
        self._draw(pts + [k[0], top, top, k[1]], (1.0, 0.85, 0.5, 1), moderngl.LINES)

    def _mesh(self, vp, eye):
        f = min(self.frame, len(self.globals) - 1)
        p = self.mesh_prog
        p["u_view_proj"].write(vp)
        p["u_world"].write(self.character.to_world.T.astype("f4").tobytes())
        p["u_eye"].value = tuple(map(float, eye))
        p["u_alpha"].value = 1.0
        p["u_tex"].value = 0
        for sm, vao, _, parts, used in self._meshes:
            m = self.globals[f, used] @ sm.offsets[used]
            buf = np.tile(np.eye(4, dtype="f4"), (256, 1, 1))
            buf[: len(used)] = np.swapaxes(m, 1, 2)
            self.bones.write(buf.tobytes())
            self.bones.bind_to_uniform_block(0)
            for first, count, colour, tex in parts:
                p["u_textured"].value = tex is not None
                p["u_colour"].value = tuple(colour)
                if tex:
                    tex.use(0)
                vao.render(moderngl.TRIANGLES, count, first=first)

    def _skeleton(self, overlay):
        f = min(self.frame, len(self.bone_pos) - 1)
        P, R = self.bone_pos[f], self.bone_rot[f]
        tris, cols = bone_shapes(P, R)
        for j in (sk.INDEX["LeftUpLeg"], sk.INDEX["RightUpLeg"]):
            self._draw([P[0], P[j]], (0.8, 0.82, 0.86, 1), moderngl.LINES, not overlay)
        self._draw(tris, cols, moderngl.TRIANGLES, not overlay)

    # -- navigation -----------------------------------------------------------------------------
    def mousePressEvent(self, e):
        self.setFocus()
        self._mouse = e.position()

    def mouseMoveEvent(self, e):
        if self._mouse is None or self.film:
            return
        d = e.position() - self._mouse
        self._mouse = e.position()
        if e.buttons() & Qt.LeftButton and not e.modifiers() & Qt.ShiftModifier:
            self.yaw -= d.x() * 0.008
            self.pitch = float(np.clip(self.pitch + d.y() * 0.008, -1.45, 1.5))
        else:
            back = rot.exp([0, self.yaw, 0]) @ rot.exp([-self.pitch, 0, 0])
            k = self.dist * 0.0016
            self.target = self.target + back @ np.array([-d.x() * k, d.y() * k, 0])
        self._move()

    def wheelEvent(self, e):
        self.dist = float(np.clip(self.dist * 0.88 ** (e.angleDelta().y() / 120), 0.4, 80))
        self._move()

    def keyPressEvent(self, e):
        self.key_pressed.emit(e)
