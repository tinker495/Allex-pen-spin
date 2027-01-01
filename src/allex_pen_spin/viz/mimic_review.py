"""Two synchronized MuJoCo cameras, rendered from recorded poses without re-simulating physics."""

from __future__ import annotations

import functools
import os
import subprocess

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..backends.gym_env.resources import ensure_assets
from ..core.allex_hand import PALM_POS_W, palm_rotation_w
from ..core.pen import NOMINAL_PEN

W, H, MAIN, HEADER, BOTTOM, FPS = 1024, 576, 674, 58, 54, 50
RIGHT = W - MAIN
BG = (14, 23, 35)
INK = (239, 246, 252)
MUTED = (166, 189, 211)
TEAL = (66, 227, 195)
GOLD = (255, 189, 82)
RED = (255, 111, 112)
TRACK = (49, 66, 84)
GROUP = {
    "noise": "NOISY",
    "pd": "PD ONLY",
    "single": "SINGLE",
}
LABELS = {
    "clip_completed": "CLIP COMPLETE",
    "pen_axis_limit": "AXIS LIMIT",
    "pen_pos_limit": "POSITION LIMIT",
    "dropped": "DROPPED",
    "unstable": "UNSTABLE",
}


@functools.lru_cache(maxsize=16)
def _font(size, mono):
    face = "DejaVuSansMono" if mono else "DejaVuSans-Bold"
    return ImageFont.truetype(face + ".ttf", size)


@functools.lru_cache(maxsize=4800)
def _label(text, size, color, mono=False):
    """Cache common metric values, clip names and frame numbers across episodes."""
    font = _font(size, mono)
    box = font.getbbox(text, anchor="lt")
    tile = Image.new("RGB", (box[2] + 2, size + 6), BG)
    ImageDraw.Draw(tile).text((0, 0), text, color, font=font, anchor="lt")
    return np.asarray(tile)


def _put(img, x, y, text, size=15, color=INK, mono=False):
    tile = _label(text, size, color, mono)
    img[y : y + tile.shape[0], x : x + tile.shape[1]] = tile


def _camera(m, name):
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = m.camera(name).id
    return camera


class ReviewRenderer:
    """Persistent EGL context per process. Both views share one framebuffer readback."""

    def __init__(self):
        m = self.model = mj.MjModel.from_xml_path(str(ensure_assets().pen_scene_mjcf))
        self.data = mj.MjData(m)
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        m.vis.quality.offsamples = 2
        m.vis.quality.shadowsize = 0
        floor = m.geom("floor").id
        m.geom_matid[floor] = -1
        m.geom_rgba[floor] = (0.20, 0.27, 0.35, 1)
        m.vis.headlight.ambient[:] = 0.40
        m.cam_pos[m.camera("top").id] = (0.077, 0.0, 0.82)
        m.cam_fovy[m.camera("top").id] = 38
        m.cam_fovy[m.camera("closeup").id] = 45
        self.ctx = mj.GLContext(W, H)
        self.ctx.make_current()
        self.render_ctx = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.render_ctx)
        self.scene = mj.MjvScene(m, maxgeom=300)
        self.options = mj.MjvOption()
        self.options.geomgroup[3:] = 0
        self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        self.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        self.main_camera, self.top_camera = _camera(m, "closeup"), _camera(m, "top")
        self.main = mj.MjrRect(0, BOTTOM, MAIN - 2, H - HEADER - BOTTOM)
        self.top = mj.MjrRect(MAIN, H - HEADER - RIGHT, RIGHT, RIGHT)
        self.viewport = mj.MjrRect(0, 0, W, H)
        self.buffer = np.empty((H, W, 3), np.uint8)
        self.palm = palm_rotation_w()
        self.focal = (
            0.5 * RIGHT / np.tan(np.deg2rad(m.cam_fovy[self.top_camera.fixedcamid]) / 2)
        )

    def close(self):
        self.render_ctx.free()
        self.ctx.free()

    def _render_views(self, frame):
        m, data, scene = self.model, self.data, self.scene
        data.qpos[:] = frame[: m.nq]
        # mjv_updateScene reads world geom transforms. Replaying saved poses needs no contact solve.
        mj.mj_fwdPosition(m, data)
        mj.mjv_updateScene(
            m, data, self.options, None, self.main_camera, mj.mjtCatBit.mjCAT_ALL, scene
        )
        mj.mjr_render(self.main, scene, self.render_ctx)
        mj.mjv_updateCamera(m, data, self.top_camera, scene)
        mj.mjr_render(self.top, scene, self.render_ctx)
        mj.mjr_readPixels(self.buffer, None, self.viewport, self.render_ctx)
        rgb = self.buffer[::-1]
        # Project into the fixed top camera so the reference stays visible behind fingers.
        pos, axis = frame[m.nq : m.nq + 6].reshape(2, 3)
        center = self.palm @ pos + PALM_POS_W
        direction = self.palm @ axis * NOMINAL_PEN.half_length
        camera_id = self.top_camera.fixedcamid
        ends = (
            np.array([center - direction, center + direction])
            - data.cam_xpos[camera_id]
        )
        xyz = ends @ data.cam_xmat[camera_id].reshape(3, 3)
        uv = RIGHT / 2 + self.focal * xyz[:, :2] * [-1, 1] / xyz[:, 2:]
        top = rgb[HEADER : HEADER + RIGHT, MAIN:]
        view = Image.fromarray(np.ascontiguousarray(top))
        draw = ImageDraw.Draw(view)
        segment = tuple(uv.ravel())
        draw.line(segment, fill=(0, 80, 62), width=4)
        draw.line(segment, fill=(59, 255, 192), width=2)
        for x, y in uv:
            draw.ellipse(
                (x - 3, y - 3, x + 3, y + 3), fill=(59, 255, 192), outline=(0, 80, 62)
            )
        top[:] = view
        return rgb

    def frame(self, frame, t, case, names):
        rgb = self._render_views(frame)
        cid, at, pos, angle, contacts = frame[-5:]
        final = t == case["steps"]
        accent = TEAL
        is_ref = case["group"] == "reference"
        status = "REFERENCE" if is_ref else "TRACKING"
        if final:
            status = LABELS[case["reason"]]
            accent = TEAL if case["success"] else RED
        rgb[:HEADER] = BG
        rgb[HEADER:, MAIN - 2 : MAIN] = BG
        rgb[HEADER + RIGHT :, MAIN:] = BG
        rgb[H - BOTTOM :] = BG
        rgb[0:HEADER, 0:5] = accent
        _put(rgb, 19, 9, "ALLEX   /   " + case["title"], 13, MUTED)
        _put(rgb, 19, 30, str(names[int(cid)]), 19)
        _put(
            rgb,
            424,
            10,
            "KINEMATIC  /  50 FPS"
            if is_ref
            else f"{GROUP[case['group']]}   /   SEED {case['seed']}",
            15,
            TEAL,
        )
        _put(rgb, 424, 34, f"FRAME {int(at):4d}   STEP {t:4d}", 14, MUTED, True)
        _put(rgb, MAIN + 16, 10, status, 17, accent)
        _put(rgb, MAIN + 16, 35, "TOP VIEW   /   GREEN = REFERENCE", 12, MUTED)
        _put(rgb, W - 100, 11, f"{t / FPS:5.2f} s", 17, INK, True)
        for dy, label, value, ceiling, unit in (
            (0, "Position", pos, 55, "mm"),
            (39, "Axis", angle, 65, "deg"),
        ):
            y = HEADER + RIGHT + 13 + dy
            color = (
                RED if value >= ceiling else GOLD if value >= ceiling * 0.7 else TEAL
            )
            _put(rgb, MAIN + 16, y, label, 15, MUTED)
            _put(
                rgb, MAIN + 139, y, f"{value:5.1f} / {ceiling} {unit}", 16, color, True
            )
            rgb[y + 23 : y + 26, MAIN + 16 : W - 16] = TRACK
            rgb[
                y + 23 : y + 26,
                MAIN + 16 : MAIN + 16 + int(min(1, value / ceiling) * (RIGHT - 32)),
            ] = color
        _put(rgb, MAIN + 16, H - BOTTOM - 24, "Contact links", 14, MUTED)
        _put(
            rgb, MAIN + 139, H - BOTTOM - 24, f"{int(contacts):5d} / 16", 15, INK, True
        )
        if is_ref:
            rgb[HEADER + RIGHT :, MAIN:] = BG
            _put(rgb, MAIN + 16, HEADER + RIGHT + 22, "Original motion", 19)
            _put(
                rgb,
                MAIN + 16,
                HEADER + RIGHT + 55,
                "Full clip without policy or physics",
                15,
                MUTED,
            )
        _put(
            rgb,
            18,
            H - 39,
            f"START   {case['clip']}   /   frame {case['start']}",
            15,
            MUTED,
        )
        rgb[-8:] = TRACK
        rgb[-8:, : int(W * t / case["steps"])] = accent
        return rgb

    def encode(self, case, trace, output, *, limit=None):
        with np.load(trace) as data:
            frames, names = data["frames"], data["names"].tolist()
            assert len(frames) == case["steps"] + 1 and self.model.nq == data["nq"]
            self.model.geom_size[:] = data["geom_size"]
            self.model.geom_pos[:] = data["geom_pos"]
        path = output.with_suffix(".partial.mp4")
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            f"{W}x{H}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-vf",
            "vflip",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-g",
            "50",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for t, row in enumerate(frames[:limit]):
                rgb = self.frame(row, t, case, names)
                if limit and t in (0, limit - 1):
                    Image.fromarray(rgb).save(output.with_suffix(f".{t}.png"))
                encoder.stdin.write(memoryview(self.buffer))
            for _ in range(40):
                encoder.stdin.write(memoryview(self.buffer))
        if encoder.returncode:
            raise RuntimeError(f"Encoder returned {encoder.returncode} on {output}")
        os.replace(path, output)
        return len(frames[:limit]) + 40
