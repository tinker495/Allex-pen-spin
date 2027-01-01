"""Video and GIF encoding plus frame layout helpers for ALLEX Pen-Spinning.

Supports two MP4 backends with graceful fallback:
1. ``imageio`` + ``imageio_ffmpeg`` (H.264 / yuv420p, preferred when installed)
2. OpenCV ``cv2.VideoWriter`` (mp4v fallback when ``imageio_ffmpeg`` is absent)

GIFs are encoded via Pillow with adaptive palettes and optional frame-budget subsampling
that preserves real-time playback speed.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _as_rgb_uint8(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected frame with shape (H, W, 3), got {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        if arr.size and float(np.nanmax(arr)) <= 1.0 + 1e-6 and float(np.nanmin(arr)) >= 0.0:
            arr = arr * 255.0
        arr = np.clip(np.rint(np.nan_to_num(arr, nan=0.0)), 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _crop_even(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    h2, w2 = h - (h % 2), w - (w % 2)
    if h2 < 2 or w2 < 2:
        raise ValueError(f"Frame dimensions must be at least 2x2, got {(h, w)}")
    return np.ascontiguousarray(frame[:h2, :w2])


def _write_mp4_imageio(frames: Sequence[np.ndarray], mp4_path: Path, fps: float) -> bool:
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        return False

    with imageio.get_writer(
        str(mp4_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=None,
    ) as writer:
        for frame in frames:
            writer.append_data(frame)
    return mp4_path.is_file() and mp4_path.stat().st_size > 0


def _write_mp4_opencv(frames: Sequence[np.ndarray], mp4_path: Path, fps: float) -> bool:
    try:
        import cv2
    except ImportError:
        return False

    h, w = frames[0].shape[:2]
    for fourcc_tag in ("mp4v", "avc1"):
        writer = cv2.VideoWriter(
            str(mp4_path),
            cv2.VideoWriter_fourcc(*fourcc_tag),
            float(fps),
            (w, h),
        )
        if not writer.isOpened():
            writer.release()
            continue
        try:
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        if mp4_path.is_file() and mp4_path.stat().st_size > 0:
            return True
    return False


def _write_gif_pillow(
    frames: Sequence[np.ndarray],
    gif_path: Path,
    *,
    fps: float,
    gif_scale: float,
    max_gif_frames: int | None,
    colors: int = 160,
) -> None:
    if max_gif_frames is not None and max_gif_frames > 0 and len(frames) > max_gif_frames:
        indices = np.linspace(0, len(frames) - 1, max_gif_frames).round().astype(int)
        # Preserve strictly unique frame indices if possible while keeping real-time speed.
        sampled = [frames[int(i)] for i in indices]
        effective_fps = fps * (len(sampled) / len(frames))
    else:
        sampled = list(frames)
        effective_fps = fps

    h, w = sampled[0].shape[:2]
    gif_w = max(2, int(round(w * gif_scale)))
    gif_h = max(2, int(round(h * gif_scale)))
    duration_ms = max(20, int(round(1000.0 / max(effective_fps, 1e-3))))

    pil_frames: list[Image.Image] = []
    for frame in sampled:
        img = Image.fromarray(frame)
        if (gif_w, gif_h) != (w, h):
            img = img.resize((gif_w, gif_h), Image.Resampling.LANCZOS)
        pil_frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=colors))

    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def save_mp4_and_gif(
    frames: Sequence[np.ndarray],
    out_stem: str | Path,
    *,
    fps: float = 25,
    gif_scale: float = 0.75,
    max_gif_frames: int | None = 250,
    gif_colors: int = 160,
) -> tuple[Path, Path]:
    """Save RGB frames to both ``<out_stem>.mp4`` and ``<out_stem>.gif``.

    Uses ``imageio`` + ``imageio_ffmpeg`` (H.264 yuv420p) when available, falling back to
    OpenCV ``mp4v``. GIFs use Pillow adaptive palettes and cap frames at ``max_gif_frames``
    while keeping playback duration aligned with ``fps``.
    """
    if not frames:
        raise ValueError("frames must be non-empty")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if gif_scale <= 0:
        raise ValueError(f"gif_scale must be positive, got {gif_scale}")

    stem = Path(out_stem)
    if stem.suffix.lower() in {".mp4", ".gif"}:
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    mp4_path = stem.with_suffix(".mp4")
    gif_path = stem.with_suffix(".gif")

    norm_frames = [_crop_even(_as_rgb_uint8(f)) for f in frames]
    target_shape = norm_frames[0].shape
    for idx, frame in enumerate(norm_frames):
        if frame.shape != target_shape:
            resized = Image.fromarray(frame).resize(
                (target_shape[1], target_shape[0]), Image.Resampling.LANCZOS
            )
            norm_frames[idx] = np.asarray(resized, dtype=np.uint8)

    wrote_mp4 = _write_mp4_imageio(norm_frames, mp4_path, float(fps))
    if not wrote_mp4:
        wrote_mp4 = _write_mp4_opencv(norm_frames, mp4_path, float(fps))
    if not wrote_mp4:
        raise RuntimeError(
            "Unable to write MP4: neither imageio+imageio_ffmpeg nor OpenCV (cv2) is available"
        )

    _write_gif_pillow(
        norm_frames,
        gif_path,
        fps=float(fps),
        gif_scale=float(gif_scale),
        max_gif_frames=max_gif_frames,
        colors=gif_colors,
    )
    return mp4_path, gif_path


def _resize_to_height(frame: np.ndarray, height: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if h == height:
        return frame
    new_w = max(1, int(round(w * (height / h))))
    return np.asarray(Image.fromarray(frame).resize((new_w, height), Image.Resampling.LANCZOS))


def _resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w == width:
        return frame
    new_h = max(1, int(round(h * (width / w))))
    return np.asarray(Image.fromarray(frame).resize((width, new_h), Image.Resampling.LANCZOS))


def hstack_frames(
    frames: Sequence[np.ndarray],
    *,
    gap: int = 4,
    bg: tuple[int, int, int] = (18, 22, 28),
) -> np.ndarray:
    """Horizontally stack RGB frames, matching heights cleanly with an optional divider gap."""
    if not frames:
        raise ValueError("hstack_frames requires at least one frame")
    norm = [_as_rgb_uint8(f) for f in frames]
    target_h = norm[0].shape[0]
    aligned = [_resize_to_height(f, target_h) for f in norm]
    if gap <= 0 or len(aligned) == 1:
        return np.ascontiguousarray(np.hstack(aligned))
    spacer = np.full((target_h, gap, 3), bg, dtype=np.uint8)
    parts: list[np.ndarray] = []
    for idx, frame in enumerate(aligned):
        if idx > 0:
            parts.append(spacer)
        parts.append(frame)
    return np.ascontiguousarray(np.hstack(parts))


def vstack_frames(
    frames: Sequence[np.ndarray],
    *,
    gap: int = 4,
    bg: tuple[int, int, int] = (18, 22, 28),
) -> np.ndarray:
    """Vertically stack RGB frames, matching widths cleanly with an optional divider gap."""
    if not frames:
        raise ValueError("vstack_frames requires at least one frame")
    norm = [_as_rgb_uint8(f) for f in frames]
    target_w = norm[0].shape[1]
    aligned = [_resize_to_width(f, target_w) for f in norm]
    if gap <= 0 or len(aligned) == 1:
        return np.ascontiguousarray(np.vstack(aligned))
    spacer = np.full((gap, target_w, 3), bg, dtype=np.uint8)
    parts: list[np.ndarray] = []
    for idx, frame in enumerate(aligned):
        if idx > 0:
            parts.append(spacer)
        parts.append(frame)
    return np.ascontiguousarray(np.vstack(parts))


def _stamp_panel_label(
    frame: np.ndarray,
    text: str,
    bg: tuple[int, int, int] = (16, 20, 28),
) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_size = max(13, min(22, frame.shape[0] // 22))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except OSError:
        font = ImageFont.load_default(size=font_size)
    left, top, right, bottom = draw.textbbox((10, 7), text, font=font)
    draw.rounded_rectangle(
        (left - 6, top - 4, right + 8, bottom + 5),
        radius=4,
        fill=(*bg, 210),
    )
    draw.text((10, 7), text, fill=(245, 248, 252, 255), font=font)
    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def make_comparison_grid(
    panels: Sequence[np.ndarray],
    *,
    ncols: int | None = None,
    labels: Sequence[str] | None = None,
    gap: int = 6,
    bg: tuple[int, int, int] = (18, 22, 28),
) -> np.ndarray:
    """Arrange RGB panels into a clean multi-column comparison grid."""
    if not panels:
        raise ValueError("make_comparison_grid requires at least one panel")
    norm = [_as_rgb_uint8(p) for p in panels]
    cell_h, cell_w = norm[0].shape[:2]
    sized = [
        p
        if p.shape[:2] == (cell_h, cell_w)
        else np.asarray(Image.fromarray(p).resize((cell_w, cell_h), Image.Resampling.LANCZOS))
        for p in norm
    ]
    if labels is not None:
        if len(labels) != len(sized):
            raise ValueError(f"labels length ({len(labels)}) must match panels length ({len(sized)})")
        sized = [_stamp_panel_label(p, lbl, bg=bg) if lbl else p for p, lbl in zip(sized, labels)]

    n = len(sized)
    if ncols is None:
        ncols = n if n <= 3 else int(np.ceil(np.sqrt(n)))
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))

    blank = np.full((cell_h, cell_w, 3), bg, dtype=np.uint8)
    rows: list[np.ndarray] = []
    for r in range(nrows):
        row_items = sized[r * ncols : (r + 1) * ncols]
        while len(row_items) < ncols:
            row_items.append(blank)
        rows.append(hstack_frames(row_items, gap=gap, bg=bg))
    return vstack_frames(rows, gap=gap, bg=bg)
