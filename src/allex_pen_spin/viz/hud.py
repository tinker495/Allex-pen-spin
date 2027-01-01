"""Telemetry HUD renderer for ALLEX Pen-Spinning rollout and dissection videos."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Short 2-char tags matching core.allex_hand.ACTIVE_JOINT_NAMES (15 joints).
JOINT_SHORT_LABELS: tuple[str, ...] = (
    "TY", "TC", "TM",  # Thumb: Yaw, CMC, MCP
    "IA", "IM", "IP",  # Index: ABAD, MCP, PIP
    "MA", "MM", "MP",  # Middle: ABAD, MCP, PIP
    "RA", "RM", "RP",  # Ring: ABAD, MCP, PIP
    "LA", "LM", "LP",  # Little: ABAD, MCP, PIP
)

_FONT_REGULAR_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
_FONT_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)
_FONT_MONO_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)

# Color palette (RGBA)
_BG_DARK = (14, 19, 27, 210)
_RULE_LINE = (72, 118, 168, 165)
_TEXT_MAIN = (242, 246, 252, 255)
_TEXT_MUTED = (168, 182, 200, 255)
_GREEN = (52, 211, 153, 255)
_AMBER = (251, 191, 36, 255)
_RED = (248, 113, 113, 255)
_CYAN = (56, 189, 248, 255)
_BLUE = (96, 165, 250, 255)


@lru_cache(maxsize=64)
def _load_font(size: int, style: str = "regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = {
        "bold": _FONT_BOLD_CANDIDATES,
        "mono": _FONT_MONO_CANDIDATES,
        "regular": _FONT_REGULAR_CANDIDATES,
    }.get(style, _FONT_REGULAR_CANDIDATES)
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _status_color(status: str) -> tuple[int, int, int, int]:
    upper = status.upper()
    if any(k in upper for k in ("FAIL", "DROP", "TERM", "UNSTABLE", "LIMIT", "SOFT", "STIFF")):
        return (220, 68, 68, 235)
    if any(k in upper for k in ("TRUNC", "DONE", "COMPLETE", "TIMEOUT", "TIME_OUT")):
        return (46, 134, 222, 235)
    if any(k in upper for k in ("HOLD", "WAIT", "WARN", "GEAR", "CREEP")):
        return (217, 140, 20, 235)
    return (22, 163, 106, 235)


def _metric_color(value: float, warn: float, crit: float) -> tuple[int, int, int, int]:
    if value >= crit:
        return _RED
    if value >= warn:
        return _AMBER
    return _GREEN


def _torque_bar_color(norm_abs: float) -> tuple[int, int, int, int]:
    if norm_abs >= 0.85:
        return _RED
    if norm_abs >= 0.50:
        return _AMBER
    return _CYAN


def _reward_frac_color(frac: float) -> tuple[int, int, int, int]:
    """Higher is better: green >= 65%, amber >= 40%, red < 40% (docs/REWARD_CEILINGS.md)."""
    if frac >= 0.65:
        return _GREEN
    if frac >= 0.40:
        return _AMBER
    return _RED


def _parse_vec3(name: str, value: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.shape != (3,):
        raise ValueError(f"{name} must have 3 elements, got shape {np.asarray(value).shape}")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _format_vec3(vec: np.ndarray) -> str:
    return f"({vec[0]:+4.1f},{vec[1]:+4.1f},{vec[2]:+4.1f})"


def _omega_actual_color(omega_perp: np.ndarray, omega_cmd: np.ndarray | None) -> tuple[int, int, int, int]:
    if omega_cmd is None:
        return _CYAN
    err = float(np.linalg.norm(omega_perp - omega_cmd))
    ref = max(float(np.linalg.norm(omega_cmd)), 1.0)
    rel = err / ref
    if rel < 0.25:
        return _GREEN
    if rel < 0.60:
        return _AMBER
    return _RED


def draw_banner_label(
    frame: np.ndarray,
    text: str,
    *,
    subtitle: str | None = None,
    position: str = "top-left",
    accent: tuple[int, int, int] = (56, 189, 248),
) -> np.ndarray:
    """Stamp a crisp semi-transparent corner label onto an RGB uint8 frame."""
    h, w = frame.shape[:2]
    base = Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8)).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    title_size = max(13, min(22, h // 22))
    sub_size = max(11, title_size - 3)
    f_title = _load_font(title_size, "bold")
    f_sub = _load_font(sub_size, "regular")

    tb = draw.textbbox((0, 0), text, font=f_title)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    sw, sh = 0, 0
    if subtitle:
        sb = draw.textbbox((0, 0), subtitle, font=f_sub)
        sw, sh = sb[2] - sb[0], sb[3] - sb[1]

    pad_x, pad_y = 10, 6
    box_w = max(tw, sw) + pad_x * 2 + 6
    box_h = th + (sh + 4 if subtitle else 0) + pad_y * 2
    margin = 10

    x0 = margin if "left" in position else max(margin, w - box_w - margin)
    y0 = margin if "top" in position else max(margin, h - box_h - margin)

    draw.rounded_rectangle((x0, y0, x0 + box_w, y0 + box_h), radius=6, fill=_BG_DARK)
    draw.rectangle((x0, y0 + 4, x0 + 4, y0 + box_h - 4), fill=(*accent, 255))
    draw.text((x0 + pad_x + 4, y0 + pad_y - tb[1]), text, fill=_TEXT_MAIN, font=f_title)
    if subtitle:
        draw.text(
            (x0 + pad_x + 4, y0 + pad_y + th + 4),
            subtitle,
            fill=_TEXT_MUTED,
            font=f_sub,
        )

    out = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def _draw_torque_sparkbars(
    draw: ImageDraw.ImageDraw,
    torque_norm: np.ndarray,
    *,
    x0: int,
    y0: int,
    width: int,
    height: int,
    font_small: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    vals = np.asarray(torque_norm, dtype=np.float64).ravel()
    n = len(vals)
    if n == 0 or width < 40 or height < 18:
        return
    mags = np.clip(np.abs(np.nan_to_num(vals, nan=0.0)), 0.0, 1.0)
    peak_pct = 100.0 * float(mags.max())

    header = f"|tau/max| ({n}j) pk {peak_pct:4.0f}%"
    if draw.textlength(header, font=font_small) > width:
        header = f"tau pk {peak_pct:.0f}%"
    hb = draw.textbbox((0, 0), header, font=font_small)
    draw.text((x0, y0 - hb[1]), header, fill=_TEXT_MUTED, font=font_small)
    header_h = (hb[3] - hb[1]) + 3

    plot_y0 = y0 + header_h
    plot_y1 = y0 + height - 2
    plot_h = max(8, plot_y1 - plot_y0)

    # Subtle chart frame + 85% torque-excess threshold reference line.
    draw.rectangle((x0, plot_y0, x0 + width, plot_y1), fill=(26, 33, 46, 195), outline=(65, 80, 102, 160))
    thresh_y = round(plot_y1 - 0.85 * plot_h)
    draw.line((x0 + 1, thresh_y, x0 + width - 1, thresh_y), fill=(248, 113, 113, 120), width=1)

    # Extra spacing between the 5 fingers (3 joints each) when n == 15.
    finger_gaps = 4 if n == 15 else 0
    finger_gap_px = 3 if width >= 120 else 2
    inner_w = max(1, width - 4 - finger_gaps * finger_gap_px)
    step_x = inner_w / n
    bar_w = max(2, int(step_x) - 1)

    cursor_x = float(x0 + 2)
    for idx, mag in enumerate(mags):
        if n == 15 and idx > 0 and idx % 3 == 0:
            # Draw subtle finger separator hairline.
            sep_x = round(cursor_x + finger_gap_px * 0.5)
            draw.line((sep_x, plot_y0 + 1, sep_x, plot_y1 - 1), fill=(82, 98, 122, 140), width=1)
            cursor_x += finger_gap_px

        bx0 = round(cursor_x)
        bx1 = min(x0 + width - 2, max(bx0 + 1, bx0 + bar_w))
        bar_h = max(1, round(mag * (plot_h - 2)))
        by0 = max(plot_y0 + 1, plot_y1 - 1 - bar_h)
        color = _torque_bar_color(float(mag))
        draw.rectangle((bx0, by0, bx1, plot_y1 - 1), fill=color)
        cursor_x += step_x


def draw_rollout_hud(
    frame: np.ndarray,
    *,
    title: str,
    step: int,
    sim_time_s: float,
    reward: float | None = None,
    cum_reward: float | None = None,
    reward_frac_of_max: float | None = None,
    pen_pos_err_mm: float | None = None,
    pen_axis_err_deg: float | None = None,
    spin_rev: float | None = None,
    signed_spin_rev: float | None = None,
    max_vel_ratio: float | None = None,
    omega_cmd: Sequence[float] | np.ndarray | None = None,
    omega_perp: Sequence[float] | np.ndarray | None = None,
    status: str | None = None,
    torque_norm: Sequence[float] | np.ndarray | None = None,
    extra_tags: Mapping[str, str] | None = None,
) -> np.ndarray:
    """Draw a semi-transparent top bar and compact bottom telemetry HUD onto ``frame``.

    Preserves the exact input ``(H, W, 3)`` shape and ``uint8`` dtype without mutating
    the caller's array.
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"draw_rollout_hud expects an (H, W, 3) RGB array, got {arr.shape}")
    orig_dtype = arr.dtype
    rgb = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = rgb.shape[:2]

    base = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Scale typography gracefully for thumbnails (~240p) through HD (1080p).
    title_sz = max(12, min(18, h // 28))
    meta_sz = max(11, min(14, h // 34))
    small_sz = max(10, min(13, h // 38))
    f_title = _load_font(title_sz, "bold")
    f_meta = _load_font(meta_sz, "mono")
    f_small = _load_font(small_sz, "mono")

    # --- Top Bar (auto-adapts to 1 or 2 compact rows so text never overlaps) ---------------------
    pad_x = 10
    finite_rwd_frac = (
        float(reward_frac_of_max)
        if reward_frac_of_max is not None and math.isfinite(reward_frac_of_max)
        else None
    )
    right_parts = [f"step {step:04d}", f"t={sim_time_s:5.2f}s"]
    if reward is not None:
        right_parts.append(f"r={reward:+5.2f}")
    if cum_reward is not None:
        if finite_rwd_frac is not None:
            right_parts.append(f"R={cum_reward:6.1f} ({100.0 * finite_rwd_frac:.0f}%max)")
        else:
            right_parts.append(f"R={cum_reward:6.1f}")
    elif finite_rwd_frac is not None:
        right_parts.append(f"max={100.0 * finite_rwd_frac:.0f}%")
    right_str = " | ".join(right_parts)
    if draw.textlength(right_str, font=f_meta) > w - 2 * pad_x:
        right_str = " ".join(" ".join(part.split()) for part in right_parts)
        while meta_sz > 8 and draw.textlength(right_str, font=f_meta) > w - 2 * pad_x:
            meta_sz -= 1
            f_meta = _load_font(meta_sz, "mono")

    tb = draw.textbbox((0, 0), title, font=f_title)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    rb = draw.textbbox((0, 0), right_str, font=f_meta)
    rw, rh = rb[2] - rb[0], rb[3] - rb[1]

    st_text = str(status).upper() if status else ""
    if st_text:
        sb = draw.textbbox((0, 0), st_text, font=f_small)
        sw, sh = sb[2] - sb[0], sb[3] - sb[1]
        pill_w, pill_h = sw + 12, sh + 6
    else:
        sb = (0, 0, 0, 0)
        pill_w, pill_h = 0, 0

    needed_single_w = pad_x + tw + (10 + pill_w if st_text else 0) + 18 + rw + pad_x
    if needed_single_w <= w:
        top_h = max(30, max(th, rh, pill_h) + 12)
        draw.rectangle((0, 0, w, top_h), fill=_BG_DARK)
        draw.line((0, top_h, w, top_h), fill=_RULE_LINE, width=1)

        title_y = (top_h - th) // 2 - tb[1]
        draw.text((pad_x, title_y), title, fill=_TEXT_MAIN, font=f_title)
        if st_text:
            pill_x0 = pad_x + tw + 10
            pill_y0 = (top_h - pill_h) // 2
            draw.rounded_rectangle(
                (pill_x0, pill_y0, pill_x0 + pill_w, pill_y0 + pill_h),
                radius=4,
                fill=_status_color(st_text),
            )
            draw.text(
                (pill_x0 + 6, pill_y0 + 3 - sb[1]),
                st_text,
                fill=(255, 255, 255, 255),
                font=f_small,
            )

        right_x = w - pad_x - rw
        right_y = (top_h - rh) // 2 - rb[1]
        draw.text((right_x, right_y), right_str, fill=_TEXT_MAIN, font=f_meta)
    else:
        row1_h = max(th, pill_h) + 10
        row2_h = rh + 8
        top_h = row1_h + row2_h
        draw.rectangle((0, 0, w, top_h), fill=_BG_DARK)
        draw.line((0, top_h, w, top_h), fill=_RULE_LINE, width=1)

        # Row 1: Title on left (truncated with ellipsis only if wider than row), status pill on right.
        max_title_w = w - 2 * pad_x - (pill_w + 10 if st_text else 0)
        disp_title = title
        if tw > max_title_w and len(disp_title) > 6:
            while len(disp_title) > 4:
                cand = disp_title[:-1] + "..."
                if draw.textbbox((0, 0), cand, font=f_title)[2] <= max_title_w:
                    disp_title = cand
                    break
                disp_title = disp_title[:-1]
        tb_d = draw.textbbox((0, 0), disp_title, font=f_title)
        draw.text((pad_x, (row1_h - (tb_d[3] - tb_d[1])) // 2 - tb_d[1]), disp_title, fill=_TEXT_MAIN, font=f_title)

        if st_text:
            pill_x0 = max(pad_x, w - pad_x - pill_w)
            pill_y0 = (row1_h - pill_h) // 2
            draw.rounded_rectangle(
                (pill_x0, pill_y0, pill_x0 + pill_w, pill_y0 + pill_h),
                radius=4,
                fill=_status_color(st_text),
            )
            draw.text(
                (pill_x0 + 6, pill_y0 + 3 - sb[1]),
                st_text,
                fill=(255, 255, 255, 255),
                font=f_small,
            )

        # Row 2: Telemetry step/time/reward strip cleanly aligned left.
        draw.text((pad_x, row1_h + (row2_h - rh) // 2 - rb[1] - 1), right_str, fill=_TEXT_MUTED, font=f_meta)

    # --- Bottom Bar -------------------------------------------------------------------------------
    omega_sym = "\u03c9" if isinstance(f_small, ImageFont.FreeTypeFont) else "w"
    cmd_vec = _parse_vec3("omega_cmd", omega_cmd) if omega_cmd is not None else None
    perp_vec = _parse_vec3("omega_perp", omega_perp) if omega_perp is not None else None

    chips: list[tuple[str, str, tuple[int, int, int, int]]] = []
    if signed_spin_rev is not None:
        chips.append(("NET", f"{signed_spin_rev:+z.2f}rev", _GREEN if signed_spin_rev >= 0 else _RED))
    if finite_rwd_frac is not None:
        pct = f"{100.0 * finite_rwd_frac:4.0f}%"
        label, value = ("RWD", f"{pct}max") if signed_spin_rev is not None else ("MAX", pct)
        chips.append((label, value, _reward_frac_color(finite_rwd_frac)))
    if pen_pos_err_mm is not None:
        chips.append(("POS", f"{pen_pos_err_mm:4.1f}mm", _metric_color(pen_pos_err_mm, 25.0, 45.0)))
    if pen_axis_err_deg is not None:
        chips.append(("AXIS", f"{pen_axis_err_deg:4.1f}deg", _metric_color(pen_axis_err_deg, 25.0, 50.0)))
    if spin_rev is not None:
        chips.append(("SPIN", f"{spin_rev:4.2f}rev", _CYAN))
    if max_vel_ratio is not None:
        chips.append(("VEL", f"{max_vel_ratio:4.2f}x", _metric_color(max_vel_ratio, 0.95, 1.15)))
    if cmd_vec is not None:
        chips.append((f"{omega_sym}_cmd", f"{_format_vec3(cmd_vec)}rad/s", _CYAN))
    if perp_vec is not None:
        chips.append((f"{omega_sym}_act", f"{_format_vec3(perp_vec)}rad/s", _omega_actual_color(perp_vec, cmd_vec)))
    if extra_tags:
        for k, v in extra_tags.items():
            chips.append((str(k), str(v), _BLUE))

    has_torque = torque_norm is not None and np.asarray(torque_norm).size > 0
    if chips or has_torque:
        spark_w = min(210, max(120, w // 3)) if has_torque else 0
        if has_torque and chips:
            # Leave room for a complete angular velocity vector even on 320px recordings.
            widest = max(draw.textlength(f"{k} {v}", font=f_small) for k, v, _ in chips)
            spark_w = max(80, min(spark_w, w - math.ceil(widest) - 2 * pad_x - 10))
        metrics_max_x = (w - spark_w - 16) if has_torque else (w - pad_x)
        max_row_w = max(80, metrics_max_x - pad_x)
        row_h = small_sz + 6

        # Pre-pack chips into wrapped rows so multi-metric Mimic/Blind HUDs never clip or collide.
        chip_rows: list[list[tuple[str, str, tuple[int, int, int, int], int, int]]] = []
        if chips:
            cur_row: list[tuple[str, str, tuple[int, int, int, int], int, int]] = []
            cur_w = 0
            for key_lbl, val_lbl, col in chips:
                kb = draw.textbbox((0, 0), f"{key_lbl} ", font=f_small)
                vb = draw.textbbox((0, 0), val_lbl, font=f_small)
                kw = kb[2] - kb[0]
                vw = vb[2] - vb[0]
                chip_w = kw + vw + 14
                if cur_row and cur_w + chip_w > max_row_w:
                    chip_rows.append(cur_row)
                    cur_row = []
                    cur_w = 0
                cur_row.append((key_lbl, val_lbl, col, kw, chip_w))
                cur_w += chip_w
            if cur_row:
                chip_rows.append(cur_row)

        min_bot_h = max(46 if has_torque else 30, (small_sz + 32) if has_torque else (meta_sz + 14))
        chips_bot_h = (len(chip_rows) * row_h + 10) if chip_rows else 0
        bot_h = max(min_bot_h, chips_bot_h)
        bot_y0 = h - bot_h
        draw.rectangle((0, bot_y0, w, h), fill=_BG_DARK)
        draw.line((0, bot_y0, w, bot_y0), fill=_RULE_LINE, width=1)

        if chip_rows:
            total_text_h = len(chip_rows) * row_h - 6
            start_y = bot_y0 + max(5, (bot_h - total_text_h) // 2)
            for row_idx, row in enumerate(chip_rows):
                cx = pad_x
                cy = start_y + row_idx * row_h
                for key_lbl, val_lbl, col, kw, chip_w in row:
                    draw.text((cx, cy), f"{key_lbl} ", fill=_TEXT_MUTED, font=f_small)
                    draw.text((cx + kw, cy), val_lbl, fill=col, font=f_small)
                    cx += chip_w

        if has_torque:
            _draw_torque_sparkbars(
                draw,
                np.asarray(torque_norm, dtype=np.float64),
                x0=w - spark_w - pad_x,
                y0=bot_y0 + 4,
                width=spark_w,
                height=bot_h - 8,
                font_small=f_small,
            )

    out = Image.alpha_composite(base, overlay).convert("RGB")
    result = np.asarray(out, dtype=np.uint8)
    if orig_dtype != np.uint8:
        return result.astype(orig_dtype)
    return result
