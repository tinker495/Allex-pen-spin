"""Record all Mimic cases once, render independently, and assemble a local review page.

Every run plays one clip from a given frame, once clean and several times with observation noise. Runs from the first
frame begin on the clip, as a deployed hand does. Runs from the middle begin in a state that already holds the pen
(``core.start_states``). Both are scored apart.
Use a frozen checkpoint. A source/weights fingerprint prevents combining unlike runs.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("MUJOCO_GL", "egl")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # Parallelism comes from the worker processes.

import argparse
import atexit
import hashlib
import html
import json
import multiprocessing as mp
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FPS = 50
FAILURES = ("unstable", "pen_pos_limit", "pen_axis_limit", "dropped")
TEMPLATE = Path(__file__).with_name("mimic_review.html")
RENDERER = None
_POLICY: Any = None


def _init_worker(checkpoint: str) -> None:
    global _POLICY
    from allex_pen_spin.viz.eval_policy import load_flashsac_policy

    _POLICY = load_flashsac_policy(checkpoint)


def select_clips(exclude_prefix: str | None = None) -> tuple[str, ...]:
    """Names of the multi-axis library in its order, without those that start with the prefix."""
    from allex_pen_spin.backends.gym_env import MULTI_AXIS_OPTIONS
    from allex_pen_spin.backends.gym_env.resources import multi_axis_clip_names

    names = multi_axis_clip_names(MULTI_AXIS_OPTIONS["clip_dir"])
    if exclude_prefix is None:
        return names
    selected = tuple(name for name in names if not name.startswith(exclude_prefix))
    if not selected or len(selected) == len(names):
        raise ValueError("The excluded prefix must match some but not all clips")
    return selected


def make_env(*, noise=False, clip_names=None):
    from allex_pen_spin.backends.gym_env import MULTI_AXIS_OPTIONS
    from allex_pen_spin.backends.gym_env.env import AllexPenSpinGymEnv

    options = MULTI_AXIS_OPTIONS if clip_names is None else {**MULTI_AXIS_OPTIONS, "clip_names": clip_names}
    return AllexPenSpinGymEnv(**options, obs_noise=noise)


def run_episode(
    seed: int, start: dict, *, noise: bool = False, zero_residual: bool = False,
    trace: Path | None = None, clip_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Play one clip from ``start`` to its last frame in a fresh environment.

    ``trace`` saves the exact pose of every step for offline rendering.
    """
    env = make_env(noise=noise, clip_names=clip_names)
    frames = []

    def snapshot(info):
        ep = env._episode
        ref = env.library.reference(np.array([ep.clip_id]), np.array([ep.time_step]))
        return np.r_[
            env.data.qpos, ref.pen_pos_palm[0], ref.pen_axis_palm[0],
            ep.clip_id, ep.time_step, info["pen_pos_err_mm"], info["pen_axis_err_deg"],
            np.count_nonzero(env._contacts()[0] > 0.05),
        ]

    obs, info = env.reset(seed=seed, options=start)
    if trace is not None:
        frames.append(snapshot(info))
    began = {"clip": info["clip"], "frame": info["time_step"]}
    total, steps, terminated, truncated = 0.0, 0, False, False
    while not (terminated or truncated):
        action = np.zeros(env.action_space.shape) if zero_residual else _POLICY(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total += float(reward)
        if trace is not None:
            frames.append(snapshot(info))
    result = {
        "seed": seed,
        "start": began,
        "steps": steps,
        "survived": not terminated,
        "terminated": terminated,
        "return": total,
        "reward_frac_of_max": total / (steps * float(env.max_step_reward)),
        "pen_spin_rad": float(info["pen_spin_rad"]),
        "causes": [name for name in FAILURES if env.conditions.get(name)] if terminated else [],
    }
    if trace is not None:
        np.savez(trace, frames=np.array(frames), names=env.library.names, nq=env.model.nq,
                 geom_size=env.model.geom_size, geom_pos=env.model.geom_pos)
    env.close()
    return result


def schedule(names, lengths, starts=10, noise_repeats=3, first_repeats=10, *, nearest=None, prefix="", pd=False):
    """Yield ``(id, group, seed, start, steps to the last frame)``.

    Clean runs come first, beginning with the first frame of every clip. Noisy runs and the optional PD-only
    runs repeat the same starts, with ``first_repeats`` noisy runs from each first frame. ``nearest(clip, frame)``
    moves a start to a frame that has a start state.
    """
    clean, seen = [], set()
    for j in range(starts):
        for i, (name, length) in enumerate(zip(names, lengths, strict=True)):
            if name.startswith(prefix):
                at = j * (int(length) - 1) // starts
                at = at if nearest is None else nearest(i, at)
                if (name, at) in seen:
                    continue
                seen.add((name, at))
                start = {"clip": name, "frame": at}
                clean.append((f"single_{i + 1:02d}_{j:02d}", "single", 10000 + i * starts + j, start, int(length) - 1 - at))
    yield from clean
    for key, _, seed, start, steps in clean:
        suffix = key.removeprefix("single_")
        if pd:
            yield f"pd_{suffix}", "pd", seed, start, steps
        for repeat in range(noise_repeats if start["frame"] else first_repeats):
            yield f"noise_{suffix}_{repeat}", "noise", seed + (repeat + 1) * 10000, start, steps


def score(results):
    """Completed runs and failures per minute. Late starts are short, so that a completed share alone flatters them."""
    failures = sum(not e["survived"] for e in results)
    minutes = sum(e["steps"] for e in results) / FPS / 60
    return {"episodes": len(results), "completed": len(results) - failures, "failures_per_minute": round(failures / max(minutes, 1e-9), 2)}


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(path)


def simulate(job, out, clip_names=None):
    key, group, seed, start, steps = job
    path = out / "traces" / key
    saved = path.with_suffix(".json")
    trace = path.with_suffix(".npz")
    if saved.exists() and trace.exists():
        return json.loads(saved.read_text())
    result = run_episode(
        seed,
        start,
        noise=group == "noise",
        zero_residual=group == "pd",
        trace=trace,
        clip_names=clip_names,
    )
    if result["start"] != start:
        raise ValueError((key, start, result["start"]))
    if result["survived"] and result["steps"] != steps:
        raise ValueError(f"{key} ended after {result['steps']} of {steps} steps without a failure")
    dump(saved, result)
    return result


def describe(job, episode, title):
    key, group, seed, _, _ = job
    success = episode["survived"]
    reason = "clip_completed" if success else episode["causes"][0]
    return {
        "id": key,
        "title": title,
        "group": group,
        "seed": seed,
        "clip": episode["start"]["clip"],
        "start": episode["start"]["frame"],
        "steps": episode["steps"],
        "fps": FPS,
        "reward": episode["return"],
        "success": success,
        "reason": reason,
        "video": f"cases/{key}.mp4",
    }


def reference_case(index, out, clip_names=None):
    """Full nominal kinematics, including the tails beyond any learned policy failure."""
    from allex_pen_spin.core.start_states import StartStates

    env = make_env(clip_names=clip_names)
    poses = StartStates.from_clips(env.library)
    try:
        clip = env.library.names[index]
        length = int(env.library.lengths[index])
        key = f"reference_{index + 1:02d}"
        trace = out / "traces" / (key + ".npz")
        if not trace.exists():
            frames = []
            for t in range(length):
                ref = env.library.reference(np.array([index]), np.array([t]))
                env._write_start(poses.lookup(np.array([index]), np.array([t])))
                frames.append(
                    np.r_[
                        env.data.qpos,
                        ref.pen_pos_palm[0],
                        ref.pen_axis_palm[0],
                        index,
                        t,
                        0.0,
                        0.0,
                        0.0,
                    ]
                )
            np.savez(
                trace,
                frames=np.asarray(frames),
                names=env.library.names,
                nq=env.model.nq,
                geom_size=env.model.geom_size,
                geom_pos=env.model.geom_pos,
            )
        return {
            "id": key,
            "title": "Original motion",
            "steps": length - 1,
            "start": 0,
            "clip": clip,
            "group": "reference",
            "success": True,
            "reason": "clip_completed",
            "video": f"cases/{key}.mp4",
        }
    finally:
        env.close()


def verify_frames(video, expected):
    """Read every MP4 packet without a second decode or a lossy transcode."""
    packets = subprocess.check_output(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-xerror",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-c",
            "copy",
            "-f",
            "framecrc",
            "-",
        ]
    )
    actual = sum(line.startswith(b"0,") for line in packets.splitlines())
    if actual != expected:
        raise ValueError(f"{video}: expected {expected} frames, found {actual}")


def encode(case, out):
    global RENDERER
    video = out / case["video"]
    expected = case["steps"] + 1 + 40
    if video.exists():
        try:
            verify_frames(video, expected)
            return 0
        except (ValueError, subprocess.CalledProcessError):
            print(f"Re-encoding incomplete {video}", flush=True)
    if RENDERER is None:
        from allex_pen_spin.viz.mimic_review import ReviewRenderer

        RENDERER = ReviewRenderer()
        atexit.register(RENDERER.close)
        from OpenGL import GL

        print("GL", GL.glGetString(GL.GL_RENDERER), flush=True)
    frames = RENDERER.encode(case, out / "traces" / (case["id"] + ".npz"), video)

    verify_frames(video, expected)
    return frames


def reel(out, name, cases):
    if not cases:
        return
    listing = out / f"{name}.txt"
    listing.write_text("".join(f"file '{case['video']}'\n" for case in cases))
    tmp = out / f"{name}.partial.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        check=True,
    )
    verify_frames(tmp, sum(case["steps"] + 41 for case in cases))
    tmp.replace(out / f"{name}.mp4")


def page(out, cases, title):
    content = json.dumps(cases, ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = TEMPLATE.read_text().replace("{{REVIEW_TITLE}}", html.escape(title))
    tmp = out / "index.partial.html"
    tmp.write_text(template.replace("__REVIEW_DATA__", content))
    tmp.replace(out / "index.html")


def fingerprint(args):
    from allex_pen_spin import paths
    from allex_pen_spin.backends.gym_env import MULTI_AXIS_OPTIONS

    names = select_clips(args.exclude_prefix)
    sources = {}
    clips = MULTI_AXIS_OPTIONS["clip_dir"]
    for file in (
        Path(__file__),
        MULTI_AXIS_OPTIONS["start_states"],
        paths.PEN_SCENE_MJCF,
        paths.HAND_MJCF,
        *(clips / f"{name}.npz" for name in names),
        *sorted((ROOT / "src/allex_pen_spin/core").glob("*.py")),
        *(ROOT / "src/allex_pen_spin/backends/gym_env" / name for name in ("__init__.py", "env.py", "resources.py")),
        ROOT / "src/allex_pen_spin/viz/mimic_review.py",
        ROOT / "src/allex_pen_spin/viz/eval_policy.py",
        args.checkpoint / "run.json",
        *sorted((args.checkpoint / "params").glob("*")),
    ):
        if file.is_file():
            sources[str(file.resolve())] = hashlib.sha256(file.read_bytes()).hexdigest()
    return {
        "sources": sources,
        "checkpoint": str(args.checkpoint.resolve()),
        "isolated": args.isolate_prefix,
        "exclude_prefix": args.exclude_prefix,
        "clip_names": list(names),
        "noise_repeats": args.noise_repeats,
        "first_repeats": args.first_repeats,
        "references": args.references,
        "starts": args.starts,
        "title": args.title,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument(
        "--references",
        action="store_true",
        help="Also render the complete nominal source clips",
    )
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--renderers", type=int, default=4)
    parser.add_argument("--starts", type=int, default=10)
    parser.add_argument(
        "--isolate-prefix",
        help="Review only the matching clips and add PD-only runs",
    )
    parser.add_argument(
        "--exclude-prefix",
        help="Leave out matching clips, also from the reference videos",
    )
    parser.add_argument("--noise-repeats", type=int, default=3, help="Noisy runs from each start inside a clip")
    parser.add_argument("--first-repeats", type=int, default=10, help="Noisy runs from the first frame of each clip")
    args = parser.parse_args()
    if min(args.starts, args.workers, args.renderers, args.noise_repeats, args.first_repeats) < 1:
        parser.error("Counts must be positive")
    begin = time.monotonic()

    def elapsed():
        return round(time.monotonic() - begin, 2)

    out = args.out
    for subdir in ("traces", "cases"):
        (out / subdir).mkdir(exist_ok=True, parents=True)
    try:
        identity = fingerprint(args)
    except ValueError as exc:
        parser.error(str(exc))
    clips = tuple(identity["clip_names"])
    stamp = out / "provenance.json"
    if stamp.exists() and json.loads(stamp.read_text()) != identity:
        parser.error(
            "Checkpoint, code or evaluation configuration changed. Choose a fresh output directory."
        )
    dump(stamp, identity)
    env = make_env(clip_names=clips)
    names = list(env.library.names)
    indices = [
        i for i, name in enumerate(names) if name.startswith(args.isolate_prefix or "")
    ]
    if not indices:
        parser.error("No clip matches the requested prefix")
    jobs = list(
        schedule(
            names,
            env.library.lengths,
            args.starts,
            args.noise_repeats,
            args.first_repeats,
            nearest=lambda clip, frame: int(env.starts.nearest_step(np.array([clip]), np.array([frame]))[0]),
            prefix=args.isolate_prefix or "",
            pd=args.isolate_prefix is not None,
        )
    )
    names = [names[i] for i in indices]
    env.close()
    order = [job[0] for job in jobs]
    representatives = order[: len(names)]
    ctx = mp.get_context("spawn")
    results, cases, ready, times = {}, {}, set(), {}
    frames = 0

    def report():
        keys = [key for key in order if key in ready]
        page(out, [cases[key] for key in keys], args.title)
        print(
            f"{elapsed()}s  simulated {len(results)}/{len(jobs)}, rendered {len(keys)}/{len(jobs)} "
            f"({frames} frames, {frames / max(elapsed(), 0.01):.1f} fps)",
            flush=True,
        )

    def stats():
        summary = {}
        for group in sorted({c["group"] for c in cases.values()}):
            rows = [results[key] for key in order if cases[key]["group"] == group]
            first = [e for e in rows if e["start"]["frame"] == 0]
            inside = [e for e in rows if e["start"]["frame"] > 0]
            summary[group] = {"first_frame": score(first), "mid_clip": score(inside)} | {
                f"{part}_by_clip": {name: score([e for e in runs if e["start"]["clip"] == name]) for name in names}
                for part, runs in (("first_frame", first), ("mid_clip", inside))
            }
        dump(out / "metrics.json", summary)

    print(
        f"Start {len(jobs)} runs on {args.workers} CPU workers, {args.renderers} EGL workers",
        flush=True,
    )
    with (
        ProcessPoolExecutor(
            args.workers, ctx, _init_worker, (str(args.checkpoint),)
        ) as sims,
        ProcessPoolExecutor(args.renderers, ctx) as encoders,
    ):
        pending = {
            sims.submit(simulate, job, out, clips): (job, False) for job in jobs
        }
        sources, source_jobs = [], []
        if args.references:
            source_jobs = [sims.submit(reference_case, i, out, clips) for i in indices]
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                job, is_video = pending.pop(future)
                key = job[0]
                if not is_video:
                    results[key] = future.result()
                    cases[key] = describe(job, results[key], args.title)
                    pending[encoders.submit(encode, cases[key], out)] = (job, True)
                    if len(results) == len(jobs):
                        times["simulation"] = elapsed()
                        stats()
                        print("Metrics ready", times, flush=True)
                    continue
                frames += future.result()
                ready.add(key)
                if "representatives" not in times and ready.issuperset(representatives):
                    reel(out, f"all_{len(names)}", [cases[k] for k in representatives])
                    times["representatives"] = elapsed()
                    print("Representatives ready", times, flush=True)
                    report()
                if len(ready) % 10 == 0:
                    report()

        if source_jobs:
            sources = [f.result() for f in source_jobs]
            frames += sum(encoders.map(encode, sources, [out] * len(sources)))
            reel(out, f"references_{len(sources)}", sources)
            originals = {r["clip"]: r["video"] for r in sources}
            for case in cases.values():
                case["reference"] = originals[case["clip"]]
    if fingerprint(args) != identity:
        raise RuntimeError("Inputs changed during review")
    ordered = [cases[key] for key in order]
    dump(out / "manifest.json", ordered)
    for group in sorted({c["group"] for c in ordered}):
        selected = sorted(
            (c for c in ordered if c["group"] == group), key=lambda c: c["id"]
        )
        reel(out, f"{group}_{len(selected)}", selected)
    reel(out, "failures", [c for c in ordered if not c["success"]])
    report()
    times.update(total=elapsed(), frames_encoded=frames, cases=len(ordered))
    dump(out / "timings.json", times)
    print("Finished", times, flush=True)


if __name__ == "__main__":
    main()
