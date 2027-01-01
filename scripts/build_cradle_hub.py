"""Build, choose and test the bridges between the cradle hold and the palm-normal spin clips.

    MUJOCO_GL=egl python scripts/build_cradle_hub.py                 # all stages
    MUJOCO_GL=egl python scripts/build_cradle_hub.py chains demo     # only these
    MUJOCO_GL=egl python scripts/build_cradle_hub.py --profile palm_synth --checkpoint runs/synth_mimic --max-anchors 28 --finalists 12
    python scripts/build_cradle_hub.py --profile palm_synth --kinematic-only --max-anchors 20 --finalists 8

``bridges`` solves bridges from several anchors and durations, drops those that fail the kinematic audit, plays the rest
in CPU MuJoCo with a Mimic policy, first alone and then the best ones inside whole training chains, and keeps the one
per edge that the policy follows best. It writes ``bridge_*.npz``,
``cradle_hub.json``, ``feasibility_report.json`` and ``bridge_search.json``.
``legs`` plays every ``spoke -> hub`` and ``hub -> spoke`` again with new noise and measures the contacts of the hold. It
writes ``zero_shot_legs.json``.
``chains`` stitches the training library ``chains/`` and plays it. It writes ``zero_shot_chains.json``.
``demo`` records one chain over three spokes.
``tour`` records five spokes in a row from two cameras. It is not part of the default run.

``--profile palm_synth`` builds a second hub in ``cradle_hub_synth/``: only synthetic spins at four speeds in both directions,
24 chains, and commands of exactly ``(wx, 0, 0)``. The default profile writes to ``cradle_hub/``.

``--kinematic-only`` plays nothing and needs no policy, for clips that no policy has been trained on yet. Of the bridges that
pass the kinematic audit it keeps the smoothest one per edge. Its stages are ``bridges`` and ``chains``, without the
``zero_shot_*.json`` files. Those of an earlier build then describe older clips.

Nothing is trained. Exits with an error, and without a manifest, if an edge has no feasible unflipped bridge.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # Parallelism comes from the worker processes.

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core import cradle_hub as ch
from allex_pen_spin.core.motion import INDEX_SCHEMA, PenSpinClip, sha256_file
from allex_pen_spin.core.retarget import HandPenModel

CLIP_DIR = ROOT / "data/allex_pen_spin_augmented"
OUTPUT = CLIP_DIR / "cradle_hub"
TEACHER = ROOT / "runs/mimic"
DEMO = ROOT / "docs/videos/cradle_hub_15m_demo.mp4"
SPINS = tuple(name for name in ch.PALM_CRADLE_SPOKE_CLIPS if name.startswith("synth_"))
STAGES = ("bridges", "legs", "chains", "demo")
EXTRA_STAGES = ("tour",)

# Every spoke is left twice and entered twice. The pairs change direction, speed, or between synthetic and human clips.
# clip_001 is entered through half a turn, which only fits in MAX_CHAIN_FRAMES after a short first spoke.
TRAINING_CHAINS = (
    ("synth_palm_spin_ccw", "synth_palm_spin_cw"),
    ("synth_palm_spin_cw", "synth_palm_spin_ccw_med"),
    ("synth_palm_spin_ccw_med", "synth_palm_spin_ccw"),
    ("synth_palm_spin_cw", "clip_001"),
    ("synth_palm_spin_cw_med", "clip_001"),
    ("synth_palm_spin_ccw_med", "clip_004"),
    ("synth_palm_spin_ccw", "clip_006"),
    ("synth_palm_spin_cw_med", "clip_007"),
    ("clip_001", "synth_palm_spin_cw"),
    ("clip_004", "synth_palm_spin_ccw"),
    ("clip_006", "synth_palm_spin_cw_med"),
    ("clip_007", "synth_palm_spin_ccw_med"),
    ("clip_007", "synth_palm_spin_cw_med"),
    ("clip_001", "clip_004"),
    ("clip_004", "clip_006"),
    ("clip_006", "clip_007"),
)


def symmetric_synth_chains() -> tuple[tuple[str, str], ...]:
    """24 pairs of synthetic spins. Every spoke is left and entered three times, and the way back of every pair is included.

    With the speeds on a ring, CCW -> CW keeps the speed or steps down by one, and CW -> CCW keeps it or steps up by one.
    Pairs in the same direction jump by two. This covers each of the 16 ordered pairs of speeds.
    """
    count = len(ch.SYNTH_SPEEDS)

    def spin(direction: str, speed: int) -> str:
        return ch.synth_spin(direction, ch.SYNTH_SPEEDS[speed % count])

    pairs = []
    for i in range(count):
        for step in (0, 1):
            pairs += [(spin("ccw", i), spin("cw", i + step)), (spin("cw", i + step), spin("ccw", i))]
        pairs += [(spin(direction, i), spin(direction, i + 2)) for direction in ("ccw", "cw")]
    return tuple(pairs)


@dataclass(frozen=True)
class Profile:
    """Which hub to build. Every spoke must be left and entered by some chain."""

    output: Path
    spokes: tuple[str, ...]
    chains: tuple[tuple[str, str], ...]
    pure_palm_cmd: bool = False


PROFILES = {
    "mixed": Profile(OUTPUT, ch.PALM_CRADLE_SPOKE_CLIPS, TRAINING_CHAINS),
    "palm_synth": Profile(CLIP_DIR / "cradle_hub_synth", ch.PALM_SYNTH_SPOKE_CLIPS, symmetric_synth_chains(), pure_palm_cmd=True),
}
MAX_CHAIN_FRAMES = 900  # A Mimic episode lasts 1010 steps.
TOUR = ROOT / "docs/videos/cradle_hub_5motions_demo.mp4"
TOUR_SPOKES = ("synth_palm_spin_ccw", "synth_palm_spin_cw", "clip_001", "synth_palm_spin_cw_med", "clip_004")
TOUR_LAST_FRAMES = 200  # The last spoke is cut to this length.
DEMO_SPOKES = ("synth_palm_spin_ccw", "synth_palm_spin_cw", "clip_001")

DWELL_FRAMES = 40
# The pen counts as held if its error over the last frames of the hold stays below this share of the termination limits
# (22 mm or 26 degrees). Without this test, a pen that got stuck far from the hub would count as a success.
SETTLED_LOAD, SETTLED_FRAMES = 0.4, 5
LEG_IN_DWELL = 100  # Longer than in a chain, to see that the pen has come to rest.
WAVE = 4  # anchors per edge that are solved at once
SEARCH_SEEDS, FINAL_SEEDS = range(1000, 1002), range(2000, 2010)  # Every candidate, then the best ones of an edge.
CONTEXT_SEEDS = range(4000, 4006)  # The best ones inside training chains.
LEG_SEED, CHAIN_SEED = 5000, 9000  # The choice of the bridges has not seen these.
FAILURES = ("unstable", "pen_pos_limit", "pen_axis_limit", "dropped")
_POLICY = None


# --- Closed-loop rollouts -------------------------------------------------------------------------------
def _init_worker(checkpoint: str) -> None:
    global _POLICY
    os.environ["CUDA_VISIBLE_DEVICES"], os.environ["JAX_PLATFORMS"] = "", "cpu"
    from allex_pen_spin.viz.eval_policy import load_flashsac_policy

    _POLICY = load_flashsac_policy(checkpoint)


def pool(workers: int, checkpoint: Path | None) -> ProcessPoolExecutor:
    """Workers that hold the policy, or plain ones without a checkpoint."""
    policy = {} if checkpoint is None else {"initializer": _init_worker, "initargs": (str(checkpoint),)}
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), **policy)


@dataclass(frozen=True)
class Job:
    """Episodes of one clip from its first frame. ``None`` as a seed means no observation noise."""

    directory: str
    name: str
    seeds: tuple[int | None, ...]
    hold_still: bool = False  # Zero actions: the drives aim at the clip.


@dataclass(frozen=True)
class Rollout:
    """``steps[k]`` was compared with frame ``k + 1``. ``survived`` means no termination before the last frame."""

    name: str
    seed: int | None
    survived: bool
    causes: tuple[str, ...]
    total: int
    steps: np.ndarray  # columns of COLUMNS

    COLUMNS = ("pos_err_mm", "axis_err_deg", "load", "distal_contacts", "omega_rad_s", "pos_offset_m")

    def column(self, name: str, part: slice = slice(None)) -> np.ndarray:
        """Values for the clip frames ``part``. The first frame of a clip has none."""
        frames = slice(max((part.start or 0) - 1, 0), None if part.stop is None else part.stop - 1)
        return self.steps[frames, self.COLUMNS.index(name)]

    def passed(self, stop: int) -> bool:
        """Whether the policy was still holding on at the last frame before ``stop``."""
        return len(self.steps) >= stop - 1 and (self.survived or len(self.steps) > stop - 1)

    def summary(self) -> dict:
        return {"seed": self.seed, "survived": self.survived, "steps": len(self.steps), "total_steps": self.total, "causes": list(self.causes)}


def make_env(directory: str, name: str, **options):
    from allex_pen_spin.backends.gym_env.env import AllexPenSpinGymEnv
    from allex_pen_spin.core.task_spec import DEFAULT_TASK, TimingSpec

    spec = replace(DEFAULT_TASK, timing=TimingSpec(episode_length_s=60.0))  # The clip ends every episode.
    return AllexPenSpinGymEnv(clip_dir=directory, clip_names=(name,), fixed_start_frame=0, task_spec=spec, **options)


def play(job: Job) -> list[Rollout]:
    from allex_pen_spin.core.blind_spec import (
        BlindRewardSpec,
        compute_axis_rotation_vector,
    )

    env = make_env(job.directory, job.name)
    limits, alpha, results = env.task_spec.termination, BlindRewardSpec().omega_ema_alpha, []
    for seed in job.seeds:
        env.obs_noise = seed is not None
        obs, _ = env.reset(seed=0 if seed is None else seed)
        axis, omega = env.get_state().pen_axis_palm[0], np.zeros(3)
        rows, done, terminated = [], False, False
        while not done:
            obs, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape) if job.hold_still else _POLICY(obs))
            state = env.get_state()
            # Spin as the blind task measures it for its cradle gate.
            omega = (1 - alpha) * omega + alpha * compute_axis_rotation_vector(axis, state.pen_axis_palm[0], env.library.dt)
            axis = state.pen_axis_palm[0]
            position, angle = info["pen_pos_err_mm"], info["pen_axis_err_deg"]
            rows.append((
                position, angle, max(position / (1e3 * limits.pen_pos_err_m), angle / np.degrees(limits.pen_axis_err_rad)),
                np.count_nonzero(state.fingertip_contact_force[0] > hand_contact_threshold()),
                np.linalg.norm(omega), np.linalg.norm(state.pen_pos_palm[0] - hand.READY_PEN_POS_PALM),
            ))  # fmt: skip
            done = terminated or truncated
        causes = tuple(c for c in FAILURES if env.conditions.get(c)) if terminated else ()
        results.append(Rollout(job.name, seed, not terminated, causes, int(env.library.lengths[0] - 1), np.array(rows)))
    env.close()
    return results


@cache
def hand_contact_threshold() -> float:
    from allex_pen_spin.core.blind_spec import CONTACT_FORCE_THRESHOLD_N

    return CONTACT_FORCE_THRESHOLD_N


def split(results: Sequence[Rollout]) -> dict:
    """Survival without and with observation noise."""
    clean, noisy = ([r for r in results if (r.seed is None) == quiet] for quiet in (True, False))
    return {
        "survived": all(r.survived for r in clean), "noisy_survived": sum(r.survived for r in noisy), "noisy_runs": len(noisy),
        "runs": [r.summary() for r in results],
    }  # fmt: skip


def write_library(directory: Path, chains: Mapping[str, ch.HubChain], kind: str, **metadata) -> None:
    """Clip library that ``PenSpinMotionLibrary.load`` reads. Removes the clips of an earlier one."""
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.npz"):
        old.unlink()
    rows = []
    for name, chain in chains.items():
        path = directory / f"{name}.npz"
        chain.save(path, {"clip_id": name, "kind": kind, **metadata})
        rows.append({"clip_id": name, "file": path.name, "frames": chain.clip.num_frames, "kind": kind, "sha256": sha256_file(path)})
    content = {"schema": INDEX_SCHEMA, "frame_dt": 0.02, "frame": "R_Palm_Link", "quaternion_order": "wxyz", "clip_count": len(rows), "clips": rows}
    (directory / "index.json").write_text(json.dumps(content, indent=2) + "\n")


# --- Bridges --------------------------------------------------------------------------------------------
@cache
def source_clip(name: str) -> PenSpinClip:
    return PenSpinClip.load(CLIP_DIR / f"{name}.npz")


@cache
def kinematic_model() -> HandPenModel:
    return HandPenModel()


def rank_anchors(edge: tuple[str, ch.Direction]) -> tuple[list[ch.AnchorCandidate], list[ch.Turn]]:
    """Frames of the spoke to join directly, and turns that lead to its first frame."""
    (spoke, direction), hub = edge, source_clip(ch.PALM_CRADLE_HUB_CLIP)
    clip, turns = source_clip(spoke), []
    anchors = ch.rank_spoke_cradle_anchors(clip, hub, direction, kinematic_model(), replace(ch.DEFAULT_BRIDGE, anchor_gap=1))
    if direction == "out" and (spin := ch.turn_clip_for(clip, hub, [source_clip(name) for name in SPINS])):
        turns = ch.rank_turns(clip, hub, spin, kinematic_model())
    return [anchor for anchor in anchors if not anchor.flipped], turns


def settled(rollout: Rollout, hold: slice) -> bool:
    """Whether the pen lay in the hub at the end of the hold."""
    return rollout.passed(hold.stop) and bool(rollout.column("load", slice(hold.stop - SETTLED_FRAMES, hold.stop)).mean() < SETTLED_LOAD)


@dataclass(frozen=True)
class Trial:
    """One run of a chain or leg that contains the bridge under test."""

    rollout: Rollout
    bridge_start: int  # first frame that the bridge affects
    hold: slice | None  # the hold after a bridge to the hub

    @property
    def failed(self) -> bool:
        return not self.rollout.survived or (self.hold is not None and not settled(self.rollout, self.hold))

    @property
    def load(self) -> float:
        """Peak tracking error since the bridge began, relative to the termination limits."""
        return 1.0 if self.failed else float(self.rollout.column("load", slice(self.bridge_start, None)).max(initial=0.0))


@dataclass
class Candidate:
    edge: tuple[str, ch.Direction]
    bridge: ch.BridgeResult
    directory: str
    alone: list[Trial]
    in_chains: list[Trial] = field(default_factory=list)

    @property
    def score(self) -> tuple[float, float]:
        """Share of failed runs, then the mean load. Runs in whole chains replace those of the leg: a pen that comes from a
        real approach lies differently in the hand. A bridge that was never played has the cost of its solver, which is lower
        for a smoother one."""
        trials = self.in_chains or self.alone
        if not trials:
            return 0.0, self.bridge.solver_cost
        return float(np.mean([t.failed for t in trials])), float(np.mean([t.load for t in trials]))


def solve_and_play(job: tuple[tuple[str, ch.Direction], ch.AnchorCandidate | ch.Turn, str | None]) -> list[Candidate]:
    """All feasible bridges of one anchor or turn, each played as a leg unless there is no scratch directory."""
    edge, start, scratch = job
    spoke, direction = edge
    clip, hub = source_clip(spoke), source_clip(ch.PALM_CRADLE_HUB_CLIP)
    found = []
    if isinstance(start, ch.Turn):
        bridges, label = ch.bridges_with_turn(clip, hub, source_clip(start.clip), start, kinematic_model()), f"turn_{start.first}_{start.last}"
    else:
        bridges, label = ch.bridges_at_anchor(clip, hub, start, direction, kinematic_model()), str(start.frame)
    for bridge in bridges:
        if not bridge.feasible or bridge.anchor.flipped:
            continue
        if scratch is None:
            found.append(Candidate(edge, bridge, "", []))
            continue
        leg = compose_leg(clip, hub, bridge.clip, bridge.anchor.frame, direction)
        directory = Path(scratch) / f"{direction}_{spoke}_{label}_{bridge.clip.num_frames}"
        write_library(directory, {leg.clip.name: leg}, "cradle_leg")
        hold = slice(leg.segment_slices[2].start, leg.segment_slices[2].start + DWELL_FRAMES) if direction == "in" else None
        trials = [Trial(r, leg.segment_slices[1].start, hold) for r in play(Job(str(directory), leg.clip.name, (None, *SEARCH_SEEDS)))]
        found.append(Candidate(edge, bridge, str(directory), trials))
    return found


def compose_leg(clip: PenSpinClip, hub: PenSpinClip, bridge: PenSpinClip, frame: int, direction: ch.Direction, dwell: int = 40, pure_palm_cmd: bool = False) -> ch.HubChain:
    return ch.compose_bridge_leg(clip, hub, bridge, frame, direction, LEG_IN_DWELL if direction == "in" else dwell, kinematic_model(), pure_palm_cmd)


def replay(candidate: Candidate) -> list[Trial]:
    rollouts = play(Job(candidate.directory, candidate.alone[0].rollout.name, tuple(FINAL_SEEDS)))
    return [replace(candidate.alone[0], rollout=rollout) for rollout in rollouts]


def tally(trials: Sequence[Trial]) -> str:
    return f"{sum(not t.failed for t in trials)}/{len(trials)}" if trials else "-"


def choose_pair(entries: Sequence[Candidate], exits: Sequence[Candidate]) -> tuple[Candidate, Candidate] | None:
    """Best entry and exit of a spoke that leave ``MIN_SPIN_FRAMES`` between them, for chains that pass through it."""
    pairs = [(a, b) for a, b in product(entries, exits) if b.bridge.anchor.frame - a.bridge.anchor.frame >= ch.MIN_SPIN_FRAMES]
    return min(pairs, key=lambda pair: tuple(np.add(pair[0].score, pair[1].score)), default=None)


def finalists(candidates: Sequence[Candidate], direction: ch.Direction, others: Sequence[Candidate], count: int) -> list[Candidate]:
    """The best candidates that some candidate of the other direction can be paired with, at most two per anchor."""
    sign = 1 if direction == "in" else -1
    usable = [
        c for c in candidates if any(sign * (c.bridge.anchor.frame - o.bridge.anchor.frame) >= ch.MIN_SPIN_FRAMES for o in others)
    ]  # fmt: skip
    kept: list[Candidate] = []
    for candidate in sorted(usable, key=lambda c: c.score):
        if len(kept) < count and sum((c.bridge.anchor, c.bridge.via) == (candidate.bridge.anchor, candidate.bridge.via) for c in kept) < 2:
            kept.append(candidate)
    return kept


@dataclass(frozen=True)
class Draft:
    """What ``compose_hub_chain`` reads from a manifest, for one pair of bridges that is not on disk."""

    parts: dict[tuple[str, ch.Direction], ch.BridgeResult]
    hub: str = ch.PALM_CRADLE_HUB_CLIP
    pure_palm_cmd: bool = False  # The Mimic policy does not observe the command.

    @property
    def spokes(self) -> tuple[str, ...]:
        return tuple(spoke for spoke, _ in self.parts)

    def clip(self, name: str) -> PenSpinClip:
        return source_clip(name)

    def bridge(self, spoke: str, direction: ch.Direction) -> PenSpinClip:
        return self.parts[spoke, direction].clip

    def record(self, spoke: str, direction: ch.Direction) -> SimpleNamespace:
        return SimpleNamespace(spoke_frame=self.parts[spoke, direction].anchor.frame)


def play_in_chain(job: tuple[ch.BridgeResult, ch.BridgeResult, tuple[str, str], int, str]) -> list[Trial] | None:
    """Runs of ``A -> hub -> B`` up to ``MIN_SPIN_FRAMES`` after B begins, or ``None`` if that exceeds ``MAX_CHAIN_FRAMES``."""
    leave, enter, (a, b), dwell_frames, scratch = job
    begin = leave.anchor.frame + 1 + leave.clip.num_frames - 2 + dwell_frames + enter.clip.num_frames - 2
    if begin + ch.MIN_SPIN_FRAMES > MAX_CHAIN_FRAMES:
        return None
    draft = Draft({(a, "in"): leave, (b, "out"): enter})
    chain = ch.compose_hub_chain((a, b), draft, dwell_frames, kinematic_model(), begin + ch.MIN_SPIN_FRAMES)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        write_library(Path(directory), {chain.clip.name: chain}, "cradle_chain")
        rollouts = play(Job(directory, chain.clip.name, (None, *CONTEXT_SEEDS)))
    return [Trial(rollout, chain.segment_slices[1].start, chain.segment_slices[2]) for rollout in rollouts]


def refine(executor: ProcessPoolExecutor, chosen: dict, found: dict, direction: ch.Direction, dwell_frames: int, scratch: str, profile: Profile) -> None:
    """Choose the bridges of one direction again, inside all training chains with the present ones of the other direction."""
    jobs, owners = [], []
    for spoke in profile.spokes:
        for candidate in finalists(found[spoke, direction], direction, [chosen[spoke, "out" if direction == "in" else "in"]], len(found[spoke, direction])):
            candidate.in_chains = []
            for a, b in profile.chains:
                if spoke == (a if direction == "in" else b):
                    leave, enter = (candidate, chosen[b, "out"]) if direction == "in" else (chosen[a, "in"], candidate)
                    jobs.append((leave.bridge, enter.bridge, (a, b), dwell_frames, scratch))
                    owners.append(candidate)
    too_long = set()
    for candidate, runs in zip(owners, executor.map(play_in_chain, jobs), strict=True):
        if runs is None:
            too_long.add(id(candidate))
        else:
            candidate.in_chains += runs
    for spoke in profile.spokes:
        usable = [c for c in found[spoke, direction] if c.in_chains and id(c) not in too_long]
        if usable:
            chosen[spoke, direction] = min(usable, key=lambda c: c.score)


def build_bridges(output: Path, checkpoint: Path | None, workers: int, max_anchors: int, final_count: int, dwell_frames: int = 40, profile: Profile = PROFILES["mixed"]) -> int:
    """Search, choose and write the bridges of a hub. Without a checkpoint, only their kinematics count."""
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / ch.MANIFEST_NAME
    edges = [(spoke, direction) for spoke in profile.spokes for direction in ch.DIRECTIONS]
    with tempfile.TemporaryDirectory(prefix="cradle_hub_") as scratch, pool(workers, checkpoint) as executor:
        ranked = dict(zip(edges, executor.map(rank_anchors, edges), strict=True))
        found: dict[tuple, list[Candidate]] = {edge: [] for edge in edges}
        began = time.time()

        def clean(edge: tuple) -> int:
            return sum(candidate.score[0] == 0 for candidate in found[edge])

        def try_out(label: str, starts: Mapping[tuple, Sequence[ch.AnchorCandidate | ch.Turn]]) -> None:
            jobs = [(edge, start, scratch if checkpoint else None) for edge, chosen in starts.items() for start in chosen]
            for candidates in executor.map(solve_and_play, jobs):
                for candidate in candidates:
                    found[candidate.edge].append(candidate)
            print(f"[{time.time() - began:4.0f} s] {label}: {len(jobs)} anchors, {sum(map(len, found.values()))} feasible bridges so far", flush=True)

        # An edge with enough bridges that never failed needs no more anchors.
        coarse = {edge: ch.spread_anchors(anchors)[:max_anchors] for edge, (anchors, _) in ranked.items()}
        for first in range(0, max_anchors, WAVE):
            wave = {edge: anchors[first : first + WAVE] for edge, anchors in coarse.items() if clean(edge) < final_count}
            if first == 0:
                wave = {edge: [*ranked[edge][1], *anchors] for edge, anchors in wave.items()}
            try_out(f"wave {first // WAVE + 1}", wave)
        near = {}
        for edge in (edge for edge in edges if clean(edge) < final_count):
            best = {c.bridge.anchor.frame for c in sorted((c for c in found[edge] if not c.bridge.via), key=lambda c: c.score)[:3]}
            near[edge] = [a for a in ranked[edge][0] if a not in coarse[edge] and any(abs(a.frame - frame) <= 2 for frame in best)]
        try_out("frames near the best", near)
        for spoke in profile.spokes:
            enter, leave = found[spoke, "out"], found[spoke, "in"]
            found[spoke, "out"], found[spoke, "in"] = finalists(enter, "out", leave, final_count), finalists(leave, "in", enter, final_count)
        screened = {edge: len(candidates) for edge, candidates in found.items()}
        final = [candidate for candidates in found.values() for candidate in candidates] if checkpoint else []
        for candidate, trials in zip(final, executor.map(replay, final), strict=True):
            candidate.alone += trials
        if checkpoint:
            print(f"[{time.time() - began:4.0f} s] played {sum(screened.values())} finalists with more noise", flush=True)
        pairs = {spoke: choose_pair(found[spoke, "out"], found[spoke, "in"]) for spoke in profile.spokes}
        chosen = {(spoke, direction): c for spoke, pair in pairs.items() if pair for direction, c in zip(("out", "in"), pair, strict=True)}
        missing = [spoke for spoke, pair in pairs.items() if pair is None]
        if checkpoint and not missing:
            for direction in ch.DIRECTIONS:  # Last the entries, which depend on how the pen was laid into the hub.
                refine(executor, chosen, found, direction, dwell_frames, scratch, profile)
                print(f"[{time.time() - began:4.0f} s] played the bridges ({direction}) in chains", flush=True)

    records, report, search = [], {}, {}
    print(f"{'bridge':34s} {'frame':>5s} {'T':>3s} {'flip':>5s} {'pen mm':>7s} {'self mm':>7s} {'vel':>5s} {'acc':>5s} {'tips':>4s} {'held':>8s} {'in chain':>8s} {'load':>5s}")
    for spoke in profile.spokes:
        for direction in ch.DIRECTIONS if spoke not in missing else ():
            candidate = chosen[spoke, direction]
            result, r = candidate.bridge, candidate.bridge.report
            name, path = result.clip.name, output / f"{result.clip.name}.npz"
            result.clip.save(path, {
                "clip_id": name, "kind": "cradle_bridge", "spoke": spoke, "hub": ch.PALM_CRADLE_HUB_CLIP,
                "direction": direction, "spoke_frame": result.anchor.frame, "pen_flipped": result.anchor.flipped,
            })  # fmt: skip
            records.append(ch.BridgeRecord.of(result, spoke, path))
            report[name] = r.to_dict() | {"min_distal_contacts": result.min_distal_contacts, "via": asdict(result.via) if result.via else None, "feasible": result.feasible, "reasons": result.problems}
            search[name] = [
                {"anchor": asdict(c.bridge.anchor), "via": asdict(c.bridge.via) if c.bridge.via else None, "frames": c.bridge.clip.num_frames, "chosen": c is candidate, "solver_cost": c.bridge.solver_cost,
                 "peak_load": c.score[1] if c.alone else None,
                 "alone": tally(c.alone), "in_chains": tally(c.in_chains)}
                for c in sorted(found[candidate.edge], key=lambda c: c.score)
            ]  # fmt: skip
            print(
                f"{name:34s} {result.anchor.frame:5d} {result.clip.num_frames:3d} {result.anchor.flipped!s:>5s} {r.pen_penetration_mm_max:7.3f} "
                f"{r.self_penetration_mm_max:7.3f} {r.joint_vel_max_frac:5.2f} {r.pen_lin_acc_max_m_s2:5.2f} {result.min_distal_contacts:4d} "
                f"{tally(candidate.alone):>8s} {tally(candidate.in_chains):>8s} {f'{candidate.score[1]:5.2f}' if candidate.alone else '    -'}", flush=True,
            )  # fmt: skip
    kept = {record.file for record in records}
    for old in output.glob("bridge_*.npz"):  # Bridges of clips that are no longer spokes.
        if not missing and old.name not in kept:
            old.unlink()
    (output / "feasibility_report.json").write_text(json.dumps({"passed": len(report), "total": len(edges), "bridges": report}, indent=2) + "\n")
    rule = "fewest runs that dropped the pen or did not bring it into the hub, then lowest peak tracking error after the bridge begins, relative to the termination limits"
    if checkpoint is None:
        rule = "lowest solver cost (smoothest) of the bridges that pass the kinematic audit, none of which was played"
    (output / "bridge_search.json").write_text(json.dumps({"checkpoint": relative(checkpoint) if checkpoint else None, "rule": rule, "finalists": search}, indent=2) + "\n")
    if missing:
        manifest_path.unlink(missing_ok=True)  # It would describe older bridges.
        print(f"No feasible pair of bridges for {missing}")
        return 1
    hashes = {name: sha256_file(CLIP_DIR / f"{name}.npz") for name in (*profile.spokes, ch.PALM_CRADLE_HUB_CLIP)}
    ch.CradleHubManifest(output, tuple(records), hashes, clip_dir=os.path.relpath(CLIP_DIR, output), pure_palm_cmd=profile.pure_palm_cmd).save()
    ch.CradleHubManifest.load(manifest_path)
    return 0


def relative(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


# --- Contacts of the hold -------------------------------------------------------------------------------
def longest_run(flags: np.ndarray) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def hold_contacts(rollouts: Sequence[tuple[Rollout, slice]]) -> dict:
    """Distal links with more than the contact threshold during holds, and whether the cradle gate of the blind task opens.

    The gate wants all conditions of ``CradleBridgeSpec`` for ``min_hold_steps`` steps in a row.
    """
    from allex_pen_spin.core.blind_spec import CradleBridgeSpec

    gate = CradleBridgeSpec()
    counts, opened, runs = [], [], []
    for rollout, part in rollouts:
        count = rollout.column("distal_contacts", part)
        still = rollout.column("omega_rad_s", part) <= gate.max_omega_rad_s
        near = rollout.column("pos_offset_m", part) <= gate.max_pos_offset_m
        runs.append(longest_run((count >= gate.min_contacts) & still & near))
        opened.append(runs[-1] >= gate.min_hold_steps)
        counts.append(count)
    values = np.concatenate(counts) if counts else np.empty(0)
    if not len(values):
        return {"holds": 0}
    return {
        "holds": len(counts), "steps": len(values), "mean": float(values.mean()), "min": int(values.min()), "max": int(values.max()),
        "histogram": {int(k): int(n) for k, n in zip(*np.unique(values, return_counts=True), strict=True)},
        "two_or_more_frac": float((values >= gate.min_contacts).mean()),
        "gate_opened": int(sum(opened)), "gate_longest_run_min": min(runs), "gate_hold_steps": gate.min_hold_steps,
    }  # fmt: skip


def print_contacts(label: str, row: dict) -> None:
    if row["holds"]:
        print(
            f"  {label:34s} {row['mean']:.2f} mean, {row['min']}-{row['max']}, 2+ on {row['two_or_more_frac']:.1%} of {row['steps']} steps, "
            f"gate opened in {row['gate_opened']}/{row['holds']} holds"
        )


# --- Verification ---------------------------------------------------------------------------------------
def noisy_seeds(first: int, repeats: int) -> tuple[int | None, ...]:
    return (None, *range(first, first + repeats))


def test_legs(output: Path, checkpoint: Path, workers: int, dwell_frames: int, repeats: int) -> int:
    manifest, hub = ch.CradleHubManifest.load(output), source_clip(ch.PALM_CRADLE_HUB_CLIP)
    legs = {}
    for record in manifest.bridges:
        leg = compose_leg(manifest.clip(record.spoke), hub, manifest.bridge(record.spoke, record.direction), record.spoke_frame, record.direction, dwell_frames, manifest.pure_palm_cmd)
        legs[leg.clip.name] = (record, leg)
    seeds = noisy_seeds(LEG_SEED, repeats)
    with tempfile.TemporaryDirectory(prefix="cradle_hub_") as scratch, pool(workers, checkpoint) as executor:
        write_library(Path(scratch), {name: leg for name, (_, leg) in legs.items()}, "cradle_leg")
        jobs = [Job(scratch, name, seeds) for name in legs]
        jobs += [Job(str(CLIP_DIR), hub.name, seeds), Job(str(CLIP_DIR), hub.name, (None,), hold_still=True)]
        *played, held, still = executor.map(play, jobs)

    rows, dwells = [], []
    print(f"{'leg':34s} {'clean':>9s} {'noisy':>6s} {'peak mm':>8s} {'peak deg':>8s} {'settled':>8s}  noisy failures")
    for (name, (record, leg)), rollouts in zip(legs.items(), played, strict=True):
        after = slice(leg.segment_slices[1].start, None)
        peak = {key: float(rollouts[0].column(column, after).max(initial=0.0)) for key, column in (("peak_pos_err_mm", "pos_err_mm"), ("peak_axis_err_deg", "axis_err_deg"))}
        row = {"leg": name, "spoke": record.spoke, "direction": record.direction, "bridge_flipped": record.flipped} | peak | split(rollouts)
        row["noisy_failures"] = failures(leg, rollouts)
        if record.direction == "in":
            start = leg.segment_slices[2].start
            row["settled"] = sum(settled(r, slice(start, start + dwell_frames)) for r in rollouts)
        rows.append(row)
        if record.direction == "in":
            dwells += [(r, leg.segment_slices[2]) for r in rollouts if r.survived]
        print(
            f"{name:34s} {len(rollouts[0].steps):4d}/{rollouts[0].total:<4d} {row['noisy_survived']:3d}/{row['noisy_runs']:<2d} {peak['peak_pos_err_mm']:8.1f} "
            f"{peak['peak_axis_err_deg']:8.1f} {row.get('settled', '-')!s:>8s}  {[(f['steps'], f['segment'], *f['causes']) for f in row['noisy_failures']]}"
        )  # fmt: skip
    whole = slice(0, None)
    contacts = {
        "at_rest_zero_action": hold_contacts([(r, whole) for r in still]),
        "hold_clip_with_policy": hold_contacts([(r, whole) for r in held]),
        f"after_bridge_in_{LEG_IN_DWELL}_frames": hold_contacts(dwells),
    }
    print("Distal links with contact during the hold:")
    for label, row in contacts.items():
        print_contacts(label, row)
    print(f"  the hold clip itself: policy {split(held)['noisy_survived']}/{repeats} noisy, zero actions {'held' if still[0].survived else still[0].causes}")
    content = {"checkpoint": relative(checkpoint), "in_dwell_frames": LEG_IN_DWELL, "out_dwell_frames": dwell_frames, "legs": rows}
    content |= {"hold_clip": split(held), "hold_clip_zero_action": split(still), "contact_threshold_n": hand_contact_threshold(), "hold_contacts": contacts}
    (output / "zero_shot_legs.json").write_text(json.dumps(content, indent=2) + "\n")
    return 0


def failures(chain: ch.HubChain, rollouts: Sequence[Rollout]) -> list[dict]:
    """Where the runs with noise ended early."""
    return [
        {"seed": r.seed, "steps": len(r.steps), "segment": chain.phase_names[chain.segment_at(len(r.steps))], "causes": list(r.causes)}
        for r in rollouts if not r.survived and r.seed is not None
    ]  # fmt: skip


def by_segment(chain: ch.HubChain, rollout: Rollout) -> list[dict]:
    """Outcome and tracking error of every segment."""
    rows = []
    for name, part in zip(chain.phase_names, chain.segment_slices, strict=True):
        position, angle = rollout.column("pos_err_mm", part), rollout.column("axis_err_deg", part)
        row = {"segment": name, "frames": [part.start, part.stop]}
        row["outcome"] = "not reached" if not len(position) else "passed" if rollout.passed(part.stop) else "failed"
        if len(position):
            row |= {
                "pos_err_mm_mean": float(position.mean()), "pos_err_mm_end": float(position[-1]),
                "axis_err_deg_mean": float(angle.mean()), "axis_err_deg_end": float(angle[-1]),
                "distal_contacts_mean": float(rollout.column("distal_contacts", part).mean()),
            }  # fmt: skip
        rows.append(row)
    return rows


# --- Training chains ------------------------------------------------------------------------------------
def build_training_hub_chains(
    output: Path, pairs: Sequence[tuple[str, str]] = TRAINING_CHAINS, dwell_frames: int = 40, max_frames: int = MAX_CHAIN_FRAMES
) -> dict[str, ch.HubChain]:
    """Write the clip library ``output / "chains"`` of ``A -> hub -> B`` clips with their per-frame ``omega_cmd_palm``."""
    manifest, model = ch.CradleHubManifest.load(output), kinematic_model()
    chains = {}
    for pair in pairs:
        chain = ch.compose_hub_chain(pair, manifest, dwell_frames, model, max_frames)
        if min(part.stop - part.start for part in (chain.segment_slices[0], chain.segment_slices[-1])) < ch.MIN_SPIN_FRAMES:
            raise ValueError(f"{chain.clip.name} spins for fewer than {ch.MIN_SPIN_FRAMES} frames on one side")
        chains[chain.clip.name] = chain
    write_library(output / "chains", chains, "cradle_chain", dwell_frames=dwell_frames, pure_palm_cmd=manifest.pure_palm_cmd)
    return chains


def write_chains(output: Path, dwell_frames: int, pairs: Sequence[tuple[str, str]]) -> int:
    chains = build_training_hub_chains(output, pairs, dwell_frames)
    print(f"wrote {len(chains)} chains of {min(c.clip.num_frames for c in chains.values())}-{max(c.clip.num_frames for c in chains.values())} frames, none of them played")
    return 0


def test_chains(output: Path, checkpoint: Path, workers: int, dwell_frames: int, repeats: int, pairs: Sequence[tuple[str, str]] = TRAINING_CHAINS) -> int:
    chains = build_training_hub_chains(output, pairs, dwell_frames)
    seeds = noisy_seeds(CHAIN_SEED, repeats)
    with pool(workers, checkpoint) as executor:
        played = list(executor.map(play, [Job(str(output / "chains"), name, seeds) for name in chains]))
    rows, dwells = [], []
    print(f"{'chain':62s} {'T':>4s} {'A':>4s} {'B':>4s} {'clean':>8s} {'noisy':>6s} {'settled':>7s}  failures")
    for (name, chain), rollouts in zip(chains.items(), played, strict=True):
        spins = [part.stop - part.start for part in (chain.segment_slices[0], chain.segment_slices[-1])]
        row = {"clip": name, "frames": chain.clip.num_frames, "spin_frames": spins} | split(rollouts)
        row |= {"noisy_failures": failures(chain, rollouts), "segments": by_segment(chain, rollouts[0])}
        rows.append(row)
        hub = chain.segment_slices[chain.phase_names.index(ch.PALM_CRADLE_HUB_CLIP)]
        row["settled"] = sum(settled(r, hub) for r in rollouts)
        dwells += [(r, hub) for r in rollouts if r.passed(hub.stop)]
        print(
            f"{name:62s} {chain.clip.num_frames:4d} {spins[0]:4d} {spins[1]:4d} {len(rollouts[0].steps):4d}/{rollouts[0].total:<3d} "
            f"{row['noisy_survived']:3d}/{row['noisy_runs']:<2d} {row['settled']:4d}/{len(rollouts):<2d}  {[(f['steps'], f['segment'], *f['causes']) for f in row['noisy_failures']]}"
        )
    contacts = hold_contacts(dwells)
    print("Distal links with contact during the hold:")
    print_contacts(f"chains, dwell of {dwell_frames} frames", contacts)
    clean, noisy = sum(r["survived"] for r in rows), sum(r["noisy_survived"] for r in rows)
    print(f"Survived: {clean}/{len(rows)} without noise, {noisy}/{len(rows) * repeats} with noise")
    content = {
        "checkpoint": relative(checkpoint), "dwell_frames": dwell_frames, "max_frames": MAX_CHAIN_FRAMES, "contact_threshold_n": hand_contact_threshold(),
        "clean_survived": clean, "noisy_survived": noisy, "noisy_runs": len(rows) * repeats, "dwell_contacts": contacts, "chains": rows,
    }  # fmt: skip
    (output / "zero_shot_chains.json").write_text(json.dumps(content, indent=2) + "\n")
    return 0


# --- Video ----------------------------------------------------------------------------------------------
def record_demo(output: Path, checkpoint: Path, video: Path, spokes: Sequence[str], dwell_frames: int) -> int:
    """One run without noise. The ghost is the reference pen, and the title names the segment."""
    from allex_pen_spin.viz.hud import draw_rollout_hud
    from allex_pen_spin.viz.video import save_mp4_and_gif

    _init_worker(str(checkpoint))
    chain = ch.compose_hub_chain(spokes, ch.CradleHubManifest.load(output), dwell_frames, kinematic_model())
    with tempfile.TemporaryDirectory(prefix="cradle_hub_") as scratch:
        write_library(Path(scratch), {chain.clip.name: chain}, "cradle_chain")
        env = make_env(scratch, chain.clip.name, obs_noise=False, render_mode="rgb_array", show_ghost_target=True, camera_name="closeup")
        obs, info = env.reset(seed=0)
        frames, done, terminated, total, step = [], False, False, 0.0, 0
        while not done:
            obs, reward, terminated, truncated, info = env.step(_POLICY(obs))
            done, step, total = terminated or truncated, step + 1, total + reward
            if step % 2 and not done:
                continue
            state = env.get_state()
            frames.append(draw_rollout_hud(
                env.render(), title=f"15M zero-shot: {chain.phase_names[chain.segment_at(step)]}", step=step, sim_time_s=step * env.library.dt,
                reward=reward, cum_reward=total, pen_pos_err_mm=info["pen_pos_err_mm"], pen_axis_err_deg=info["pen_axis_err_deg"],
                spin_rev=info["pen_spin_rad"] / (2 * np.pi), max_vel_ratio=info["joint_vel_max_ratio"],
                status="FAILED" if terminated else "DONE" if done else "RUNNING", omega_cmd=chain.omega_cmd_palm[step],
                extra_tags={"TIPS": str(np.count_nonzero(state.fingertip_contact_force[0] > hand_contact_threshold()))},
            ))  # fmt: skip
        env.close()
        frames += frames[-1:] * 12
        made, _ = save_mp4_and_gif(frames, Path(scratch) / "demo", fps=25, max_gif_frames=2)
        video.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(made, video)
    print(f"{video}: {step}/{chain.clip.num_frames - 1} steps, {'failed' if terminated else 'completed'}")
    return int(terminated)


def phase_label(name: str) -> str:
    if name == ch.PALM_CRADLE_HUB_CLIP:
        return "CRADLE HOLD"
    return "BRIDGE IN -> CRADLE" if name.startswith("bridge_in_") else "BRIDGE OUT -> SPIN" if name.startswith("bridge_out_") else "SPIN"


def record_tour(output: Path, checkpoint: Path, video: Path, spokes: Sequence[str], dwell_frames: int) -> int:
    """One run without noise, closeup and top view side by side. Every second step is a frame, so it plays in real time.

    The video is only replaced if the policy completes the whole chain.
    """
    from allex_pen_spin.core.blind_spec import (
        BlindRewardSpec,
        compute_axis_rotation_vector,
    )
    from allex_pen_spin.viz.hud import draw_banner_label, draw_rollout_hud
    from allex_pen_spin.viz.video import hstack_frames, save_mp4_and_gif

    _init_worker(str(checkpoint))
    manifest, model = ch.CradleHubManifest.load(output), kinematic_model()
    whole = ch.compose_hub_chain(spokes, manifest, dwell_frames, model)
    chain = ch.compose_hub_chain(spokes, manifest, dwell_frames, model, whole.segment_slices[-1].start + TOUR_LAST_FRAMES)
    alpha = BlindRewardSpec().omega_ema_alpha
    with tempfile.TemporaryDirectory(prefix="cradle_hub_") as scratch:
        write_library(Path(scratch), {chain.clip.name: chain}, "cradle_chain")
        env = make_env(scratch, chain.clip.name, obs_noise=False, render_mode="rgb_array", show_ghost_target=True, camera_name="closeup")
        obs, info = env.reset(seed=0)
        axis, omega = env.get_state().pen_axis_palm[0], np.zeros(3)
        frames, done, terminated, step = [], False, False, 0
        while not done:
            obs, _, terminated, truncated, info = env.step(_POLICY(obs))
            done, step = terminated or truncated, step + 1
            now = env.get_state().pen_axis_palm[0]
            omega = (1 - alpha) * omega + alpha * compute_axis_rotation_vector(axis, now, env.library.dt)
            axis = now
            if step % 2 and not done:
                continue
            segment = chain.segment_at(step)
            motion = (segment + 1) // 4  # Segments repeat as spin, bridge in, hold, bridge out of the next motion.
            phase, command = phase_label(chain.phase_names[segment]), chain.omega_cmd_palm[step]
            speed = float(np.linalg.norm(command))
            target = f"target {speed:.1f} rad/s, axis ({', '.join(f'{v:+.2f}' for v in command / speed)})" if speed else "target 0 rad/s, hold"
            views = {}
            for camera in ("closeup", "top"):
                env.camera_name = camera
                views[camera] = env.render()
            views["closeup"] = draw_rollout_hud(
                views["closeup"], title=f"{motion + 1}/{len(spokes)} {spokes[motion]}", step=step, sim_time_s=step * env.library.dt,
                pen_pos_err_mm=info["pen_pos_err_mm"], pen_axis_err_deg=info["pen_axis_err_deg"],
                status="FAILED" if terminated else "DONE" if done else "RUNNING", omega_cmd=command, omega_perp=omega,
            )  # fmt: skip
            accent = (251, 191, 36) if "BRIDGE" in phase else (52, 211, 153) if phase == "SPIN" else (56, 189, 248)
            views["top"] = draw_banner_label(views["top"], phase, subtitle=f"{target} | actual {np.linalg.norm(omega):.1f} rad/s", accent=accent)
            frames.append(hstack_frames([views["closeup"], views["top"]]))
        env.close()
        print(f"{' -> '.join(spokes)}: {step}/{chain.clip.num_frames - 1} steps, {'failed' if terminated else 'completed'}")
        if terminated:
            return 1
        frames += frames[-1:] * 12
        made, _ = save_mp4_and_gif(frames, Path(scratch) / "tour", fps=25, max_gif_frames=2)
        video.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(made, video)
    print(f"{video}: {len(frames)} frames")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", metavar="STAGE", help=f"any of {', '.join(STAGES + EXTRA_STAGES)} (default: all but {', '.join(EXTRA_STAGES)})")
    parser.add_argument("--profile", choices=PROFILES, default="mixed", help="spokes, chains and commands of the hub (default: mixed)")
    parser.add_argument("--out-dir", "--output", dest="output", type=Path, help="(default: the directory of the profile)")
    parser.add_argument("--pure-palm-cmd", action=argparse.BooleanOptionalAction, help="command exactly (wx, 0, 0) (default: as in the profile)")
    parser.add_argument("--checkpoint", type=Path, default=TEACHER, help="Mimic policy that plays the bridges")
    parser.add_argument("--kinematic-only", action="store_true", help="choose bridges by their kinematics alone and play nothing")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--dwell-frames", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=10, help="runs with observation noise per leg and chain")
    parser.add_argument("--max-anchors", type=int, default=16, help="most anchors per edge to solve and play")
    parser.add_argument("--finalists", type=int, default=6, help="bridges per edge that are played with more noise")
    parser.add_argument("--video", type=Path, help="where demo or tour is written, if not in docs/videos")
    args = parser.parse_args()
    if unknown := set(args.stages) - set(STAGES + EXTRA_STAGES):
        parser.error(f"unknown stages {sorted(unknown)}")
    profile = PROFILES[args.profile]
    if args.pure_palm_cmd is not None:
        profile = replace(profile, pure_palm_cmd=args.pure_palm_cmd)
    args.output = args.output or profile.output
    if args.kinematic_only and (played := set(args.stages) - {"bridges", "chains"}):
        parser.error(f"{sorted(played)} need a policy, which --kinematic-only leaves out")
    default_stages = ("bridges", "chains") if args.kinematic_only else STAGES if args.profile == "mixed" else ("bridges", "legs", "chains")
    stages, checkpoint = args.stages or default_stages, None if args.kinematic_only else args.checkpoint
    if "bridges" not in stages and ch.CradleHubManifest.load(args.output).pure_palm_cmd != profile.pure_palm_cmd:
        parser.error(f"the manifest in {args.output} has another --pure-palm-cmd, build its bridges again")
    run = {
        "bridges": lambda: build_bridges(args.output, checkpoint, args.workers, args.max_anchors, args.finalists, args.dwell_frames, profile),
        "legs": lambda: test_legs(args.output, args.checkpoint, args.workers, args.dwell_frames, args.repeats),
        "chains": lambda: write_chains(args.output, args.dwell_frames, profile.chains) if checkpoint is None else test_chains(args.output, args.checkpoint, args.workers, args.dwell_frames, args.repeats, profile.chains),
        "demo": lambda: record_demo(args.output, args.checkpoint, args.video or DEMO, DEMO_SPOKES, args.dwell_frames),
        "tour": lambda: record_tour(args.output, args.checkpoint, args.video or TOUR, TOUR_SPOKES, args.dwell_frames),
    }
    for stage in stages:
        began = time.time()
        print(f"--- {stage}", flush=True)
        if code := run[stage]():
            return code
        print(f"{stage}: {time.time() - began:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
