#!/usr/bin/env python3
"""Run a single training recipe or the five nominal teacher-to-student phases.

    python scripts/train_pipeline.py --recipe configs/mimic.yaml --dry-run
    python scripts/train_pipeline.py --phase all --out runs/rebuild --dry-run
    python scripts/train_pipeline.py --phase blind_geared_low_grip --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from allex_pen_spin import paths
from allex_pen_spin.training.recipes import (
    NOMINAL_PHASES,
    PIPELINE_RECIPE_PATHS,
    DAggerRecipe,
    FlashSACRecipe,
    Recipe,
    apply_recipe_overrides,
    load_recipe,
    make_optimizer_factory,
)


def _configure_runtime_env(device: str) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    if str(device).startswith("cuda"):
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def run_flashsac_recipe(
    recipe: FlashSACRecipe,
    *,
    dry_run: bool = False,
    show_progress: bool = True,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute (or dry-run validate) a ``FlashSACRecipe`` using ``jaxbl.FlashSAC`` directly."""
    out_dir = Path(recipe.out)
    env_id = recipe.resolved_env_id
    summary: dict[str, Any] = {
        "kind": "flashsac",
        "name": recipe.name,
        "task": recipe.task,
        "env": env_id,
        "backend": recipe.backend,
        "device": recipe.device,
        "out": str(out_dir),
        "dry_run": dry_run,
        "recipe": recipe.to_dict(),
    }
    if dry_run:
        print(f"[DRY-RUN] FlashSAC name={recipe.name} task={recipe.task} -> env={env_id} ({recipe.backend}, {recipe.device})")
        print(
            f"  steps={recipe.steps:,} workers={recipe.workers} batch={recipe.batch_size} "
            f"train_freq={recipe.train_freq} grad_steps={recipe.gradient_steps} "
            f"dtype={recipe.compute_dtype}"
        )
        print(
            f"  actor={list(recipe.actor_blocks)} critic={list(recipe.critic_blocks)} "
            f"lr={recipe.learning_rate}->{recipe.learning_rate_end} "
            f"(transition={recipe.resolved_lr_transition_steps:,})"
        )
        print(
            f"  cvar=(alpha={recipe.actor_cvar_alpha}, weight={recipe.actor_cvar_weight}) "
            f"zeta=(mu={recipe.actor_noise_zeta_mu}, max={recipe.actor_noise_zeta_max}) "
            f"ent_coef={recipe.ent_coef}"
        )
        if recipe.init_params:
            print(f"  init_params={recipe.init_params} (actor_warmup_updates={recipe.actor_warmup_updates})")
        if recipe.init_actor_params:
            print(
                f"  init_actor_params={recipe.init_actor_params} "
                f"(actor_warmup_updates={recipe.actor_warmup_updates})"
            )
        if recipe.offline_data:
            print(f"  offline_data={recipe.offline_data} (offline_ratio={recipe.offline_ratio})")
        print(f"  out={out_dir}")
        return summary

    _configure_runtime_env(recipe.device)
    from jaxbl.FlashSAC.flashsac import FlashSAC

    from allex_pen_spin.training import (
        AllexEnvAdapter,
        FileCheckpointStore,
        FlashSACNetworkConfig,
        build_run_metadata,
        make_allex_replay_factory,
        make_flashsac_model_builder,
        make_logger_factory,
        make_progress_factory,
    )

    adapter = AllexEnvAdapter(
        env_id,
        backend=recipe.backend,
        device=recipe.device,
        jax_arrays=recipe.jax_arrays,
        reuse_for_eval=recipe.reuse_for_eval,
        share_actor_obs=recipe.share_actor_obs,
        observation_key=recipe.observation_key,
        episode_length=recipe.episode_length,
    )
    model_builder_maker = make_flashsac_model_builder(
        actor_blocks=recipe.actor_blocks,
        critic_blocks=recipe.critic_blocks,
        activation=recipe.activation,
        compute_dtype=recipe.compute_dtype,
    )
    actor_cfg = FlashSACNetworkConfig(
        blocks=recipe.actor_blocks,
        activation=recipe.activation,
        compute_dtype=recipe.compute_dtype,
    )
    critic_cfg = FlashSACNetworkConfig(
        blocks=recipe.critic_blocks,
        activation=recipe.activation,
        compute_dtype=recipe.compute_dtype,
    )
    policy_kwargs: dict[str, Any] = {
        "actor_model": actor_cfg,
        "critic_model": critic_cfg,
        "compute_dtype": recipe.compute_dtype,
    }
    agent = FlashSAC(
        env_builder=adapter,
        model_builder_maker=model_builder_maker,
        num_workers=recipe.workers,
        eval_eps=recipe.workers if recipe.eval_eps is None else recipe.eval_eps,
        gamma=recipe.gamma,
        learning_rate=recipe.learning_rate,
        learning_rate_end=recipe.learning_rate_end,
        lr_transition_steps=recipe.resolved_lr_transition_steps,
        buffer_size=recipe.buffer_size,
        train_freq=recipe.train_freq,
        gradient_steps=recipe.gradient_steps,
        max_updates_per_chunk=recipe.max_updates_per_chunk,
        batch_size=recipe.batch_size,
        n_step=recipe.n_step,
        learning_starts=recipe.learning_starts,
        target_network_update_tau=recipe.target_network_update_tau,
        reward_normalization=recipe.reward_normalization,
        normalized_G_max=recipe.normalized_G_max,
        ent_coef=recipe.ent_coef,
        sigma_target=recipe.sigma_target,
        actor_update_period=recipe.actor_update_period,
        actor_cvar_alpha=recipe.actor_cvar_alpha,
        actor_cvar_weight=recipe.actor_cvar_weight,
        actor_noise_zeta_mu=recipe.actor_noise_zeta_mu,
        actor_noise_zeta_max=recipe.actor_noise_zeta_max,
        n_atoms=recipe.n_atoms,
        use_checkpointing=recipe.use_checkpointing,
        log_interval=recipe.log_interval,
        log_dir=str(out_dir),
        policy_kwargs=policy_kwargs,
        seed=recipe.seed,
        optimizer_factory=make_optimizer_factory(recipe.optimizer, eps=recipe.optimizer_eps),
        replay_factory=make_allex_replay_factory(),
        checkpoint_store=FileCheckpointStore(),
        memory_backend=recipe.memory_backend,
        offline_data=recipe.offline_data,
        offline_ratio=recipe.offline_ratio,
        actor_warmup_updates=recipe.actor_warmup_updates,
        init_params=recipe.init_params,
        init_actor_params=recipe.init_actor_params,
    )

    def _metadata_builder(_agent: Any) -> dict[str, Any]:
        args_meta = {
            **recipe.to_dict(),
            "algo": "FlashSAC",
            "env_backend": recipe.backend,
            "env_share_actor_obs": recipe.share_actor_obs,
            "env_observation_key": recipe.observation_key,
            "obs_rms_norm": False,
        }
        return build_run_metadata(
            command=list(command or sys.argv),
            arguments=args_meta,
            actor_model=actor_cfg.to_model_dict(),
            critic_model=critic_cfg.to_model_dict(),
            training_env_info=adapter.last_env_info or {},
            evaluation_env_info=adapter.last_eval_env_info,
            shared_evaluation_env=recipe.reuse_for_eval,
            algorithm_parameters={
                "gamma": recipe.gamma,
                "n_step": recipe.n_step,
                "learning_rate": recipe.learning_rate,
                "learning_rate_end": recipe.learning_rate_end,
                "lr_transition_steps": recipe.resolved_lr_transition_steps,
                "compute_dtype": recipe.compute_dtype,
                "actor_cvar_alpha": recipe.actor_cvar_alpha,
                "actor_cvar_weight": recipe.actor_cvar_weight,
                "actor_noise_zeta_mu": recipe.actor_noise_zeta_mu,
                "actor_noise_zeta_max": recipe.actor_noise_zeta_max,
                "ent_coef": recipe.ent_coef,
                "offline_data": recipe.offline_data,
                "offline_ratio": recipe.offline_ratio,
                "actor_warmup_updates": recipe.actor_warmup_updates,
            },
        )

    try:
        agent.learn(
            total_timesteps=recipe.steps,
            log_interval=recipe.log_interval,
            experiment_name=recipe.experiment_name,
            run_name=recipe.resolved_run_name,
            eval_num=recipe.eval_num,
            logger_factory=make_logger_factory(exact_dir=True, run_metadata=_metadata_builder),
            progress_factory=make_progress_factory(enabled=show_progress),
            save_eval_checkpoint=recipe.save_eval_checkpoint,
        )
    finally:
        agent._close_envs_quietly()

    summary["checkpoint"] = str(out_dir / "params")
    summary["run_json"] = str(out_dir / "run.json")
    return summary


def run_dagger_recipe(
    recipe: DAggerRecipe,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute (or dry-run validate) a ``DAggerRecipe`` via ``scripts/train_blind_dagger.py``."""
    dagger_script = paths.REPO_ROOT / "scripts" / "train_blind_dagger.py"
    cmd = [sys.executable, str(dagger_script), *recipe.to_cli_args()]
    summary: dict[str, Any] = {
        "kind": "dagger",
        "name": recipe.name,
        "teacher": recipe.teacher,
        "out": recipe.out,
        "save_rlpd_dataset": recipe.save_rlpd_dataset,
        "dry_run": dry_run,
        "command": cmd,
        "recipe": recipe.to_dict(),
    }
    if dry_run:
        print(f"[DRY-RUN] DAgger name={recipe.name} ({recipe.backend}, {recipe.device})")
        print(
            f"  teacher={recipe.teacher} hidden={list(recipe.hidden)} history={recipe.history} "
            f"iters={recipe.dagger_iters} x envs={recipe.num_envs} x steps={recipe.rollout_steps} "
            f"= {recipe.total_labels:,} labels"
        )
        print(
            f"  aux_loss_weight={recipe.aux_loss_weight} obs_rms_norm={recipe.obs_rms_norm}"
        )
        if recipe.save_rlpd_dataset:
            print(f"  save_rlpd_dataset={recipe.save_rlpd_dataset}")
        print(f"  out={recipe.out}")
        print(f"  cmd={' '.join(cmd)}")
        return summary

    _configure_runtime_env(recipe.device)
    if recipe.save_rlpd_dataset:
        Path(recipe.save_rlpd_dataset).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return summary


def resolve_pipeline_chain(
    phase: str, overrides: dict[str, Any]
) -> list[Recipe]:
    """Link the nominal checkpoints and shared replay, optionally under a new root."""
    if phase != "all":
        return [apply_recipe_overrides(load_recipe(PIPELINE_RECIPE_PATHS[phase]), overrides)]

    root = Path(overrides["out"]) if overrides.get("out") else None
    shared = {
        key: value
        for key, value in overrides.items()
        if key not in ("out", "init_params", "init_actor_params", "offline_data", "offline_ratio")
    }

    def stage(name: str) -> Recipe:
        recipe = load_recipe(PIPELINE_RECIPE_PATHS[name])
        if root is not None:
            recipe = replace(recipe, out=str(root / Path(recipe.out).name))
        return apply_recipe_overrides(recipe, shared)

    mimic, synth, dagger, foundation, mastery = map(stage, NOMINAL_PHASES)
    assert isinstance(mimic, FlashSACRecipe) and isinstance(synth, FlashSACRecipe)
    assert isinstance(dagger, DAggerRecipe) and dagger.save_rlpd_dataset
    assert isinstance(foundation, FlashSACRecipe) and isinstance(mastery, FlashSACRecipe)

    mimic = apply_recipe_overrides(mimic, {k: overrides.get(k) for k in ("init_params", "init_actor_params")})
    synth = replace(synth, init_params=mimic.out)
    replay = Path(dagger.save_rlpd_dataset)
    if root is not None:
        replay = root / "rlpd" / replay.name
    dagger = replace(dagger, teacher=synth.out, save_rlpd_dataset=str(overrides.get("offline_data") or replay))
    rl_options = {"offline_data": dagger.save_rlpd_dataset, "offline_ratio": overrides.get("offline_ratio")}
    foundation = apply_recipe_overrides(
        foundation, {**rl_options, "init_actor_params": str(Path(dagger.out) / "last")}
    )
    mastery = apply_recipe_overrides(mastery, {**rl_options, "init_params": foundation.out})
    return [mimic, synth, dagger, foundation, mastery]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pure-Python jaxbl FlashSAC & Blind DAgger training pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--recipe", type=Path, help="Path to a FlashSAC or DAgger YAML recipe")
    target.add_argument(
        "--phase",
        choices=(*PIPELINE_RECIPE_PATHS.keys(), "all"),
        help="Select one phase. 'all' runs " + " -> ".join(NOMINAL_PHASES),
    )
    parser.add_argument("--steps", type=int, default=None, help="Override total training steps")
    parser.add_argument("--workers", type=int, default=None, help="Override parallel env worker count")
    parser.add_argument("--eval-num", type=int, default=None, help="Override number of periodic eval checkpoints")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--device", type=str, default=None, help="Override compute/sim device (e.g. cuda:0, cpu)")
    parser.add_argument("--backend", type=str, default=None, help="Override simulator backend (mjlab, gymnasium, isaaclab)")
    parser.add_argument("--init-params", type=str, default=None, help="Override full checkpoint warm-start path")
    parser.add_argument("--init-actor-params", type=str, default=None, help="Override actor-only warm-start path")
    parser.add_argument("--offline-data", type=str, default=None, help="Replay path (also the DAgger export destination for all)")
    parser.add_argument("--offline-ratio", type=float, default=None, help="Override RLPD offline batch ratio in [0, 1]")
    parser.add_argument("--out", type=str, default=None, help="Output directory for one phase, or root for all five phases and replay")
    parser.add_argument("--dry-run", action="store_true", help="Validate recipe(s) and print plan without running")
    parser.add_argument("--json", action="store_true", help="Print structured JSON summary at completion")
    return parser


def main(argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    parser = build_parser()
    args = parser.parse_args(argv)
    overrides = {
        "steps": args.steps,
        "workers": args.workers,
        "eval_num": args.eval_num,
        "seed": args.seed,
        "device": args.device,
        "backend": args.backend,
        "init_params": args.init_params,
        "init_actor_params": args.init_actor_params,
        "offline_data": args.offline_data,
        "offline_ratio": args.offline_ratio,
        "out": args.out,
    }
    if args.recipe is not None:
        recipes = [apply_recipe_overrides(load_recipe(args.recipe), overrides)]
    else:
        recipes = resolve_pipeline_chain(args.phase, overrides)

    command = sys.argv if argv is None else ["train_pipeline.py", *argv]
    results: list[dict[str, Any]] = []
    for recipe in recipes:
        if isinstance(recipe, DAggerRecipe):
            results.append(run_dagger_recipe(recipe, dry_run=args.dry_run))
        elif args.phase == "all" and not args.dry_run:
            # Release JAX and simulator allocations before the next stage, including DAgger.
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context

            with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
                results.append(pool.submit(run_flashsac_recipe, recipe, command=command).result())
        else:
            results.append(run_flashsac_recipe(recipe, dry_run=args.dry_run, command=command))

    if args.json:
        print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
