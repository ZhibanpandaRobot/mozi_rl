"""Run the walk training recipe in its own process."""

import argparse
import hashlib
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path


def configure(args, iteration, from_scratch):
    from rl.core.runtime import load_mjlab

    load_mjlab()
    from . import action_bound, model, official, official_symmetry
    from .randomization import configure_mass_randomization
    from .recipe import WalkRecipe
    from .settings import WalkConfig

    recipe = WalkRecipe(WalkConfig(from_scratch=from_scratch, iterations=args.iterations, resume_iteration=iteration))
    cfg = model.apply_policy_order(official.environment(args.num_envs))
    configure_mass_randomization(cfg)
    settings = recipe.cfg
    action_bound.configure(
        cfg,
        settings.leg_margin,
        settings.arms.arm_envelope_deg,
        settings.arms.shoulder_pitch_envelope_deg,
        settings.bound_penalty,
        True,
        settings.arm_margin,
    )
    recipe.configure(cfg)
    agent = official_symmetry.with_strict_symmetry(official.algorithm())
    agent.actor.distribution_cfg["init_std"] = recipe.cfg.std
    agent.algorithm.entropy_coef = recipe.cfg.entropy
    agent.save_interval = args.save_interval
    agent.experiment_name = "walk"
    cfg.seed = agent.seed = args.seed
    agent.max_iterations = args.iterations
    return cfg, agent, recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--save-interval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fresh-optimizer", action="store_true")
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    if args.iterations is None:
        args.iterations = 3000 if args.resume else 25000
    if min(args.iterations, args.num_envs, args.save_interval) < 1:
        parser.error("iterations, num-envs and save-interval must be positive")
    import torch

    torch.set_num_threads(4)
    state = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if state is not None and (
        state["actor_state_dict"]["mlp.0.weight"].shape[1],
        state["critic_state_dict"]["mlp.0.weight"].shape[1],
    ) != (63, 80):
        parser.error("Expected a walk checkpoint with 63 actor and 80 critic inputs")
    iteration = int(state["iter"]) if state else 0
    args.run_dir.mkdir(parents=True, exist_ok=False)
    infos = (state.get("infos") or {}) if state else {}
    previous_curriculum = infos.get("walk_curriculum")
    from_scratch = state is None or bool(previous_curriculum and previous_curriculum["from_scratch"])
    cfg, agent, recipe = configure(args, iteration, from_scratch)
    from mjlab.utils.os import dump_yaml

    from rl.core.runtime import snapshot_sources
    from rl.policy_manifest import write_json
    from .settings import configuration_snapshot

    from .. import robot
    from .curriculum import START
    from .model import XML

    dump_yaml(args.run_dir / "env.yaml", configuration_snapshot(cfg))
    dump_yaml(args.run_dir / "agent.yaml", configuration_snapshot(agent))
    hashes = snapshot_sources(args.run_dir / "source")
    tree = ET.parse(XML)
    mesh_dir = XML.parent / tree.find("compiler").attrib["meshdir"]
    meshes = sorted({(mesh_dir / mesh.attrib["file"]).resolve() for mesh in tree.iter("mesh") if "file" in mesh.attrib})
    assets = (XML, *meshes, robot.BAM, Path(__file__).with_name("latency_fw1130_us.txt"))
    for source in assets:
        rel = source.relative_to(robot.ROOT)
        target = args.run_dir / "source" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        hashes[rel.as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(
        args.run_dir / "manifest.json",
        {
            "task": "walk",
            "resume": str(args.resume) if args.resume else None,
            "resume_iteration": iteration,
            "source_sha256": hashes,
            "iterations": args.iterations,
            "seed": args.seed,
            "num_envs": args.num_envs,
            "device": args.device,
            "curriculum": START if from_scratch else "walk continuation",
            "recipe": asdict(recipe.cfg),
        },
    )
    if args.config_only:
        return
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

    from ..export import export_checkpoint

    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        if from_scratch:
            from .curriculum import install

            install(env)
        env.sim.expand_model_fields(("dof_frictionloss", "dof_damping"))
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        obs = wrapped.get_observations()
        if (obs["actor"].shape[-1], obs["critic"].shape[-1], wrapped.num_actions) != (63, 80, 18):
            raise ValueError("Training environment violates the walk policy contract")
        curriculum = env.curriculum_manager.get_term_cfg("staged_curriculum")
        schedule = curriculum.func

        class WalkRunner(MjlabOnPolicyRunner):
            def save(self, path, infos=None):
                progress = schedule.state_dict()
                super().save(
                    path,
                    {
                        **(infos or {}),
                        "walk_curriculum": {
                            "from_scratch": from_scratch,
                            **progress,
                        },
                    },
                )

        runner = WalkRunner(wrapped, asdict(agent), str(args.run_dir), device=args.device)
        runner.alg._walk_env = env
        runner.alg.actor.distribution.std_floor = recipe.std_floor_now
        if state is not None:
            runner.alg.load(
                state,
                {"actor": True, "critic": True, "optimizer": not args.fresh_optimizer, "iteration": True},
                strict=True,
            )
            runner.current_learning_iteration = iteration + 1
            if previous_curriculum and from_scratch:
                env.common_step_counter = infos["env_state"]["common_step_counter"]
                for stage in curriculum.params["stages"][: previous_curriculum["current"]]:
                    stage["apply"](env)
                schedule.load_state_dict(previous_curriculum)
            elif not previous_curriculum:
                with torch.no_grad():
                    runner.alg.actor.distribution.std_param.fill_(recipe.cfg.reset_std)
        if not from_scratch:
            stages = curriculum.params["stages"]
            stages[0]["apply"](env)
            schedule.current = 1
        env.reset()
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
        final = args.run_dir / "checkpoint.pt"
        runner.save(str(final))
        export_checkpoint(final, args.run_dir / "export")
    finally:
        env.close()


if __name__ == "__main__":
    main()
