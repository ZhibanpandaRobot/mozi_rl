"""Offline-first training logger (console + JSONL + TensorBoard + opt-in W&B).

Ported and adapted from HybridRobotics/supermimic (`src/supermimic/utils/logger.py`,
Apache License 2.0) to run completely offline inside `mozi_rl` run directories.
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import statistics
import time
from typing import Any

import torch


class Logger:
    """Tracks episode returns/lengths and writes console, JSONL, TensorBoard, and optional W&B."""

    def __init__(
        self,
        run_name: str | None,
        num_envs: int,
        max_episode_length: int,
        device: str,
        *,
        log_dir: Path | str | None = None,
        use_tensorboard: bool = True,
        use_wandb: bool = False,
    ) -> None:
        self.run_name = run_name or "supermimic"
        self.num_envs = num_envs
        self.max_episode_length = max_episode_length
        self.device = device
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.use_wandb = use_wandb

        self._jsonl_path: Path | None = None
        self._tb_writer: Any = None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._jsonl_path = self.log_dir / "metrics.jsonl"
            if use_tensorboard:
                try:
                    from torch.utils.tensorboard import SummaryWriter

                    self._tb_writer = SummaryWriter(log_dir=str(self.log_dir))
                except Exception:
                    self._tb_writer = None

        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.ep_extras: list[dict] = []
        self.rewbuffer: deque[float] = deque(maxlen=100)
        self.lenbuffer: deque[float] = deque(maxlen=100)
        self.cur_reward_sum = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )
        self.cur_episode_length = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )

    def process_env_step(
        self,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        extras: dict,
    ) -> None:
        if "episode" in extras:
            self.ep_extras.append(extras["episode"])
        elif "log" in extras:
            self.ep_extras.append(extras["log"])

        self.cur_reward_sum += rewards
        self.cur_episode_length += 1

        flush_mask = terminated | (self.cur_episode_length >= self.max_episode_length)
        new_ids = flush_mask.nonzero(as_tuple=False)
        if len(new_ids) > 0:
            self.rewbuffer.extend(
                self.cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist()
            )
            self.lenbuffer.extend(
                self.cur_episode_length[new_ids][:, 0].cpu().numpy().tolist()
            )
            self.cur_reward_sum[new_ids] = 0
            self.cur_episode_length[new_ids] = 0

    def _episode_extras(self) -> dict[str, float]:
        means: dict[str, float] = {}
        all_keys = dict.fromkeys(k for extra in self.ep_extras for k in extra)
        for key in all_keys:
            parts = []
            for ep_info in self.ep_extras:
                if key not in ep_info:
                    continue
                val = ep_info[key]
                if not isinstance(val, torch.Tensor):
                    val = torch.tensor([float(val)], device=self.device)
                else:
                    val = val.to(self.device, dtype=torch.float32).reshape(-1)
                if val.ndim == 0:
                    val = val.unsqueeze(0)
                parts.append(val)
            if parts:
                means[key] = torch.mean(torch.cat(parts)).item()
        return means

    def _build_console_log(
        self,
        it: int,
        total_it: int,
        fps: int,
        collect_time: float,
        wm_learn_time: float,
        policy_learn_time: float,
        losses: dict[str, float],
        extras: dict[str, float],
        iteration_time: float,
        width: int,
        pad: int,
    ) -> str:
        lines = [
            "#" * width,
            f" SuperMimic iteration {it}/{total_it} ".center(width),
            "",
            f"{'Run name:':>{pad}} {self.run_name}",
            f"{'Total steps:':>{pad}} {self.tot_timesteps}",
            f"{'Steps per second:':>{pad}} {fps}",
            f"{'Collection time:':>{pad}} {collect_time:.3f}s",
            f"{'WM Learning time:':>{pad}} {wm_learn_time:.3f}s",
            f"{'Policy Learning time:':>{pad}} {policy_learn_time:.3f}s",
        ]
        for key, value in losses.items():
            lines.append(f"{f'{key}:':>{pad}} {value:.4f}")
        if len(self.rewbuffer) > 0:
            lines.append(f"{'Mean reward:':>{pad}} {statistics.mean(self.rewbuffer):.2f}")
            lines.append(
                f"{'Mean episode length:':>{pad}} {statistics.mean(self.lenbuffer):.2f}"
            )
        for key, value in extras.items():
            label = f"{key}:" if "/" in key else f"Episode {key}:"
            lines.append(f"{label:>{pad}} {value:.4f}")
        done_it = it + 1
        remaining_it = max(0, total_it - done_it)
        eta = self.tot_time / done_it * remaining_it if done_it > 0 else 0.0
        lines += [
            "-" * width,
            f"{'Iteration time:':>{pad}} {iteration_time:.2f}s",
            f"{'Time elapsed:':>{pad}} {time.strftime('%H:%M:%S', time.gmtime(self.tot_time))}",
            f"{'ETA:':>{pad}} {time.strftime('%H:%M:%S', time.gmtime(eta))}",
        ]
        return "\n".join(lines)

    def log(
        self,
        it: int,
        total_it: int,
        collect_time: float,
        wm_learn_time: float,
        policy_learn_time: float,
        loss_dict: dict[str, float | torch.Tensor],
        num_collected_steps: int,
        width: int = 80,
        pad: int = 38,
        quiet: bool = False,
    ) -> dict[str, float]:
        iteration_time = collect_time + wm_learn_time + policy_learn_time
        self.tot_timesteps += num_collected_steps
        self.tot_time += iteration_time
        fps = int(num_collected_steps / (iteration_time + 1e-6))

        extras = self._episode_extras()
        on_device = [k for k, v in loss_dict.items() if isinstance(v, torch.Tensor)]
        values = (
            torch.stack([loss_dict[k].detach().float().reshape(()) for k in on_device]).tolist()
            if on_device
            else []
        )
        losses: dict[str, float] = {
            **{k: float(v) for k, v in loss_dict.items() if not isinstance(v, torch.Tensor)},
            **dict(zip(on_device, values, strict=True)),
        }
        row: dict[str, float] = {
            **losses,
            "Perf/total_fps": float(fps),
            "Perf/collection_time": float(collect_time),
            "Perf/wm_learning_time": float(wm_learn_time),
            "Perf/policy_learning_time": float(policy_learn_time),
            "Perf/total_steps": float(self.tot_timesteps),
        }
        if len(self.rewbuffer) > 0:
            row["Train/mean_reward"] = float(statistics.mean(self.rewbuffer))
            row["Train/mean_episode_length"] = float(statistics.mean(self.lenbuffer))
        row |= {k if "/" in k else f"Episode/{k}": float(v) for k, v in extras.items()}

        if self._jsonl_path is not None:
            record = {"iteration": it, "timestamp": time.time(), **row}
            with self._jsonl_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(record) + "\n")

        if self._tb_writer is not None:
            for key, value in row.items():
                self._tb_writer.add_scalar(key, value, global_step=it)
            self._tb_writer.flush()

        if self.use_wandb:
            import wandb

            if wandb.run is not None:
                wandb.log(row, step=it)

        if not quiet:
            print(
                self._build_console_log(
                    it,
                    total_it,
                    fps,
                    collect_time,
                    wm_learn_time,
                    policy_learn_time,
                    losses,
                    extras,
                    iteration_time,
                    width,
                    pad,
                ),
                flush=True,
            )
        self.ep_extras.clear()
        return row

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.close()
            self._tb_writer = None
