"""Profile one WAM training step without starting a Lightning trainer.

This is intentionally a diagnostic script.  It loads one small cached batch,
warms up CUDA kernels once, then reports wall-clock time for the major WAM
forward sections, loss, backward, and optimizer.step().
"""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import torch
from torch.utils.data import DataLoader

from navsim.agents.WAM.config import WAMConfig
from navsim.agents.WAM.wam_agent import WAMAgent
from navsim.planning.training.dataset import CacheOnlyDataset


def move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    return value


class Timer:
    def __init__(self, device: torch.device) -> None:
        self.device = device

    def measure(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        torch.cuda.synchronize(self.device)
        return result, time.perf_counter() - start


def wrap_method(obj: Any, name: str, timings: dict[str, list[float]], timer: Timer) -> None:
    original = getattr(obj, name)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        result, elapsed = timer.measure(original, *args, **kwargs)
        timings[name].append(elapsed)
        return result

    setattr(obj, name, wrapped)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("world", "joint"), default="joint")
    parser.add_argument("--pdm", action="store_true")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--num-logs", type=int, default=1)
    parser.add_argument("--num-batches", type=int, default=1)
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--cache-path", default=str(project_root / "exp/wam_cache_navtrain"))
    parser.add_argument("--metric-cache-path", default=str(project_root / "exp/train_metric_cache"))
    parser.add_argument("--depth-root", default=str(project_root / "dataset/depth_labels_da3"))
    parser.add_argument(
        "--checkpoint",
        default=str(project_root / "exp/wam/wam_stage1_world/lightning_logs/version_0/checkpoints/last.ckpt"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; run this script in the real training environment")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    config = WAMConfig()
    kwargs: dict[str, Any] = dict(
        config=config,
        stage=args.stage,
        lr_args={"name": "AdamW", "base_lr": 2e-4, "base_batch_size": 64},
        batch_size=args.batch_size,
        num_gpus=1,
        depth_root=args.depth_root,
        depth_split="navtrain",
        gpu_pdm_enabled=args.pdm,
        gpu_pdm_context_root=args.metric_cache_path if args.pdm else None,
        progress_bar=False,
    )
    if args.stage == "joint":
        kwargs["world_checkpoint_path"] = args.checkpoint
    agent = WAMAgent(**kwargs)
    agent.to(device)
    model = agent._require_model()
    model.train()
    agent.train()

    # Restrict cache discovery to one log.  The first log is sufficient for a
    # timing comparison and avoids scanning the complete 900GB cache index.
    cache_root = Path(args.cache_path)
    log_names = sorted(path.name for path in cache_root.iterdir() if path.is_dir())[:args.num_logs]
    if not log_names:
        raise RuntimeError(f"no cached logs found under {cache_root}")
    dataset = CacheOnlyDataset(
        cache_path=args.cache_path,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=log_names,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    batch_iter = iter(loader)
    features, targets = next(batch_iter)
    features = move_to_device(features, device)
    targets = move_to_device(targets, device)
    print(f"stage={args.stage} pdm={args.pdm} batch={args.batch_size} log={log_names[0]}")
    print("feature_shapes=" + str({key: tuple(value.shape) for key, value in features.items() if torch.is_tensor(value)}))
    print("target_shapes=" + str({key: tuple(value.shape) for key, value in targets.items() if torch.is_tensor(value)}))

    timings: dict[str, list[float]] = defaultdict(list)
    timer = Timer(device)
    for obj, name in (
        (model, "_encode_history"),
        (model, "_rollout"),
        (model.trajectory_decoder, "initialize"),
        (model.candidate_scorer, "forward"),
        (model, "_decode_current_reconstruction"),
    ):
        wrap_method(obj, name, timings, timer)
    if agent._gpu_pdm_scorer is not None:
        wrap_method(agent._gpu_pdm_scorer, "score", timings, timer)
        wrap_method(agent._gpu_pdm_scorer, "_load_context", timings, timer)
        wrap_method(agent._gpu_pdm_scorer, "local_to_global_10hz", timings, timer)
        wrap_method(agent._gpu_pdm_scorer, "_score_pdms_v1", timings, timer)
        # NavsimSceneBatch is imported inside score(), so replace the module
        # symbol after the agent has been constructed and before the first call.
        import gps.navsim.pdm_scorer as gps_pdm_scorer

        original_scene_batch = gps_pdm_scorer.NavsimSceneBatch

        class TimedSceneBatch(original_scene_batch):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                _, elapsed = timer.measure(
                    super(TimedSceneBatch, self).__init__, *args, **kwargs
                )
                timings["NavsimSceneBatch.__init__"].append(elapsed)

        gps_pdm_scorer.NavsimSceneBatch = TimedSceneBatch

    def forward_fn() -> dict[str, Any]:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            return agent.forward_with_targets(features, targets)

    def loss_fn(prediction: dict[str, Any]) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            return agent.compute_loss(features, targets, prediction)

    def one_step() -> tuple[dict[str, Any], dict[str, torch.Tensor], float, float]:
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        optimizer.zero_grad(set_to_none=True)
        prediction, forward_elapsed = timer.measure(forward_fn)
        loss_dict, loss_elapsed = timer.measure(loss_fn, prediction)
        loss = loss_dict["loss"]
        _, backward_elapsed = timer.measure(loss.backward)
        _, optimizer_elapsed = timer.measure(optimizer.step)
        return prediction, loss_dict, forward_elapsed, loss_elapsed + backward_elapsed + optimizer_elapsed

    print("warmup_begin")
    _, _, warmup_forward, warmup_tail = one_step()
    model.zero_grad(set_to_none=True)
    print(f"warmup_forward={warmup_forward:.3f}s warmup_loss_backward_step={warmup_tail:.3f}s")
    timings.clear()

    measured = 0
    for repeat in range(args.num_batches):
        try:
            next_features, next_targets = next(batch_iter)
        except StopIteration:
            break
        features = move_to_device(next_features, device)
        targets = move_to_device(next_targets, device)
        model.zero_grad(set_to_none=True)
        prediction, loss_dict, forward_elapsed = None, None, None
        prediction, forward_elapsed = timer.measure(forward_fn)
        loss_dict, loss_elapsed = timer.measure(loss_fn, prediction)
        loss = loss_dict["loss"]
        _, backward_elapsed = timer.measure(loss.backward)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        _, optimizer_elapsed = timer.measure(optimizer.step)
        print(
            f"repeat={repeat} total={forward_elapsed + loss_elapsed + backward_elapsed + optimizer_elapsed:.3f}s "
            f"forward={forward_elapsed:.3f}s loss={loss_elapsed:.3f}s "
            f"backward={backward_elapsed:.3f}s optimizer={optimizer_elapsed:.3f}s "
            f"loss_value={float(loss.detach()):.5f}"
        )
        measured += 1

    if measured == 0:
        print("No post-warmup batches were available; increase --num-logs or check the cache.")

    print("section_totals:")
    for name, values in timings.items():
        print(f"  {name}: count={len(values)} total={sum(values):.3f}s values=" + ",".join(f"{v:.3f}" for v in values))


if __name__ == "__main__":
    main()
