#!/usr/bin/env python3
"""Generate Depth Anything 3 relative-depth pseudo labels for NAVSIM.

Each scene contributes its front camera frames at indices 3..11 (inclusive).
One spawned process is started per CUDA device; each process owns one model and
performs batched inference on its shard. Outputs are float32 ``.npy`` files.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import pickle
import queue
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_CONFIGS = REPO_ROOT / "navsim/planning/script/config/common/train_test_split"


def load_tasks(split: str, data_root: Path, sensor_root: Path, output_root: Path,
               start_frame: int, end_frame: int, camera: str,
               limit_scenes: int | None = None) -> list[dict[str, str]]:
    """Apply the repository's split config and match SceneLoader's scene slicing."""
    split_cfg = yaml.safe_load((SPLIT_CONFIGS / f"{split}.yaml").read_text())
    filter_name = split_cfg["defaults"][0]["scene_filter"]
    filter_cfg = yaml.safe_load((SPLIT_CONFIGS / "scene_filter" / f"{filter_name}.yaml").read_text())
    history = int(filter_cfg["num_history_frames"])
    future = int(filter_cfg["num_future_frames"])
    interval = int(filter_cfg.get("frame_interval", 1))
    allowed_logs = set(filter_cfg.get("log_names") or [])
    allowed_tokens = set(filter_cfg.get("tokens") or [])
    has_route = bool(filter_cfg.get("has_route", False))

    logs_dir = data_root / "navsim_logs" / split_cfg["data_split"]
    images_dir = sensor_root / "sensor_blobs" / split_cfg["data_split"]
    if not logs_dir.is_dir():
        raise FileNotFoundError(f"NAVSIM log directory not found: {logs_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"NAVSIM sensor directory not found: {images_dir}")

    tasks: list[dict[str, str]] = []
    num_frames = history + future
    seen_tokens: set[str] = set()
    scene_count = 0
    for log_path in sorted(logs_dir.glob("*.pkl")):
        log_name = log_path.stem
        if allowed_logs and log_name not in allowed_logs:
            continue
        with log_path.open("rb") as stream:
            frames = pickle.load(stream)
        for begin in range(0, len(frames), interval):
            scene_frames = frames[begin : begin + num_frames]
            if len(scene_frames) < num_frames:
                continue
            if has_route and not scene_frames[history - 1].get("roadblock_ids"):
                continue
            token = str(scene_frames[history - 1]["token"])
            if allowed_tokens and token not in allowed_tokens:
                continue
            if token in seen_tokens:
                continue
            seen_tokens.add(token)
            scene_count += 1
            if limit_scenes is not None and scene_count > limit_scenes:
                return tasks

            scene_out = output_root / split / log_name / token
            for frame_idx in range(start_frame, end_frame + 1):
                cams = scene_frames[frame_idx].get("cams", {})
                cam = cams.get(camera)
                if cam is None:
                    raise KeyError(f"{split}/{token} frame {frame_idx}: camera {camera} missing")
                image_path = images_dir / cam["data_path"]
                if not image_path.is_file():
                    raise FileNotFoundError(f"camera image missing: {image_path}")
                target = scene_out / f"frame_{frame_idx:02d}.npy"
                tasks.append({"image": str(image_path), "output": str(target), "split": split,
                              "scene_token": token, "log_name": log_name,
                              "frame_index": str(frame_idx)})
    return tasks


def _inference_worker(device_index: int, tasks: list[dict[str, str]], model_name: str,
                      batch_size: int, process_res: int, process_res_method: str,
                      overwrite: bool, error_queue: Any) -> None:
    """Load DA3 once per GPU, run batches, and persist depth as float32 arrays."""
    try:
        import torch
        from depth_anything_3.api import DepthAnything3

        torch.cuda.set_device(device_index)
        device = torch.device(f"cuda:{device_index}")
        model = DepthAnything3.from_pretrained(model_name).to(device=device).eval()
        for batch_start in range(0, len(tasks), batch_size):
            batch = tasks[batch_start : batch_start + batch_size]
            pending = [t for t in batch if overwrite or not Path(t["output"]).exists()]
            if not pending:
                continue
            prediction = model.inference(
                [t["image"] for t in pending],
                process_res=process_res,
                process_res_method=process_res_method,
            )
            depths = np.asarray(prediction.depth)
            if depths.ndim != 3 or depths.shape[0] != len(pending):
                raise RuntimeError(f"Unexpected prediction.depth shape: {depths.shape}")
            for item, depth in zip(pending, depths):
                depth = np.asarray(depth, dtype=np.float32)
                if not np.isfinite(depth).all():
                    raise ValueError(f"non-finite depth for {item['image']}")
                out_path = Path(item["output"])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = out_path.with_suffix(".npy.tmp")
                with tmp_path.open("wb") as stream:
                    np.save(stream, depth, allow_pickle=False)
                tmp_path.replace(out_path)
    except BaseException:
        error_queue.put((device_index, traceback.format_exc()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("navtrain", "navtest", "both"), default="both")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("OPENSCENE_DATA_ROOT", "dataset")))
    parser.add_argument("--sensor-root", type=Path, default=None,
                        help="Defaults to --data-root; supports dataset layouts with split folders below sensor_blobs/")
    parser.add_argument("--output-root", type=Path, default=Path(os.environ.get("OPENSCENE_DATA_ROOT", "dataset")) / "depth_labels_da3")
    parser.add_argument("--camera", default="CAM_F0")
    parser.add_argument("--start-frame", type=int, default=3, help="Inclusive, zero-based scene frame index")
    parser.add_argument("--end-frame", type=int, default=11, help="Inclusive, zero-based scene frame index")
    parser.add_argument("--devices", default="0,1,2,3", help="Comma-separated CUDA device indices, e.g. 0,1,2,3")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-GPU inference batch size")
    parser.add_argument("--model", default="/mnt/hdd/liyucheng/Depth-Anything-3-main/ckpts/DA3NESTED-GIANT-LARGE-1.1",
                        help="Local DA3 checkpoint; this nested model supports relative depth")
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--process-res-method", default="upper_bound_resize")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-scenes", type=int, default=None, help="Useful for a small end-to-end run")
    args = parser.parse_args()

    if args.start_frame < 0 or args.end_frame < args.start_frame:
        parser.error("frame indices must satisfy 0 <= start-frame <= end-frame")
    if args.batch_size < 1:
        parser.error("batch-size must be >= 1")
    devices = [int(value) for value in args.devices.split(",") if value.strip()]
    if not devices:
        parser.error("provide at least one CUDA device via --devices")
    sensor_root = args.sensor_root or args.data_root

    all_tasks: list[dict[str, str]] = []
    splits = ("navtrain", "navtest") if args.split == "both" else (args.split,)
    for split in splits:
        tasks = load_tasks(split, args.data_root, sensor_root, args.output_root,
                           args.start_frame, args.end_frame, args.camera, args.limit_scenes)
        print(f"{split}: enumerated {len(tasks)} images", flush=True)
        all_tasks.extend(tasks)
    if not all_tasks:
        print("No images found; check split filters and dataset roots.", file=sys.stderr)
        return 1

    # Skip already complete outputs when sharding, giving a safe resume path.
    if not args.overwrite:
        all_tasks = [t for t in all_tasks if not Path(t["output"]).is_file()]
    if not all_tasks:
        print("All outputs already exist; nothing to do.")
        return 0
    shards = [all_tasks[i::len(devices)] for i in range(len(devices))]
    print(f"Running {len(all_tasks)} images on CUDA devices {devices}; "
          f"batch size per device={args.batch_size}; output={args.output_root}", flush=True)

    ctx = mp.get_context("spawn")
    errors = ctx.Queue()
    workers = []
    for device, shard in zip(devices, shards):
        if not shard:
            continue
        process = ctx.Process(target=_inference_worker,
                              args=(device, shard, args.model, args.batch_size,
                                    args.process_res, args.process_res_method,
                                    args.overwrite, errors))
        process.start()
        workers.append(process)
    for process in workers:
        process.join()
    failed = [(p.pid, p.exitcode) for p in workers if p.exitcode != 0]
    error_messages = []
    while True:
        try:
            error_messages.append(errors.get_nowait())
        except queue.Empty:
            break
    if error_messages or failed:
        for device, message in error_messages:
            print(f"\n[worker cuda:{device} failed]\n{message}", file=sys.stderr)
        if failed:
            print(f"Worker processes failed: {failed}", file=sys.stderr)
        return 2

    print(f"Done. Wrote depth labels under {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
