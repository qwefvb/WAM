# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import pickle
import traceback
import uuid
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union
from dataclasses import asdict

import hydra
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch.distributed as dist
from hydra.utils import instantiate
from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.utils.multithreading.worker_utils import worker_map
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import PDMResults, SensorConfig, Trajectory
from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.planning.training.dataset import Dataset

class RolloutLightningModule(AgentLightningModule):
    def predict_step(self, batch, batch_idx):
        import torch
        features, targets, tokens = batch
        self.agent.eval()
        with torch.no_grad():
            out = self.agent.forward(features)
            selected = out["selected_index"]
            row = torch.arange(len(tokens), device=selected.device)
            initial = out["initial_candidates"][row, selected]
            intermediate = out["planning_rounds"][-1]["trajectory_intermediates"][row, selected]
            trajectories = torch.cat((initial[:, None], intermediate), dim=1).float().cpu().numpy()
            indices = selected.cpu().tolist()
        assert trajectories.shape[1:] == (9, 8, 3), trajectories.shape
        return {token: {"trajectories": trajectories[i], "selected_index": indices[i]}
                for i, token in enumerate(tokens)}

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score_gpu"

def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[pd.DataFrame]:
    """
    Helper function to run PDMS evaluation in.
    :param args: input arguments
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]
    model_trajectory = args[0]['model_trajectory']

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    # print(cfg)
    print("!!!!!!!!!!!!!!!!Path(cfg.metric_cache_path) ", Path(cfg.metric_cache_path))
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
    )

    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    pdm_results: List[Dict[str, Any]] = []
    for idx, (token) in enumerate(tokens_to_evaluate):
        logger.info(
            f"Processing scenario {idx + 1} / {len(tokens_to_evaluate)} in thread_id={thread_id}, node_id={node_id}"
        )
        for step in range(9):
            score_row = {"token": token, "step": step, "valid": True}
            try:
                item = model_trajectory[token]
                score_row["selected_index"] = item["selected_index"]
                metric_cache = metric_cache_loader.get_from_token(token)
                trajectory = Trajectory(item["trajectories"][step])
                result = pdm_score(metric_cache=metric_cache, model_trajectory=trajectory,
                                   future_sampling=simulator.proposal_sampling,
                                   simulator=simulator, scorer=scorer)
                score_row.update(asdict(result))
            except Exception as exc:
                logger.warning("Scoring failed: token=%s step=%s: %s", token, step, exc)
                score_row["valid"] = False
                score_row["error"] = repr(exc)
            pdm_results.append(score_row)

    return pdm_results

def dist_ready():
    return dist.is_available() and dist.is_initialized()

@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running PDMS evaluation.
    :param cfg: omegaconf dictionary
    """

    build_logger(cfg)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    dump_root = os.path.join(os.getenv('SUBSCORE_PATH'), "navsim1_pdm_scores", cfg.experiment_name)
    os.makedirs(dump_root, exist_ok=True)
    dump_path = os.path.join(dump_root, f"{timestamp}.pkl")
    print(f'Subscore/Trajectories saved to {dump_path}')
    # gpu inference
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()

    # Extract scenes based on scene-loader to know which tokens to distribute across workers
    scene_filter = instantiate(cfg.train_test_split.scene_filter)

    scene_loader_inference = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )
    dataset = Dataset(
        scene_loader=scene_loader_inference,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=None,
        force_cache_computation=False,
        append_token_to_batch=True,
    )
    dataloader = DataLoader(dataset, **cfg.dataloader.params, shuffle=False)
    trainer = pl.Trainer(**cfg.trainer.params)
    predictions = trainer.predict(
        RolloutLightningModule(agent=agent),
        dataloader,
        return_predictions=True
    )
    
    if dist_ready():
        dist.barrier()
    
    world_size = dist.get_world_size() if dist_ready() else 1
    all_predictions = [None for _ in range(world_size)]

    if dist_ready():
        dist.all_gather_object(all_predictions, predictions)
    else:
        all_predictions = [predictions]

    rank = dist.get_rank() if dist_ready() else 0
    if rank != 0:
        return None

    merged_predictions = {}
    for proc_prediction in all_predictions:
        for d in proc_prediction:
            merged_predictions.update(d)

    pickle.dump(merged_predictions, open(dump_path, 'wb'))

    data_points = [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": tokens_list,
            "model_trajectory": merged_predictions
        }
        for log_file, tokens_list in scene_loader_inference.get_tokens_list_per_log().items()
    ]

    worker = build_worker(cfg)
    score_rows: List[pd.DataFrame] = worker_map(worker, run_pdm_score, data_points)

    pdm_score_df = pd.DataFrame(score_rows)
    num_sucessful_scenarios = pdm_score_df["valid"].sum()
    num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    pdm_score_df.to_csv(save_path / "rollout_scores.csv", index=False)
    import json
    scene_tokens = set(scene_loader_inference.tokens)
    cache_tokens = set(MetricCacheLoader(Path(cfg.metric_cache_path)).tokens)
    coverage = {"scene_count": len(scene_tokens), "cache_intersection": len(scene_tokens & cache_tokens),
                "inference_count": len(merged_predictions), "score_rows": len(pdm_score_df),
                "missing_cache_tokens": sorted(scene_tokens - cache_tokens),
                "missing_inference_tokens": sorted(scene_tokens - set(merged_predictions))}
    (save_path / "coverage.json").write_text(json.dumps(coverage, indent=2))
    logger.info("Saved rollout scores to %s; coverage=%s", save_path, coverage)


if __name__ == "__main__":
    main()
