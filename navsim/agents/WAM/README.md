# WAM model

WAMModel contains the model and losses. WAMAgent connects them to NAVSIM's
AbstractAgent training interface. Source files in this directory leave the
existing DrivoR agent untouched.

Joint training uses two independent copies of DrivoR's DINOv2-LoRA ImgEncoder.
The world encoder (`scene_encoder`) processes the observed history and supplies
depth and BEV features. The planning encoder (`planning_scene_encoder`) processes
only the latest frame for trajectory generation and scoring. Each has its own
LoRA weights, projection and scene queries. Both retain the configured DINO
freeze flags. This adds one image encoding pass per current frame.

The learnable
scene_embeds are input queries; the encoder outputs are the scene registers
predicted by the world model. Defaults: 4 cameras × 16 registers, 32 memory
registers, width 256, 8 steps at 0.5 seconds, and 64 planning candidates.

    from navsim.agents.WAM import WAMConfig, WAMModel, WAMLoss
    model = WAMModel(WAMConfig(num_candidates=4))
    criterion = WAMLoss(relative_depth=True)

Input conventions:
- current_images: [B,1,Ncam,3,Himage,Wimage]. The singleton temporal dimension denotes the current frame. WAMModel expects DrivoR-normalized float images; WAMAgent accepts uint8 cached images and normalizes them.
- history_actions: [B,H-1,5], required when H > 1.
- Each action: local_dx, local_dy, sin(local_dyaw), cos(local_dyaw), dt_seconds.
- history_registers: [B,H,Ncam*registers_per_camera,D], alternative to images.
  With registers alone, both image encoders are bypassed and planning uses
  detached current registers. Supply images to train the planning encoder.
- current_ego_status: [B,ego_dim] or [B,H,ego_dim].
- future_actions: [B,K,5], recorded actions for world supervision in either
  training stage.
- current_depth: [B,1,Hd,Wd], valid finite positive values for the observed frame.
- current_bev: [B,Hb,Wb], observed-frame integer BEV classes; -1 means unknown.
- future_depth: [B,K,1,Hd,Wd], valid finite positive values.
- future_bev: [B,K,Hb,Wb], integer classes; -1 means unknown.
- trajectory: [B,K,3], x,y,yaw in the current ego frame.
- depth_intrinsics: optional [B,K,3,3], scaled to depth-output pixel coordinates.
- current_depth_intrinsics: optional [B,3,3], scaled to depth-output pixel coordinates.

The first camera is the front camera. The NAVSIM builder uses only the current
frame, with camera order F0, B0, L0, R0 (H=1). WoTE-style BEV labels remain in
the *current* ego coordinate system at every future step. The default extent
is x=[0,32] m forward and y=[-32,32] m lateral at 0.25 m per pixel. The
BEV tensor is [128,256], with x on the first spatial axis and y on the
second. Classes are background, lane/intersection, walkway, centerline,
static object, vehicle, pedestrian and future ego box (indices 0..7).

Preheat the scene encoder and spatial heads on observed frames:

    output = model.forward_reconstruction(current_images, current_front_intrinsics)
    losses = criterion(output, {"depth": depth, "bev": bev})

Neither training stage uses future-image register targets. There is no
target encoder or latent matching loss. Predicted registers are recurrent
hidden states trained through the depth, BEV and planning objectives.
Cached history registers remain usable, but must be regenerated if the
online scene encoder changes.

First-stage world training uses the single recorded trajectory plus current- and future-frame depth/BEV labels. The current learned scene registers are decoded directly by the same spatial heads:

    observations = {
        "current_images": current_images,
        "history_actions": history_actions,
    }
    world = model.forward_world(
        observations, actual_actions,
        depth_intrinsics=future_front_intrinsics,
    )
    losses = criterion(world, {
        "current_depth": current_depth,
        "current_bev": current_bev,
        "current_depth_valid_mask": current_depth_mask,
        "future_depth": future_depth,
        "future_bev": future_bev,
        "depth_valid_mask": depth_mask,
        "bev_valid_mask": bev_mask,
        "frame_valid_mask": frame_mask,
    })

World outputs: registers [B,K,Ncam*registers_per_camera,D], memories
[B,K,memory_registers,D], depth [B,K,1,Hd,Wd] and BEV logits
[B,K,C,Hb,Wb]. Predicted registers are decoded at each step; memory is the
recurrent hidden state. The predictor reads the fixed observed T scene;
there is no target-register loss in either stage. The depth loss is SILog plus
a first-order log-depth gradient loss: ``SILog(lambda=0.85) + 0.5 * L_grad``.
Both terms honour the depth-valid masks; gradient pairs are used only when both
neighbouring pixels are valid. ``silog_lambda`` and ``depth_gradient_weight``
are configurable. The depth loss is scale-invariant by default for relative
pseudo-labels. For verified metric labels, use ``WAMLoss(relative_depth=False)``
to disable SILog's scale-invariant term.
Future depth uses per-step weights `(1, 1, 1, 1, 0.5, 0.2, 0.2, 0.1)`.
Each weight multiplies the complete depth loss for that step. The resulting
values are averaged over steps with valid supervision, then multiplied by
`depth_weight`.

Training defaults to `PRECISION=16-mixed`. Only the depth head's final
single-channel convolution, positive-depth transform, and depth loss use FP32;
the backbone and FPN retain mixed precision. Pixel-count conversions and dense
loss reductions must not use FP16, whose finite range is smaller than one
280x504 depth frame. Invalid labels are masked before logarithms. Non-finite
optimized losses or candidate trajectories raise an error with scenario tokens
instead of silently replacing them with zeros. These checks do not guarantee
finite outputs from arbitrary bad inputs or already-corrupted model weights.
Resume with `TRAIN_CKPT_PATH=/path/to/latest/last.ckpt PRECISION=16-mixed bash
scripts/training/run_wam_training.sh`, retaining the original batch size and
accumulation settings. Switching precision requires restarting the trainer;
editing the launcher does not change an already-running process.

Depth labels are not resized: WAM expects their native resolution to exactly
match ``depth_output_hw`` (the default is 280x504), preserving depth geometry
and valid-pixel boundaries.
Both world and joint outputs also provide ``current_reconstruction`` with the
observed scene registers and their depth [B,1,Hd,Wd] and BEV logits
[B,C,Hb,Wb]. When current labels are present, current depth and BEV use
``current_depth_weight`` and ``current_bev_weight`` (both default 2.0);
future depth and BEV use ``depth_weight`` and ``bev_weight`` (both default 1.0).

Depth defaults to a DINO-only feature pyramid: block features ``(3, 7, 11)``
from the observed front camera are projected to ``depth_fpn_dim=128`` and
fused from the semantic low-resolution decoder stage upward. The world
predictor's future scene tokens condition the base ``35x63`` grid, then the
decoder refines through ``70x126``, ``140x252``, and ``280x504``. These maps
are optional at runtime, so token-only callers retain a compatible fallback.
When ``bev_front_intrinsics`` ([B,3,3], in resized-image pixels) and
``bev_front_camera_to_ego`` ([B,4,4]) are supplied, the same front-camera
maps are projected at heights 0, 1 and 2 metres into each BEV FPN level before
fusion. Without both tensors, BEV decoding remains token-only.

Second-stage planning starts with num_candidates independently learned
candidate queries. They produce N complete initial trajectories [B,N,K,3].
Each candidate has its own copy of the observed memory. During refinement,
candidate actions condition its world rollout. Every future memory update
reads the fixed observed T scene register, the predicted successor, and the
action; the world predictor reads that same observed scene and updated memory
at every step.
The waypoint queries first read the T scene to produce the initial plan.
Each candidate also starts with its own copy of the learned trajectory
memory tokens. After each world step, these tokens attend to the detached
predicted scene tokens. The waypoint queries read the updated trajectory
memory and revise the complete trajectory. The next imagined action follows
that revision while already imagined waypoints stay committed within the
rollout. Each refinement round resets both memories and uses the latest
trajectory. After the last revision the scorer compares each final
trajectory with the fixed observed T scene registers and selects the
highest-scoring candidate. Scoring does not run another world rollout.

By default, `WAMAgent(stage="joint")` continues training the world model
from current reconstruction and the separate recorded-action future depth/BEV
branch. Initial planning and scoring share the adapted planning tokens.
Their losses update the planning encoder and leave the world encoder unchanged.
Candidate world steps run without autograd. Trajectory losses train the
memory updater across rollout steps and train the trajectory decoder.
Recorded-action world steps remain fully differentiable through the encoder,
action encoder, predictor, scene memory and spatial heads.

The optimizer has named `world` and `planning` parameter groups, each
including its own encoder. In joint
training, `world_model_lr_scale=0.1` sets the world learning rate to one tenth
of the planning learning rate, including batch scaling, warmup and cosine
decay. Stage `world` uses the full base learning rate and excludes planning
parameters. Stage one builds only the world encoder. When loading a stage-one
or legacy single-encoder checkpoint, WAMAgent copies the trained world encoder
weights into both encoders. A joint checkpoint with two encoders restores
their weights separately. The planning scene adapter is a LayerNorm/MLP residual adapter
with a zero-initialized output projection, bottleneck width 128 and residual
scale 0.01. The trajectory memory uses a residual cross-attention update
and the same token count as scene memory.

The launcher defaults to `FREEZE_WORLD_MODEL=false` and `WORLD_LR_SCALE=0.1`.
Hydra equivalents are `agent.config.freeze_world_model_in_joint=false` and
`agent.config.world_model_lr_scale=0.1`. Start a fresh joint training run with
`world_checkpoint_path` to load first-stage model weights. Existing optimizer
states from a run with a different parameter-group layout cannot be resumed;
transfer model weights instead.

For a fully frozen baseline, set `FREEZE_WORLD_MODEL=true` (or
`agent.config.freeze_world_model_in_joint=true`). World modules then remain in
evaluation mode and run without autograd; spatial losses are logged but
excluded from the optimized total. For direct model-only callers:

```python
model = WAMModel(WAMConfig())
model.set_world_model_frozen(True)
# Restore original per-parameter trainability before rebuilding the optimizer:
model.set_world_model_frozen(False)
```

When transferring legacy model weights, the loader checks all world weights
strictly, initializes the trajectory memory if absent, and skips the retired
memory adapter. Use `world_checkpoint_path` to start joint training from an
older checkpoint with a fresh optimizer.
With the world frozen, fixed observations and recorded actions preserve the
spatial predictions through planning updates. Candidate actions can still
change, so their imagined worlds need not match the recorded future.

    model.set_world_model_frozen(True)
    joint = model.forward_joint(
        observations, current_ego_status,
        future_actions=actual_actions,
        depth_intrinsics=future_front_intrinsics,
    )
    losses = criterion(joint, {
        "trajectory": actual_trajectory,
        "current_depth": current_depth,
        "current_bev": current_bev,
        "current_depth_valid_mask": current_depth_mask,
        "future_depth": future_depth,
        "future_bev": future_bev,
        # Optional: computed for these exact final candidates.
        "candidate_subscores": pdm_components,  # [B,N,7]
        "candidate_quality": quality,           # [B,N]
    })

Joint scoring is controlled by `agent.config.pdms_score` (default `true`).
Set it to `false` for imitation scoring: the final trajectory decoder queries
feed separate offset and scalar score heads. The closest final candidate to
`targets["trajectory"]` supplies the score classification label. Score gradients
reach the shared decoder queries; the discrete label is detached. This mode does
not initialize the online PDMS scorer or use PDMS labels. With the training
script, use `PDMS_SCORE=false scripts/training/run_wam_training.sh`.
Full training resumes must use the same score mode; model-weight transfer across
modes reinitializes the scoring head.

Joint outputs:
- candidate_trajectories: [B,N,K,3], all refined plans.
- candidate_score_logits: six criterion logits in PDMS mode; empty in imitation mode.
- candidate_scores: [B,N], composite PDMS log score or imitation ranking logit, larger is better.
- selected_index: [B], argmax of scores.
- trajectory: [B,K,3], selected candidate.
- planning_rounds[r].trajectory_intermediates: [B,N,K,K,3].
- world_supervision: one recorded-action branch, only when future_actions
  is provided. In joint training this branch supplies future depth/BEV
  supervision and is independent of the candidate planning rollouts.

The initial trajectory and every world-step revision form WAM's proposal
list. Its trajectory objective follows DrivoR: each proposal set receives
best-of-N full-state L1 imitation and full-trajectory inter-proposal
diversity, accumulated in order with `prev_weight` and `inter_weight`.
The final candidate is the last revision and is therefore not counted twice.
The default planning weights in `WAMConfig` match DrivoR's effective
configuration:
`trajectory_weight=1`, `inter_weight=0`, and `prev_weight=0`, so only the
final proposal set contributes trajectory imitation and diversity is disabled.
When all six candidate criterion labels are available, their BCE terms are
summed with equal weight (`score_component_weight=6`); WAM's depth/BEV terms
remain separate world-model supervision terms.
Observed multi-frame history is compressed during memory initialization, so
future memory updates always receive the current T register as `previous`.

In PDMS mode, as in DrivoR, the scorer
predicts six criteria independently: no-at-fault collision, drivable-area
compliance, TTC within bound, ego progress, driving-direction compliance,
and comfort. It combines sigmoid probabilities using config weights
noc=1, dac=1, ddc=0, ttc=5, ep=5, comfort=2. The composite matches DrivoR's
weighted log-score formula. The scorer reads the final candidate plan
through a trajectory embedding and cross-attends directly to the fixed
observed T scene registers. The final candidate trajectory is detached
for scoring. Score loss trains the scorer, planning scene adapter
and planning encoder.
It does not update the world predictor, memory register, trajectory queries
or trajectory heads. Trajectory losses still train the planning rollout.

Candidate score supervision accepts candidate_subscores as a named dict
of all six [B,N] criterion tensors or a DrivoR-format [B,N,7] tensor.
The tensor order is NOC, DAC, progress, TTC, comfort, DDC, unused aggregate.
The TTC target value 2 is ignored; NOC/DDC target 0.5 maps to 0, following
DrivoR's loss. The six heads use binary cross-entropy. With all six labels,
the composite score can rank candidates without an additional rank target.

Optional candidate_quality [B,N] adds cross-entropy ranking supervision
using its best candidate. Quality labels must be computed by an evaluator
for these exact final candidates in the current forward pass; scores
precomputed for other trajectories are invalid. If neither criterion
labels nor quality are available, the nearest-to-expert candidate becomes
a provisional rank target. That fallback trains imitation ranking rather
than collision or safety ranking. Endpoint diversity discourages identical
candidates.

Only world_supervision receives future depth and BEV losses. Normal joint
training uses the recorded actions for this branch. Candidate refinement
rollouts use predicted actions and trajectory losses. A closest-candidate
fallback exists only for model-only callers that provide a target trajectory
without recorded actions.
Score losses read the observed scene registers directly.
Neither branch reads future images or receives a register matching loss.
Selection by argmax is only used for the returned best trajectory;
training losses use all candidate tensors before selection.

Inference needs observed history and current ego status only:

    prediction = model(observations, current_ego_status)
    trajectory = prediction["trajectory"]
    scores = prediction["candidate_scores"]

The model does not require the old PDM metric cache. It exposes
candidate_quality so an external PDM evaluator can supply quality labels.

## Two-stage NAVSIM training

`WAMAgent` now creates `WAMFeatureBuilder` and `WAMTargetBuilder` by default.
The feature builder caches only the current four camera images as uint8 and
an 11-value ego status. The target builder derives the recorded trajectory
and actions, reads front-camera DA3 depth pseudo-labels, and rasterizes each
future frame's annotations into the fixed current-frame BEV map using WoTE's
eight classes. It places the ego box on the *recorded* trajectory.

The depth root defaults to `dataset/depth_labels_da3` in this repository.
Files are looked up as `{depth_root}/{depth_split}/{log_name}/{initial_token}/`
`frame_04.npy` through `frame_11.npy` for the standard 4-history-frame split.
`depth_split` defaults to `navtrain`; use `navtest` for that split. Missing
labels raise an error with the exact path. Depth is resized to the WAM output
size, and invalid pixels are masked. No future images are loaded.

The Hydra agent config is `agent=wam`. For stage one use `agent.stage=world`;
for stage two set `agent.stage=joint` and
`agent.world_checkpoint_path=/path/to/world/last.ckpt`. The same target
builder supplies depth and BEV losses in both stages. In stage two the target
trajectory is passed only in the training/validation forward for trajectory
imitation, while `future_actions` drives the recorded-action world rollout
used for future depth and BEV supervision. Ordinary inference has no access
to either target.
Ordinary `agent.forward(features)` uses observed images and ego status only.

For online standard PDMS scoring, set `agent.stage=joint`,
`agent.gpu_pdm_enabled=true`, and
`agent.gpu_pdm_context_root=/path/to/prepared_train_metric_cache_npz`.  Build
that directory once with:

```bash
python gpu-plan-scorer/tools/extract_navsim_cache.py \
  /path/to/exp/train_metric_cache \
  /path/to/prepared_train_metric_cache_npz \
  --workers 16
```

The exported NPZ stores the scorer-specific polygon subsets, simplified lane
geometry, bounding boxes, and edge tables.  Online scoring only loads those
arrays and transfers them to the GPU; it does not reconstruct polygons or
create Shapely/STRtree objects per batch.  A raw `train_metric_cache` remains
accepted as a migration fallback, but the prepared NPZ export is required for
the fast training path.  WAM's local
8-step candidates are converted to global 0.1-second 41-frame poses, scored
in one GPU batch with the standard CPU formula (the raw metric cache keeps 51
track frames for the 0.9-second TTC lookahead), and the highest-PDMS candidate
is returned when `gpu_pdm_use_for_selection=true`.  The resulting
`pdm_subscores` are also used as online candidate-score labels, so they are
computed for the exact refined candidates of the current forward pass.
Training logs additionally expose `train/diag_pdm_top1_true_pdm_rank`: the
1-based rank of the learned candidate scorer's top1 candidate when the same
candidates are sorted by true online PDMS (batch mean, where 1 is best).
The parity contract is perfect-tracking: CPU and GPU consume the same
41-frame pose states; it does not claim bitwise equivalence to a separate
`PDMSimulator` LQR/bicycle rollout.

Use a separate WAM cache directory and populate it with the NAVSIM dataset
caching script before setting `use_cache_without_dataset=true`. Each cached
sample contains `wam_feature.gz` and `wam_target.gz`. Alternatively,
set `use_cache_without_dataset=false` with a new `cache_path` to build it from
scenes. Existing DrivoR cache files do not contain the WAM builder entries.
`train_ckpt_path` resumes a Lightning run; `world_checkpoint_path` transfers
only model weights between stages. Stage two should use its own checkpoint
and output directory.
