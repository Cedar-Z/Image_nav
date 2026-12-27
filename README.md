# Go2 3DGS Image-Goal Navigation

## Overview

This project implements image-goal navigation for a Unitree Go2 quadruped using a prebuilt **3D Gaussian Splatting (3DGS) map**. Given a goal photo of a single-floor indoor scene, the robot estimates its pose from live RGB-D observations and odometry, then combines global route planning with a learned local policy to reach the vicinity of the photo's capture location.

The project includes 3DGS rendering, visual localization, path planning, MuJoCo quadruped simulation, data collection, and local policy training. A prepared scene, example goal images, and pretrained policy weights are included.

## Installation

### Requirements

- Linux
- Python 3.10
- An NVIDIA GPU and drivers compatible with CUDA 12.8
- Tk and EGL for desktop simulation

Run the following commands from the project root. Keep the directory name `go2_gs_image_nav` so the launch scripts can import the Python package.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-repro.txt
bash scripts/setup.sh
```

Check the environment, map assets, and policy weights.

```bash
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli check
```

## Simulation

The `assets/` directory contains the 3DGS scene, localization reference data, Go2 simulation model, and pretrained policy weights. Launch the simulator from the bundled indoor starting pose.

```bash
bash scripts/run_go2_sim.sh
```

Both live simulation modes use the original `assets/gsnav/policy.pt` with
four RGB-D frames at 5 Hz. The default mode uses the original navigation.
`--improved` enables the association checks, visual relocalization, action
and braking checks, drift compensation, and conditional stopping.

Run the same route with the original and improved navigation.

```bash
bash scripts/run_go2_sim.sh --seed 15101 --case 3 --start
bash scripts/run_go2_sim.sh --improved --seed 15101 --case 3 --start
```

Add `--headless` to evaluate without a window. Headless improved runs have a
45-second simulation limit. The C and D checkpoints, results, and evaluation
scripts are retained in the [archived A/B-task study](#retrain-c-and-d-on-the-ab-tasks).
For live commands from those reports, replace `--improved 5hz` or
`--improved 10hz` with `--improved` to run the same rule with the original policy.

### Doorway comparison

The optional `--lookahead-m` flag sets the distance along the route to the
next visual subgoal for this run. The baseline remains 0.9 m. The flag accepts
0.3 to 1.4 m and enables the 45-second limit in headless mode. Version E uses
the original navigation with a 0.7 m lookahead. Version F applies the same
change to B. Both keep the original weights, stopping threshold and physics.

Run A, E, B and F on a tuning route where the change helped A. For a separate
test route, replace `--seed 309101 --case 0` with `--seed 285101 --case 5`.

```bash
bash scripts/run_go2_sim.sh --seed 309101 --case 0 --start
bash scripts/run_go2_sim.sh --seed 309101 --case 0 --lookahead-m 0.7 --start
bash scripts/run_go2_sim.sh --seed 309101 --case 0 --improved --start
bash scripts/run_go2_sim.sh --seed 309101 --case 0 --improved --lookahead-m 0.7 --start
```

A controller can report arrival after scraping an obstacle. Check `contact`
and `fallen` alongside the final distance. See [study commands](#reproduce-the-doorway-study)
for the full evaluation.

### Optional passage alignment

Use `--passage-align steer` on its own to test early alignment with the original
navigation stack. These commands use the same map, checkpoint and route:

```bash
bash scripts/run_go2_sim.sh --seed 440101 --case 6 --start
bash scripts/run_go2_sim.sh --passage-align steer --seed 440101 --case 6 --start
```

Run the improved navigation with and without early alignment on the same
development route. Both commands use the base 0.9 m lookahead.

```bash
bash scripts/run_go2_sim.sh --improved --seed 313101 --case 3 --start
bash scripts/run_go2_sim.sh --improved --passage-align steer --seed 313101 --case 3 --start
```

The [alignment experiment](experiments/passage.py) finds a straight interior
segment with low obstacle clearance on the planned route. It uses the tracked
pose to estimate lateral offset and heading relative to this segment. The
`steer` option adjusts the probability of each action according to both errors.
The experimental `aim` option instead changes the scoring target and path
weight locally. Both modes use the selected model and run standalone or with
`--improved`. When combined with `--improved`, the action guard checks the
reranked actions. The ground-truth pose and doorway coordinates are used for
evaluation only.

### Aligned-forward action

`--aligned-forward` checks whether the heading to the current route guide is
within a tolerance before handing actions to the action guard. If it is, the
already cached straight-drive action is tested with the same map, measured
motion and positioning-age checks. When that check passes, the straight action
is used for that decision instead of the proposed turn; the next decision is
checked again. When the check fails, or the proposed action is already straight,
the ordinary selection path is unchanged. Arrival and stopping decisions still
run first, and the two-second straight fallback after all candidates are rejected
is not reused.

`--improved` now enables this check at **15 degrees** by default. Use
`--aligned-forward DEG` to override the tolerance; it also enables `--improved`.
`--aligned-forward` without a number uses 15 degrees, and `--no-aligned-forward`
disables the check while retaining the other improved rules. The original
navigation mode (without `--improved`) never uses it. Accepted explicit angles
are strictly between 0 and 90 degrees. For example, on the hand-picked CaoXi 501
goal used for the first-turn study:

```bash
bash scripts/run_go2_sim.sh --improved --config runs/new_map/caoxi501.json \
  --passage-align steer --exit-fix pair --verify-goal --case 0 --start

# Recheck the same improved stack without this gate.
bash scripts/run_go2_sim.sh --improved --config runs/new_map/caoxi501.json \
  --passage-align steer --exit-fix pair --verify-goal --case 0 --start \
  --no-aligned-forward

# Compare another angle.
bash scripts/run_go2_sim.sh --improved --config runs/new_map/caoxi501.json \
  --passage-align steer --exit-fix pair --verify-goal --case 0 --start \
  --aligned-forward 10
```

The aligned-forward study in the local `runs/new_map/aligned-forward-study`
archive keeps the disabled baseline, angle sweep, traces and regression
results. Experiment artifacts under `runs/` are not tracked. Those runs used
the switch while it was still off by default, so the archived baseline commands
now pass `--no-aligned-forward` explicitly.

### Multi-frame visual reacquisition

`--visual-reacquire` is an opt-in recovery mode for the improved navigation
stack. It leaves the ordinary visual-update gate unchanged. When two consecutive
high-quality pose estimates are rejected by the filter but agree with each other
after odometry compensation, the robot stops and gathers static confirmations.
After three agreeing fixes, or four when the correction exceeds 0.8 m, it
reanchors to the consensus pose with covariance from the observed spread,
replans and resumes. The recovery can happen repeatedly in one trial. Normal
visual acceptance releases the hold, and a conflicting fix restarts the
confirmation count.

The switch is off by default and implies `--improved`; `--no-aligned-forward` can
be combined with it to test recovery independently of the aligned-forward gate.

```bash
bash scripts/run_go2_sim.sh --improved --visual-reacquire \
  --config runs/new_map/corridor11.json --passage-align steer \
  --exit-fix pair --verify-goal --case 0 --start
```

`--visual-reacquire-fast` is the non-stopping variant. When two agreeing rejected
fixes imply a correction within 0.8 m and 0.4 rad, it reanchors immediately and
continues without a hold. A larger shift, a failed map/topology check, or a
conflicting confirmation falls back to the stopped multi-frame procedure above.
Normal visual updates are always attempted first, so the ordinary gate is
unchanged. Both modes require at least 30 inliers and at most 1.6 px median
reprojection error for a candidate rejected fix, except that fast mode defaults
to 24 inliers after the corridor threshold sweep. Override either with
`--reacquire-min-inliers` and `--reacquire-max-reprojection-px`.

```bash
bash scripts/run_go2_sim.sh --improved --visual-reacquire-fast \
  --config runs/new_map/corridor11.json --passage-align steer \
  --exit-fix pair --verify-goal --case 0 --start
```

The corridor verification archive in `runs/new_map/corridor-wall-diagnosis`
records the ablation without these switches, both stop and no-stop recovery
trials, and the inlier-threshold sweep. It remains local because `runs/` is
excluded from version control.

### Optional post-passage RGB-D check

Use `--exit-fix pair` to start checking on approach or `--exit-fix settle`
to wait for a short stop first. Each option enables improved navigation and
defaults to the `steer` passage rule.

The [post-passage check](experiments/exit_fix.py) uses the estimated pose and
the route to infer passage progress. It renders nearby 3DGS views and compares
them with measured depth and color. Two estimates must agree after odometry
compensation. The module discards inconsistent fits and retains the existing
action checks. After a trusted correction it briefly aims for an internal
brake distance of 0.19 m. The independent arrival evaluation stays at 0.22 m.
The console prints the estimated distance before and after each check.

Replay an example with and without the selected post-passage check.

```bash
bash scripts/run_go2_sim.sh --improved --passage-align steer --seed 15101 --case 0 --start
bash scripts/run_go2_sim.sh --improved --exit-fix pair --seed 15101 --case 0 --start
```

The optional `--verify-goal` flag performs an additional search for an ambiguous
goal photo **before** departure. It tries nearby positions and headings when both
position uncertainty and photo residual are high, and keeps the original
match if a distinct, much better match is unavailable. This costs extra startup
time for affected photos. It was developed after inspecting one failure and
is separate from the independent post-passage evaluation.

```bash
bash scripts/run_go2_sim.sh --improved --exit-fix pair --verify-goal --seed 586101 --case 4 --start
```

### Window controls

Open a goal image or click a traversable location on the map, then click **Start / Resume**. The window shows the goal photo, live RGB, current subgoal image, and navigation trajectory. You can pause or reset from the window or exit with Ctrl+C in the terminal.

The simulator renders RGB-D from the Go2 camera pose using the recorded D435i calibration. Its sensor model adds motion blur during turns, exposure variation, structured depth dropout, and accumulated odometry drift.

The window shows accepted visual updates, failed image matches, and rejected pose corrections. During tracking, the pose estimate continues to use odometry when a match fails or a correction is rejected. The window shows the remaining distance from both the tracker estimate and the MuJoCo pose. The navigation controller uses the tracker estimate.

- **`--goal`** loads a supplied photo such as `assets/examples/humanoid/goal.png`.
- **`--start`** starts navigation automatically with a supplied or sampled goal.
- **`--headless`** runs the same simulation loop in the terminal.

## Navigation Pipeline

The navigation stack combines visual localization, global route planning, and learned local control.

```mermaid
flowchart TD
    Photo["Goal photo"] --> Pose["Visual localization and pose fusion"]
    Map["Prebuilt 3DGS map"] --> Pose
    Map --> Grid["Traversability grid"]
    RGBD["Live RGB-D"] --> Pose
    Odom["Odometry"] --> Pose
    Pose --> Route["Global route planning"]
    Grid --> Route
    Route --> Subgoal["Local subgoal selection"]
    Subgoal --> Render["3DGS subgoal image rendering"]
    Map --> Render
    Render -->|"Subgoal RGB"| Policy["Local navigation policy"]
    RGBD -->|"4 frames at 5 Hz or 7 at 10 Hz"| Policy
    Policy -->|"Candidate action scores"| Action["Action selection"]
    Route --> Action
    Action -->|"Forward and yaw velocity"| Go2["Go2 motion control in MuJoCo"]
    Go2 --> Sensors["Simulated sensors"]
    Map --> Sensors
    Sensors --> RGBD
    Sensors --> Odom
```

| Module | Implementation | Responsibility |
| --- | --- | --- |
| Map and rendering | [map.py](map.py), [rendering.py](rendering.py) | Load the 3DGS map and render RGB-D from a camera pose. |
| Visual localization | [localization.py](localization.py), [gsnav/atlas.py](gsnav/atlas.py), [navigator.py](navigator.py) | Match reference images, estimate camera poses, and fuse visual estimates with odometry. |
| Global planning | [navigation_map.py](navigation_map.py), [visual_route.py](visual_route.py) | Build the traversability grid and plan routes with clearance constraints. |
| Subgoal generation | [gsnav/guide.py](gsnav/guide.py) | Select and update a nearby subgoal along the route. |
| Local policy | [gsnav/model.py](gsnav/model.py) | Process RGB-D history and a subgoal image to predict candidate actions and a short path. |
| Action selection | [gsnav/navigator.py](gsnav/navigator.py) | Rank policy actions using route guidance and turn continuity. |
| Simulated observations | [gsnav/sim_sensors.py](gsnav/sim_sensors.py) | Apply RGB-D disturbances and accumulate odometry error from simulated motion. |
| Simulation | [gsnav/live_sim.py](gsnav/live_sim.py), [gsnav/quadruped.py](gsnav/quadruped.py) | Run the navigation loop and execute velocity commands with the articulated Go2 model. |

The root-level `navigator.py` provides goal localization and pose fusion. `gsnav/navigator.py` connects those estimates to route planning, subgoal rendering, policy inference, and action selection.

### Local Navigation Policy

`TemporalPolicy` takes four RGB-D frames spanning 0.6 seconds and the current subgoal RGB image. Images are resized to 96 × 72 before inference. The policy outputs candidate action probabilities, five short-horizon waypoints in the robot body frame, and a local distance prediction.

During simulation, the action selector combines the predicted probabilities with route progress and turn continuity. It returns forward velocity `vx` in m/s and yaw rate `wz` in rad/s. MuJoCo simulates physical contact with the scene. A leg can brush an obstacle and the control loop continues. A fall ends the run. The waypoint and distance predictions provide auxiliary training signals.

The simulation entry points are `Session.begin()`, which localizes the selected goal and the robot's starting pose and builds a route, and `Session.tick()`, which captures observations, updates the pose, runs the local policy, and advances the simulation. `Session.capture()` passes simulated RGB-D and odometry to the navigator. The desktop UI and headless mode share this loop. [Simulation loop](gsnav/live_sim.py) · [Desktop UI](gsnav/live_view.py)

## Configuration and Maps

The default configuration is [config/baseline.json](config/baseline.json).

| Configuration keys | Purpose |
| --- | --- |
| `map`, `prepared`, `camera` | 3DGS PLY path, map axes and metric scale, cache directory, and camera calibration. |
| `navigation_map` | Grid resolution, obstacle extraction, and body clearance. |
| `local_policy` | Subgoal lookahead and refresh distances, and stopping radius. |
| `rates`, `robot` | Control and observation rates and robot velocity limits. |
| `gsnav` | Localization, model, action selection, data collection, and training settings. |

```text
assets/
├── scan/               # Source 3DGS PLY
├── test2_corridor/     # Traversability grid and localization data
├── go2_sim/            # Go2 simulation model and locomotion assets
├── examples/           # Example goal images and camera intrinsics
└── gsnav/              # Navigation weights and expert demonstrations
```

The prepared scene stores the 2D traversability grid in `navigation.npz`, localization reference views and features in `views/`, and candidate views for render comparison in `gaussian_atlas.npz`.

To use a different map, create a scene configuration with the `configure` subcommand and build the scene cache with `prepare --config <config-file>`. The scene axes, metric scale, and camera calibration must match the prepared cache. [Scene configuration](gsnav/configure.py) · [Map preparation](prepare.py) · [Gaussian view cache](gsnav/atlas.py)

## Training

The simulator uses the temporal policy produced by supervised imitation learning on the bundled Go2 MuJoCo demonstrations.

1. **Expert demonstrations.** Go2 moves in MuJoCo while the collector renders RGB-D at its camera poses. The expert produces action distributions and short path labels in the robot body frame. The bundled demonstrations include separate training and validation splits.
2. **Policy training.** Train the temporal network from scratch on four RGB-D frames and a subgoal image. The objective combines action imitation, waypoint and distance supervision, and consistency across subgoal views rendered from the 3DGS scene.
3. **Policy publishing.** Train for 500 steps and publish the checkpoint with the lowest validation loss to `assets/gsnav/policy.pt`.

| File | Responsibility |
| --- | --- |
| [gsnav/collect.py](gsnav/collect.py) | Collect RGB-D observations and trajectories and assemble training labels. |
| [gsnav/expert.py](gsnav/expert.py) | Generate expert action labels from the map and subgoal. |
| [gsnav/train.py](gsnav/train.py) | Assemble observation histories and train the local policy. |
| [gsnav/pipeline.py](gsnav/pipeline.py) | Run the course training recipe and publish the simulator's policy. |

Episodes are stored in `episode_*.npz` files. The dataset manifest, `manifest.json`, lists the episodes and records the camera calibration for the dataset. `goal_index` associates each frame with its subgoal image. `action_distribution` and `waypoints` provide the action and path targets.

### Retrain C and D on the A/B tasks

This section preserves the historical experiment. The evaluation scripts load
the archived checkpoints directly from `runs/ab-task-study/models/`.
The earlier frame-rate study is retained separately in `runs/frame-rate-study/`.

Keep the original A/B policy and manifests in place. Run these commands from
the Linux project root to train both profiles and run the four-way comparison.

```bash
MUJOCO_GL=disable bash scripts/python.sh -u experiments/frame_rate/run.py --ab-tasks --output runs/ab-task-study --stage collect-train
MUJOCO_GL=disable bash scripts/python.sh -u experiments/compare.py
```

1. The training driver checks the bundled policy's dataset fingerprints. It reads
   all 36 training and 8 validation tasks from the original manifests in
   `assets/gsnav/training/`, preserving order, exact start and goal positions,
   headings and task IDs. The older `runs/frame-rate-study` sampled routes again
   from the seeds and used different tasks. Its artifacts remain separate.
2. The current expert collects demonstrations at each rate on those same tasks.
   Trajectories, frame counts and action labels can differ across rates and from
   the historical demonstrations. Each rate uses three training seeds (71, 72, 73),
   500 optimizer steps per seed and a batch size of 64. The lowest validation
   loss selects each checkpoint. The primary historical comparison uses seed 71 for both C and D.
3. The comparison runs all four versions on 12 held-out routes. It checks the
   selected policies and their training and validation manifests before use.
   `runs/ab-task-comparison/paired.jsonl` contains 48 runs with contacts, falls,
   stopping errors, events and trajectories. A clean success requires the controller
   to reach the goal within 45 simulated seconds, with actual error at most 22 cm,
   no contact and no fall.

Compare A with B to isolate the navigation changes. B versus C measures the
effect of recollecting demonstrations and retraining at 5 Hz. C versus D compares
two sampling rates at the same history duration, including differences in the
demonstrations and frame counts.

For an additional check with the improved navigation logic, run C and D again
with seeds 72 and 73. Each command writes 24 runs to its own `seed-72/` or
`seed-73/` subdirectory of `runs/ab-task-comparison/`. Together with the C/D
rows from the primary comparison, these give 36 route-and-seed pairs. A and B
keep their original weights and are evaluated only once per route.

```bash
MUJOCO_GL=disable bash scripts/python.sh -u experiments/compare.py --training-seed 72
MUJOCO_GL=disable bash scripts/python.sh -u experiments/compare.py --training-seed 73
```

To run the separate sensor-rate experiment with the original navigation logic
across all three training seeds, use the following command. Its 72 runs are
written to `runs/ab-task-study/trials.jsonl`.

```bash
MUJOCO_GL=disable bash scripts/python.sh -u experiments/frame_rate/run.py --ab-tasks --output runs/ab-task-study --stage evaluate
```

### Reproduce the doorway study

First complete the [A/B-task training and primary comparison](#retrain-c-and-d-on-the-ab-tasks).
Run from the Linux project root. All results stay under `runs/door-study/`.
Completed runs can be resumed. Keep the same source files, scene and checkpoints
between stages.

```bash
(
  set -e
  export MUJOCO_GL=disable
  bash scripts/python.sh experiments/door_study.py prepare
  bash scripts/python.sh experiments/door_study.py screen 0 1 2 3
  python3 experiments/door_plan.py paired
  bash scripts/python.sh experiments/door_study.py paired 0 1 2 3
  python3 experiments/door_plan.py mix
  bash scripts/python.sh experiments/door_study.py mix 0 1 2 3
  python3 experiments/door_plan.py confirm
  bash scripts/python.sh experiments/door_study.py confirm 4 5 6 7 8 9
  bash scripts/python.sh experiments/door_study.py regression {10..21}
  bash scripts/python.sh experiments/door_study.py check 10
  python3 -B experiments/door_summary.py
)
```

Four tuning routes determine the setting using only the bundled model and
original rules. The same single-parameter sweep with the two retrained policies
is reported separately. Six more routes test both directions through the same
opening. A clean crossing requires the robot centre to cross the gate and move
at least 0.45 m beyond it without contact or a fall. A clean arrival additionally
requires a successful stop within 0.22 m, with no contact or fall over the
whole run and a 45-second time limit. A failed start counts in the denominator.

The 12 previous routes check for regressions. The comparison reuses the 48
original A–D records and replays all four versions on one route as a consistency
check. The export excludes these four duplicates. Inspect `trials.csv` for
individual outcomes, `summary.json` for totals and `selection.json` for the
ranking of settings. Planning-margin trials change only the navigator's grid.

### Reproduce the passage alignment study

Complete the doorway study first. Its six confirmation routes become the
development set for this follow-up. The selection script ranks two approaches
using only those six routes and three profiles. The next six routes are new
and cover both directions of the same opening. The last two commands evaluate
the selected rule on the earlier twelve routes and compare against the saved
B, C and D controls. Outputs are in `runs/passage-study/`.

```bash
(
  set -e
  export MUJOCO_GL=disable
  bash scripts/python.sh experiments/passage_study.py prepare
  bash scripts/python.sh experiments/passage_study.py dev {0..5}
  python3 -B experiments/passage_summary.py
  bash scripts/python.sh experiments/passage_study.py base {6..11}
  bash scripts/python.sh experiments/passage_study.py test {6..11}
  python3 -B experiments/passage_summary.py --export
  bash scripts/python.sh experiments/passage_regression.py {0..11}
  bash scripts/python.sh experiments/passage_regression.py
)
```

### Reproduce the post-passage study

Complete the passage alignment study including the regression runs first.
This follow-up uses 5 known routes to choose the check, 5 previously successful
routes to assess regressions, and 6 additional near-exit routes for a separate
paired evaluation. All comparisons keep the same weights, action guard, time
limit, 0.9 m lookahead, and passage steering. The output directory is
`runs/exit-study/`. Changes to the runner or the selected algorithm invalidate
cached results. Keep previous results separate if changing the experiment.

```bash
(
  set -e
  export MUJOCO_GL=disable
  bash scripts/python.sh experiments/exit_study.py prepare
  bash scripts/python.sh experiments/exit_study.py base {10..15}
  bash scripts/python.sh experiments/exit_study.py dev {0..4}
  python3 -B experiments/exit_summary.py
  bash scripts/python.sh experiments/exit_study.py retain {5..9}
  bash scripts/python.sh experiments/exit_study.py test {10..15}
  python3 -B experiments/exit_summary.py --export
  # Optional separate diagnostic on the known photo mismatch
  bash scripts/python.sh experiments/exit_goal_trial.py
)
```

### Reproduce the adaptive passage study

The live commands below compare the fixed, lookahead-only and combined methods
with the original policy. The study scripts farther below use the archived C
and D checkpoints and the completed post-passage study.

```bash
bash scripts/run_go2_sim.sh --improved --exit-fix pair --seed 613101 --case 5 --start
bash scripts/run_go2_sim.sh --improved --adaptive-near 0.7 --seed 613101 --case 5 --start
bash scripts/run_go2_sim.sh --improved --adaptive-near 0.7 --adaptive-brake --seed 613101 --case 5 --start
```

Both experimental flags are opt-in. The near setting includes passage
steering and paired exit verification. It switches the visual subgoal from
0.9 m to 0.7 or 0.5 m within the passage steering zone, refreshing the
subgoal at each transition. After a verified pose update, the optional
brake adjustment uses the larger of the two RGB-D fit scores to interpolate
from 19 cm at or below 0.02 to 16 cm at or above 0.05. This is a heuristic
quality measure. The scoring threshold stays at 22 cm. The optional goal
photo retry is disabled throughout the study.

```bash
(
  set -e
  export MUJOCO_GL=disable
  for stage in prepare dev select fixed test; do
    bash scripts/python.sh experiments/adaptive_study.py "$stage"
  done
  python3 -B experiments/adaptive_summary.py
)
```

Six development routes reuse 12 original fixed runs and compare two near
settings with adaptive braking. Ties favor 0.7 m. The selected distance is
then evaluated with and without adaptive braking against fresh fixed runs
on eight unseen routes through the same opening and two open routes.
See `runs/adaptive-study/selection.json`, `trials.csv` and `summary.csv`.
Keep the three groups separate. C and D also differ in frame count and
training demonstrations, so their difference cannot isolate sensor rate.

### Reproduce the terminal pose reliability study

The optional `--pose-check audit` checks the original local RGB-D candidate
against native-resolution depth. `--pose-check refine` also tries a fresh
planar fit from odometry before applying the checks. Both options imply
paired exit localization and steer alignment. The live commands below run one
development route with the original policy.

```bash
bash scripts/run_go2_sim.sh --improved --exit-fix pair --seed 613101 --case 5 --start
bash scripts/run_go2_sim.sh --improved --pose-check audit --seed 613101 --case 5 --start
bash scripts/run_go2_sim.sh --improved --pose-check refine --seed 613101 --case 5 --start
```

Complete the adaptive passage study first. Starting with its original weights,
rerun 6 known routes with fixed lookahead and 3 of those again with adaptive
settings. All 18 development controls must reproduce the earlier trajectories.
Keep the 8 new routes separate. Each is tested with both models and fixed
lookahead. Evaluation logs actual pose before and after each correction,
including cases where the original correction was withheld.

```bash
(
  set -e
  export MUJOCO_GL=disable
  bash scripts/python.sh experiments/reliability_study.py prepare
  bash scripts/python.sh experiments/reliability_study.py base
  bash scripts/python.sh experiments/reliability_study.py dev
  python3 -B experiments/reliability_summary.py
  bash scripts/python.sh experiments/reliability_study.py test
  python3 -B experiments/reliability_summary.py --export
  bash scripts/python.sh experiments/reliability_extra.py
  python3 -B experiments/reliability_compare.py
  bash scripts/python.sh experiments/reliability_projection.py
)
```

In `runs/reliability-study/`, the primary series has 86 trials. The files
`all_trials.csv`, `all_summary.csv` and `all_corrections.csv` include the
supplementary 16 runs for the other method. The supplementary comparison
does not change `selection.json`. Compare position errors at the same time
as each accepted update. Event counts differ across runs, so also compare
arrival outcomes, timeouts and how many runs had any update. The 45-second
simulation limit excludes processing time. Depth noise scaling follows the
field sensor simulator in this project. The offline `projections.csv`
lists only projected goals that the recorded ranges identify uniquely.

### Stopping near the camera that took the goal photo

Keep the navigable projection for path planning. At a proposed stop, check
the estimated camera position from the goal image against the tracked XY.
When the two goals coincide the controller keeps its original behavior.
The live example uses the original policy.

```bash
bash scripts/run_go2_sim.sh --improved --photo-stop nominal --seed 971101 --case 1 --start
```

Replace `--photo-stop nominal` with `--pose-check refine` for the baseline.
Photo modes use the same passage alignment, paired exit checks and pose
refinement. The primary method `check` requires an estimated distance of
at most 19 cm. The development alternative `aim` also changes the ranking
of candidate actions on a retry. The supplementary method `nominal` uses
22 cm. All three require the projected point within 35 cm for that stop
and keep the existing action safety checks. The score always requires
arrival within 22 cm of the actual photo location without contact or a
fall. The simulator reports the estimated photo distance in photo modes.

After preparing the models and retaining the previous study files through
the reliability study above, run from the project root in WSL.

```bash
(
  set -e
  export MUJOCO_GL=disable
  bash scripts/python.sh experiments/photo_study.py prepare
  bash scripts/python.sh experiments/photo_study.py base
  bash scripts/python.sh experiments/photo_study.py dev
  python3 -B experiments/photo_summary.py
  bash scripts/python.sh experiments/photo_study.py test
  python3 -B experiments/photo_summary.py --export
  bash scripts/python.sh -m go2_gs_image_nav.experiments.photo_radius
  python3 -B experiments/photo_compare.py
)
```

In `runs/photo-study/`, `trials.csv` and `summary.csv` cover 70 trials.
`all_trials.csv` and `all_summary.csv` include 30 additional trials at
22 cm. The supplementary comparison does not change the primary selection.
Keep development routes, projected test routes and zero-offset controls
separate. Count association failures in the total and report results for
started trials separately. Use `plan_cm` and `photo_cm` for estimates
and `actual_cm` for the measured final distance.

### Recovering rejected goal photos

```bash
cd ~/go2_gs_image_nav
bash scripts/run_go2_sim.sh --improved --photo-stop nominal --recover-goal --seed 1030101 --case 7 --start
```

Remove `--recover-goal` to run the previous controller. The new option
keeps accepted goal matches. For rejected RGB photos it interleaves raw
color and normalized atlas retrieval, searches translation and heading,
then verifies the full-resolution image detail and margin to competing
locations. The extra search can add seconds before the robot starts.
The separate `--verify-goal` option reviews uncertain accepted images.
Choose one option per run. Neither changes the initial RGB-D frame matcher.

The optional `--recover-goal edge` adds a second retry when the first
search returns no valid fit. It requires a precomputed atlas for the
current scene. Build it once in WSL if `runs/goal-study/edge.npz` is absent.

```bash
bash scripts/python.sh -m go2_gs_image_nav.experiments.goal_edge
bash scripts/run_go2_sim.sh --improved --photo-stop nominal --recover-goal edge --seed 1271101 --case 7 --start
```

To reproduce the study, retain the previous photo study and its inputs,
including the A/B-task profiles. Run these from the project root.

```bash
(
  set -e
  export MUJOCO_GL=disable
  bash scripts/python.sh experiments/goal_study.py prepare
  bash scripts/python.sh experiments/goal_study.py run
  python3 -B experiments/goal_summary.py
  bash scripts/python.sh experiments/goal_images.py --audit
  if [ ! -f runs/goal-study/edge.npz ]; then
    bash scripts/python.sh -m go2_gs_image_nav.experiments.goal_edge
  fi
  bash scripts/python.sh experiments/goal_extra.py
  bash scripts/python.sh experiments/goal_images.py --edge
  python3 -B experiments/goal_summary.py
)
```

In `runs/goal-study/`, `trials.csv` and `summary.csv` cover 64 simulations
across 16 distinct photos. The same photo is used at both frequencies.
The target error check is 10 cm and the final arrival threshold is 22 cm.
`extra_trials.csv` covers only the four supplementary boundary trials.
The edge search was developed after inspecting the primary results.

### Initial RGB-D pose and contact at reset

The optional simulator modes below use the boundary atlas from the goal
study above. Run this example in WSL with the original policy.

```bash
cd ~/go2_gs_image_nav
bash scripts/run_go2_sim.sh --improved --recover-goal edge --photo-stop nominal --confirm-start --seed 1703101 --case 6 --start
```

Omit the startup flag to use the previous controller. Choose one of these
options when calling the shell launcher.

* `--safe-start` tests nearby headings if the 0.6 s settling period
  encountered an obstacle. It retries rejected initial RGB-D matches
  with the dense atlas and native depth verification.
* `--checked-start` also checks the padded footprint over 10 cm of
  forward motion during spawn selection. If no such heading is available
  it falls back to the standing check. A sparse view can trigger another
  heading change at reset. Initial poses are checked against sensor depth.
* `--confirm-start` adds a final color and depth check for a previously
  accepted pose when depth verification and a second search failed to
  produce a substitute. Sparse depth and ambiguous candidates still fail.

These settings change the simulated spawn heading only before the run.
Requested XY is fixed. Actual settled XY may vary with the stance. The
controller never receives the simulated ground-truth pose as a localization
measurement. Initial contact and contacts during subsequent steps are
recorded separately. The collision map, action checks and scoring stay
unchanged. An accepted initial pose alone does not imply successful motion.

```bash
(
  set -e
  export MUJOCO_GL=disable
  bash scripts/python.sh experiments/start_study.py prepare
  bash scripts/python.sh experiments/start_study.py run
  python3 -B experiments/start_summary.py
  bash scripts/python.sh experiments/start_clearance.py
  bash scripts/python.sh experiments/start_checked_trial.py
  bash scripts/python.sh experiments/start_final.py
  python3 -B experiments/start_summary.py --extra
)
```

Under `runs/start-study/`, the primary CSVs cover 48 trials and
`all_trials.csv` and `all_summary.csv` include 58 supplementary trials.
The walking-space comparison covers only the five originally contacting
spawns. The checked and confirmed arms cover all twelve tasks. Cases were
selected to stress startup, including four new initial-contact cases.
The supplementary methods were developed after reviewing earlier results.

### Original course training

Run the course recipe from the project root. It reads expert demonstrations from `assets/gsnav/training/`.

```bash
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli train
```

After training finishes, the command replaces `assets/gsnav/policy.pt`. Restart the simulator to load the trained policy.
