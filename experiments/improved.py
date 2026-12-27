"""Run the paired-study navigation stack in a single desktop or headless session."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "runs/ab-task-study"
TRAINING_SEED = 71
BUNDLED_SHA256 = "9fa499b0805227af95247a54d8138a0272d6393ec54b57b526e364b771829612"
# Four independent straight-line calibration runs, fresh-forward-scale-calibration.json.
FORWARD_SCALE = 1.163638831142418


def _manifest(path, expected_sha256):
    # Git may check out the bundled JSON with CRLF on Windows.
    data = path.read_bytes()
    if (sha256(data).hexdigest() != expected_sha256
            and sha256(data.replace(b"\r\n", b"\n")).hexdigest() != expected_sha256):
        raise ValueError(f"Dataset manifest changed: {path}")
    return json.loads(data)


def _verified_checkpoint(hz, frames, training_seed=TRAINING_SEED):
    """Bind the model to the actual demonstrations and both original task lists."""
    arm = f"{hz}hz-{frames}frames"
    seed = str(training_seed)
    checkpoint = STUDY / "models" / arm / seed / "policy.pt"
    protocol = json.loads((STUDY / "protocol.json").read_text())
    collection = json.loads((STUDY / "collection_summary.json").read_text())[arm]
    model = json.loads((STUDY / "models_summary.json").read_text())[arm][seed]
    rates = protocol["arms"][arm]
    if (protocol["original_policy_sha256"] != BUNDLED_SHA256
            or rates["sensor_hz"] != hz or rates["context_frames"] != frames
            or training_seed not in protocol["training_seeds"]
            or sha256(checkpoint.read_bytes()).hexdigest() != model["sha256"]):
        raise ValueError(f"Checkpoint does not match the selected profile: {checkpoint}")
    for split, key in (("train", "data_fingerprint"), ("validation", "validation_fingerprint")):
        spec = protocol["datasets"][split]
        original = _manifest(ROOT / "assets/gsnav/training" / split / "manifest.json",
                             spec["manifest_sha256"])
        actual = _manifest(STUDY / "data" / arm / split / "manifest.json",
                           collection[split]["manifest_sha256"])
        for manifest in (original, actual):
            if (manifest["split"] != split or manifest["seed"] != spec["seed"]
                    or manifest["source_sha256"] != protocol["map_sha256"]
                    or len(manifest["episodes"]) != spec["episodes"]
                    or [episode["task"] for episode in manifest["episodes"]] != spec["tasks"]):
                raise ValueError(f"{arm} does not use the bundled {split} tasks")
        # Replay in gsnav/train.py fingerprints the list of input manifests.
        fingerprint = sha256(json.dumps([actual], sort_keys=True).encode()).hexdigest()
        if (fingerprint != model[key] or actual["model_spec"]["context"] != frames
                or actual["collector_source_sha256"] != protocol["collector_sha256"]):
            raise ValueError(f"{arm} checkpoint does not match the {split} demonstrations")
    return checkpoint


def configure(config, profile, training_seed=TRAINING_SEED):
    """Choose a matched history and checkpoint after load_config resolves the bundled model."""
    hz, frames = {"bundled": (5, 4), "5hz": (5, 4), "10hz": (10, 7)}[profile]
    if profile != "bundled":
        try:
            checkpoint = _verified_checkpoint(hz, frames, training_seed)
        except (KeyError, FileNotFoundError) as error:
            raise ValueError(
                f"Incomplete A/B-task study ({error}). Run bash scripts/python.sh "
                "experiments/frame_rate/run.py --ab-tasks --output runs/ab-task-study --stage collect-train"
            ) from error
        config["local_policy"]["checkpoint"] = str(checkpoint)
    config["rates"]["sensor_hz"] = hz
    config["gsnav"]["model"]["context"] = frames


@contextmanager
def navigation(session, profile):
    # The study scripts use sibling imports. Keep their path local to import time.
    with patch.object(sys, "path", [str(ROOT / "experiments/frame_rate"), *sys.path]):
        from guarded_arrival import guarded_arrival
        from stale_odometry_scale import stale_odometry_scale
        from trial_localization import verified_associations
        from uncertainty_guard import uncertainty_guard
        from visual_relock import visual_reacquire, visual_relock

    config = session.config
    hz, frames = config["rates"]["sensor_hz"], config["gsnav"]["model"]["context"]
    if session.navigator.policy.history.maxlen != frames:
        raise ValueError("Model history length differs from the selected profile")
    seed = Path(config["local_policy"]["checkpoint"]).parent.name
    model = "Bundled" if profile == "bundled" else f"A/B tasks - Seed {seed}"
    session.window_title = f"Go2 Improved - {hz} Hz / {frames} Frames - {model}"
    print(session.window_title, file=sys.stderr, flush=True)
    db = session.navigator.database
    begin = session.begin

    def discard(event):
        pass

    def start():
        # A new goal gets fresh tracking, braking and relock state. Pause keeps it.
        if session.status not in ("paused", "running", "braking"):
            hooks.close()
            goal, frame = verified_associations(db, config["gsnav"]["localization"]["depth_alignment_weight"])
            hooks.enter_context(patch.object(db, "localize_goal", goal))
            hooks.enter_context(patch.object(db, "localize_frame", frame))
            if config['gsnav'].get('visual_reacquire_fast'):
                recovery = visual_reacquire(session, config, discard, immediate=True)
            elif config['gsnav'].get('visual_reacquire'):
                recovery = visual_reacquire(session, config, discard)
            else:
                recovery = visual_relock(session, config, discard)
            hooks.enter_context(recovery)
            hooks.enter_context(uncertainty_guard(session, config, discard))
            hooks.enter_context(stale_odometry_scale(session, config, discard, forward_scale=FORWARD_SCALE))
            hooks.enter_context(guarded_arrival(session, config, discard))
        return begin()

    with ExitStack() as hooks, patch.object(session, "begin", start):
        yield
