"""Interactive Go2 image navigation with articulated MuJoCo physics."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
import math
from pathlib import Path
import signal
import sys

import cv2
import numpy as np

from ..configuration import load_config
from ..control import make_controller
from ..geometry import pose
from ..goal import load_goal
from ..rgbd import RGBDFrame
from .navigator import TemporalNavigator
from .quadruped import Go2Plant
from .scene import Scene, perturb_image
from .sim_sensors import FieldSensors

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/baseline.json"
INDOOR_START = (-2.03043, 0.36527, 0.07290)
DEFAULT_ALIGNED_FORWARD_DEG = 15.
DEFAULT_FAST_REACQUIRE_MIN_INLIERS = 24


class Session:
    """The viewer drives this same loop used by the headless variant."""

    def __init__(self, config, case, *, seed=None, start=None, preset_goal=False, startup=None):
        self.startup = startup
        self.config = deepcopy(config)
        seed = config["gsnav"]["sampling"]["validation_seed"] if seed is None else seed
        self.seed = seed + case
        self.scene = Scene(self.config)
        task = self.scene.tasks(seed, case + 1)[case] if start is None or preset_goal else None
        self.plant = Go2Plant(self.scene.map, task["start"] if start is None else start)
        self.navigator = TemporalNavigator(self.config, self.scene.root, self.scene.renderer)
        self.navigator.policy.seed = config["gsnav"]["inference"]["seed"] + self.seed
        self.control_period = 1. / config["rates"]["control_hz"]
        self.sensor_interval = round(config["rates"]["control_hz"] / config["rates"]["sensor_hz"])
        self.sensors = FieldSensors(self.scene.K, config["gsnav"]["sim2real"], self.seed)
        # Real visual queries were usually separated by about 1.13 seconds.
        visual_period = 1.13 / config["rates"]["visual_hz"]
        self.visual_interval = round(visual_period/self.control_period)
        self.epoch = 0
        self.goal_rgb = None
        self.goal_K = None
        self.goal_marker = None
        self.reset()
        if preset_goal:
            goal_camera = pose(*task["goal"], z=self.config["camera"]["body_height_m"]) @ self.scene.mount
            view = self.scene.renderer.render(goal_camera, self.scene.K, *self.scene.size)
            self.select_goal(perturb_image(view.rgb), self.scene.K, goal_camera[:2, 3])

    def reset(self):
        self.plant.initialise()
        if self.startup is not None:
            self.startup.settle(self.plant)
        self.controller = make_controller(self.config["robot"])
        self.command = np.zeros(2)
        self.reset_navigation()
        self.status, self.reason = "ready", None
        self.capture()

    def reset_navigation(self):
        self.epoch += 1
        self.sensors.reset(self.plant.xyyaw)
        self.visual_counts = dict(accepted=0, no_match=0, rejected=0)
        self.visual_issue = None
        self.navigator.tracker.reset()
        self.navigator.follower = self.navigator.route = self.navigator.goal = None
        self.navigator.subgoal_rgb = None
        self.step_index = 0
        self.pending = None
        self.braking_ticks = 0
        self.trace = [self.plant.xyyaw.tolist()]

    def select_goal(self, rgb, K, marker=None):
        self.stop()
        self.goal_rgb = np.asarray(rgb, dtype=np.uint8)
        self.goal_K = np.asarray(K, dtype=float)
        self.goal_marker = marker
        self.navigator.goal = self.navigator.route = self.navigator.follower = None
        self.navigator.subgoal_rgb = None
        self.status, self.reason = "ready", None

    def select_point(self, xy):
        cell = self.scene.map.cells(xy)
        if not self.scene.map.in_bounds(cell) or not self.scene.map.free[tuple(cell)]:
            raise ValueError("请在浅色可通行区域点击目标。")
        target = self.scene.map.world(cell)
        delta = target - self.plant.xyyaw[:2]
        yaw = math.atan2(delta[1], delta[0])
        view = self.scene.render([*target, yaw])
        self.select_goal(perturb_image(view.rgb), view.K, view.T_navigation_camera[:2, 3])

    def capture(self):
        base = self.plant.transform
        K = self.sensors.K
        view = self.scene.renderer.render(base @ self.scene.mount, K, *self.scene.size)
        rgb, depth, valid, odometry = self.sensors.observe(
            view, base, self.plant.xyyaw, self.sensor_interval*self.control_period)
        self.frame = RGBDFrame(f"sim:{self.epoch}:{self.step_index}",
                               1000. + self.step_index*self.control_period, rgb,
                               depth, valid, K, self.scene.mount,
                               odometry, f"go2-sim:{self.epoch}", {})
        self.navigator.observe_odometry(self.frame)
        self.navigator.observe_rgbd(self.frame)

    def begin(self):
        if self.status == "paused":
            self.status, self.reason = "running", None
            return
        if self.status in ("running", "braking"):
            return
        if self.plant.fallen:
            raise ValueError("机器狗已跌倒，请重置起点。")
        if self.startup is not None and self.startup.blocked:
            raise ValueError("起点存在障碍接触，未找到可用的初始朝向。")
        if self.goal_rgb is None:
            raise ValueError("请先选择目标照片。")
        self.reset_navigation()
        self.navigator.set_image_goal(self.goal_rgb, self.goal_K)
        self.capture()
        try:
            if self.startup is None:
                estimate = self.navigator.database.localize_frame(self.frame)
            else:
                estimate = self.startup.locate(self.navigator, self.frame)
        except ValueError:
            self.visual_counts["no_match"] += 1
            self.visual_issue = "图像未匹配"
            raise
        accepted = self.apply_visual(self.frame, estimate)
        if not accepted or self.navigator.follower is None:
            raise ValueError("initial camera association did not establish a navigable route")
        self.status, self.reason = "running", None

    def apply_visual(self, frame, estimate):
        _, accepted = self.navigator.apply_image_pose(frame, estimate)
        self.visual_counts["accepted" if accepted else "rejected"] += 1
        self.visual_issue = None if accepted else "位姿校正被拒绝"
        return accepted

    @property
    def goal_distances(self):
        goal = self.navigator.goal
        if goal is None:
            return None, None
        tracked = self.navigator.tracker.x
        if getattr(self, "photo_stop_mode", None):
            estimated = None if tracked is None else float(np.linalg.norm(tracked[:2]-goal.image_position_xy))
            actual = None if self.goal_marker is None else float(np.linalg.norm(self.plant.xyyaw[:2]-self.goal_marker))
            return estimated, actual
        actual_goal = goal.navigation_position_xy if self.goal_marker is None else self.goal_marker
        actual = float(np.linalg.norm(self.plant.xyyaw[:2]-actual_goal))
        estimated = None if tracked is None else float(np.linalg.norm(tracked[:2]-goal.navigation_position_xy))
        return estimated, actual

    def stop(self):
        if self.status in ("running", "braking"):
            self.status = "paused"
        self.controller.reset()
        self.command[:] = 0.
        self.plant.controller.set_command(0., 0.)

    def finish(self, status, reason=None):
        self.stop()
        self.status, self.reason = status, reason

    def tick(self):
        if self.status not in ("running", "braking"):
            return
        if self.status == "running":
            if self.step_index and self.step_index % self.sensor_interval == 0:
                self.capture()
            if self.step_index and self.step_index % self.visual_interval == 0:
                prior = self.navigator.tracker.matrix() @ self.scene.mount
                try:
                    estimate = self.navigator.database.localize_frame(self.frame, prior=prior)
                    delay = math.ceil(self.config["simulation"]["visual_delay_s"] / self.control_period)
                    self.pending = (self.step_index+delay, self.frame, estimate)
                except ValueError:
                    self.visual_counts["no_match"] += 1
                    self.visual_issue = "图像未匹配"
            if self.pending is not None and self.step_index >= self.pending[0]:
                _, frame, estimate = self.pending
                self.apply_visual(frame, estimate)
                self.pending = None
            try:
                reference = self.navigator.reference()
            except ValueError as error:
                self.finish("failed", str(error))
                return
            if self.navigator.follower.completed:
                self.stop()
                self.status = "braking"
                self.braking_ticks = round(1. / self.control_period)
            else:
                now = self.step_index*self.control_period
                self.command = self.controller.preview(reference, now)
                self.controller.commit(self.command, now)
        self.plant.step(self.command, self.control_period)
        self.step_index += 1
        self.trace.append(self.plant.xyyaw.tolist())
        if self.plant.fallen:
            self.finish("failed", "机器狗跌倒")
        elif self.status == "braking":
            self.braking_ticks -= 1
            if self.braking_ticks <= 0:
                self.finish("reached")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--case", type=int, default=0, help="preset task index")
    parser.add_argument("--seed", type=int, help="task sampling seed")
    parser.add_argument("--goal", type=Path, help="goal photo, optionally with a .camera.json sidecar")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--start", action="store_true", help="start the selected goal after loading")
    parser.add_argument("--lookahead-m", type=float, help="override the visual subgoal distance (0.3 to 1.4 m)")
    parser.add_argument("--adaptive-near", type=float, choices=(.5, .7),
                        help="shorten the 0.9 m lookahead near a passage (includes steer and paired exit check)")
    parser.add_argument("--adaptive-brake", action="store_true",
                        help="adjust terminal braking by RGB-D fit quality (requires --adaptive-near)")
    parser.add_argument("--pose-check", choices=("audit", "refine"),
                        help="check terminal corrections at native depth resolution (implies --exit-fix pair)")
    parser.add_argument("--photo-stop", choices=("check", "aim", "nominal"),
                        help="check the estimated photo distance at 19 cm (check/aim) or 22 cm (nominal), with pose refinement")
    parser.add_argument("--aligned-forward", nargs="?", const=DEFAULT_ALIGNED_FORWARD_DEG, type=float, metavar="DEG",
                        help="choose a guarded straight action when roughly aligned with the route guide "
                             "(degrees, default 15 when omitted; implies --improved)")
    parser.add_argument("--no-aligned-forward", action="store_true",
                        help="disable the aligned-forward gate even with --improved")
    parser.add_argument("--visual-reacquire", action="store_true",
                        help="stop on consecutive consistent rejected visual fixes, confirm on static frames, "
                             "then relock and replan (implies --improved)")
    parser.add_argument("--visual-reacquire-fast", action="store_true",
                        help="relock immediately after two consistent rejected visual fixes; stop only for "
                             "a large shift or a failed map check (implies --improved)")
    parser.add_argument("--reacquire-min-inliers", type=int,
                        help="minimum visual inliers for a rejected fix to enter either reacquisition mode "
                             "(default 30, or 24 in fast mode)")
    parser.add_argument("--reacquire-max-reprojection-px", type=float,
                        help="maximum median reprojection error in pixels for a rejected fix to enter "
                             "either reacquisition mode (default 1.6)")
    parser.add_argument("--passage-align", choices=("aim", "steer"),
                        help="experimental passage alignment, usable on its own or with --improved")
    parser.add_argument("--exit-fix", choices=("pair", "settle"),
                        help="verify terminal RGB-D pose after passage (implies improved navigation and defaults to steer)")
    parser.add_argument("--verify-goal", action="store_true",
                        help="also recheck ambiguous goal photos using a slower local map search (implies --improved)")
    parser.add_argument("--safe-start", action="store_true",
                        help="check spawn heading and retry rejected initial RGB-D poses (requires boundary atlas)")
    parser.add_argument("--recover-goal", nargs="?", const="standard", choices=("standard","edge"),
                        help="retry rejected goal photos, optionally using a dense boundary atlas (implies --improved)")
    parser.add_argument("--improved", action="store_true",
                        help="enable the navigation improvements with the original bundled policy "
                             "(aligned-forward defaults to 15 degrees)")
    args = parser.parse_args(argv)
    if args.case < 0:
        parser.error("case must be nonnegative")
    if args.aligned_forward is not None and not (0. < args.aligned_forward < 90.):
        parser.error("--aligned-forward must be between 0 and 90 degrees")
    if args.aligned_forward is not None and args.no_aligned_forward:
        parser.error("--aligned-forward and --no-aligned-forward cannot be combined")
    if args.visual_reacquire and args.visual_reacquire_fast:
        parser.error("--visual-reacquire and --visual-reacquire-fast cannot be combined")
    if args.reacquire_min_inliers is not None and args.reacquire_min_inliers < 1:
        parser.error("--reacquire-min-inliers must be at least 1")
    if (args.reacquire_max_reprojection_px is not None
            and (not math.isfinite(args.reacquire_max_reprojection_px) or args.reacquire_max_reprojection_px <= 0.)):
        parser.error("--reacquire-max-reprojection-px must be positive and finite")
    if ((args.reacquire_min_inliers is not None or args.reacquire_max_reprojection_px is not None)
            and not (args.visual_reacquire or args.visual_reacquire_fast)):
        parser.error("reacquisition quality thresholds require --visual-reacquire or --visual-reacquire-fast")
    if args.photo_stop:
        if args.adaptive_near is not None:
            parser.error("--photo-stop and --adaptive-near use separate terminal controllers")
        args.pose_check = args.pose_check or "refine"
    if args.pose_check:
        if args.exit_fix == "settle" or args.passage_align == "aim":
            parser.error("--pose-check uses paired exit verification and steer alignment")
        args.exit_fix = "pair"
    if args.adaptive_brake and args.adaptive_near is None:
        parser.error("--adaptive-brake requires --adaptive-near")
    if args.adaptive_near is not None:
        if args.lookahead_m is not None or args.passage_align == "aim" or args.exit_fix == "settle":
            parser.error("--adaptive-near uses the default lookahead, steer and pair")
        args.exit_fix = "pair"
    if args.exit_fix:
        args.improved = True
        args.passage_align = args.passage_align or "steer"
    if args.recover_goal and args.verify_goal:
        parser.error("choose --recover-goal for rejected photos or --verify-goal for accepted but uncertain photos")
    if args.verify_goal or args.recover_goal or args.safe_start:
        args.improved = True
    if args.aligned_forward is not None or args.visual_reacquire or args.visual_reacquire_fast:
        args.improved = True
    config = load_config(args.config)
    if args.visual_reacquire:
        config["gsnav"]["visual_reacquire"] = True
    if args.visual_reacquire_fast:
        config["gsnav"]["visual_reacquire_fast"] = True
        config["gsnav"].setdefault("reacquire_min_inliers", DEFAULT_FAST_REACQUIRE_MIN_INLIERS)
    if args.reacquire_min_inliers is not None:
        config["gsnav"]["reacquire_min_inliers"] = args.reacquire_min_inliers
    if args.reacquire_max_reprojection_px is not None:
        config["gsnav"]["reacquire_max_reprojection_px"] = args.reacquire_max_reprojection_px
    if args.aligned_forward is not None:
        config["gsnav"]["aligned_forward_deg"] = args.aligned_forward
    elif args.no_aligned_forward:
        config["gsnav"]["aligned_forward_deg"] = None
    elif args.improved:
        config["gsnav"].setdefault("aligned_forward_deg", DEFAULT_ALIGNED_FORWARD_DEG)
    if args.adaptive_near is not None and config["local_policy"]["lookahead_m"] != .9:
        parser.error("--adaptive-near requires a 0.9 m base lookahead")
    if args.lookahead_m is not None:
        if not .3 <= args.lookahead_m <= 1.4:
            parser.error("--lookahead-m must be between 0.3 and 1.4 metres")
        config["local_policy"]["lookahead_m"] = args.lookahead_m
    if config["local_policy"]["backend"] != "temporal":
        parser.error("a temporal image-navigation checkpoint is required")
    if config["rates"]["sensor_hz"] != 5 or config["gsnav"]["model"]["context"] != 4:
        parser.error("live simulation requires the bundled policy's 5 Hz, four-frame configuration; "
                     "use the study scripts for archived model profiles")
    if not args.headless:
        # Tk catches KeyboardInterrupt raised inside callbacks. Let the OS
        # interrupt this desktop process even during rendering or loading.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    # The camera frame is small. Avoid OpenCV worker contention with MuJoCo
    # and the desktop graphics loop.
    cv2.setNumThreads(1)
    print("正在加载 Unitree Go2、3DGS 场景和导航权重…", flush=True)
    preset_goal = args.goal is None and (args.headless or args.start)
    start = None
    if not args.headless and not args.start and args.case == 0 and args.config.resolve() == DEFAULT_CONFIG:
        start = INDOOR_START
    startup = None
    if args.safe_start:
        from ..experiments.startup import Startup, goal_edge
        if not goal_edge.CACHE.is_file():
            parser.error("build the boundary atlas with bash scripts/python.sh -m go2_gs_image_nav.experiments.goal_edge")
        startup = Startup(lambda e: print(json.dumps(e), file=sys.stderr, flush=True))
    session = Session(config, args.case, seed=args.seed, start=start, preset_goal=preset_goal, startup=startup)
    session.photo_stop_mode = args.photo_stop
    if args.goal:
        rgb, K = load_goal(args.goal, fallback_fov=config["camera"]["horizontal_fov_deg"])
        session.select_goal(rgb, K)
    if args.improved or args.passage_align:
        from unittest.mock import patch
        with ExitStack() as experiments:
            if args.improved:
                from ..experiments.improved import navigation
                experiments.enter_context(navigation(session, "bundled"))
            if args.safe_start:
                session.window_title += " - Safe start"
            if args.recover_goal:
                if args.recover_goal == "edge":
                    from ..experiments.goal_edge import CACHE, recover
                    if not CACHE.is_file():
                        parser.error("build the boundary atlas with bash scripts/python.sh -m go2_gs_image_nav.experiments.goal_edge")
                else:
                    from ..experiments.goal_recovery import recover
                db = session.navigator.database
                raw_goal = db.localize_goal
                def report_recovery(event):
                    print(f"{event['event']} {event['decision']} after {event['wall_s']:.1f} s",
                          file=sys.stderr, flush=True)
                def recover_photo(rgb, K):
                    return recover(raw_goal, db.atlas, session.navigator.map, rgb, K, report_recovery)
                experiments.enter_context(patch.object(db, "localize_goal", recover_photo))
                session.window_title += f" - Goal recovery {args.recover_goal}"
            if args.verify_goal:
                from ..experiments.exit_goal import retry
                db = session.navigator.database
                locate = db.localize_goal
                def review(rgb, K):
                    original = locate(rgb, K)
                    if not hasattr(db, "atlas") or getattr(original,"position_sigma_m",0.) > 1.:
                        return original
                    def report_goal(event):
                        outcome = "updated" if event["accepted"] else "unchanged"
                        print(f"Goal photo {outcome} after {event['wall_s']:.1f} s",file=sys.stderr,flush=True)
                    return retry(db.atlas, session.navigator.map, rgb, K, original, report_goal)
                experiments.enter_context(patch.object(db, "localize_goal", review))
                session.window_title += " - Goal check"
            if args.passage_align:
                from ..experiments.passage import alignment
                title = getattr(session, "window_title", "Go2 - Original")
                session.window_title = f"{title} - Passage {args.passage_align}"
                experiments.enter_context(alignment(session.navigator, args.passage_align, lambda event: None))
            if args.exit_fix:
                from ..experiments.exit_fix import post_passage
                if args.pose_check:
                    from ..experiments.reliable_pose import verification
                    def log_check(event):
                        print(f"Depth check {event['decision']} ({event['renders']} renders)",
                              file=sys.stderr, flush=True)
                    experiments.enter_context(verification(args.pose_check, log_check))
                    session.window_title += f" - Depth {args.pose_check}"
                session.window_title += f" - Exit {args.exit_fix}"
                def report(event):
                    if event['event'] == 'exit_pose':
                        print(f"Exit RGB-D {event['decision']} at {event['sim_time_s']:.2f} s  "
                              f"{event['before_cm']:.1f} -> {event['after_cm']:.1f} cm", file=sys.stderr, flush=True)
                    elif event['event'] == 'lookahead':
                        print(f"Lookahead {event['metres']:.1f} m at {event['sim_time_s']:.2f} s",
                              file=sys.stderr, flush=True)
                    elif event['event'] == 'adaptive_radius':
                        print(f"Brake radius {event['metres']*100:.1f} cm", file=sys.stderr, flush=True)
                    elif event['event'] == 'photo_stop':
                        print(f"Photo stop {event['decision']} at {event['sim_time_s']:.2f} s  "
                              f"plan {event['plan_m']:.3f} m  photo {event['photo_m']:.3f} m",
                              file=sys.stderr, flush=True)
                if args.photo_stop:
                    session.window_title += f" - Photo {args.photo_stop}"
                    if args.photo_stop == "nominal":
                        from ..experiments.photo_radius import nominal
                        experiments.enter_context(nominal(session, report))
                    else:
                        from ..experiments.photo_stop import photo_stop
                        experiments.enter_context(photo_stop(session, args.photo_stop, report))
                elif args.adaptive_near is None:
                    experiments.enter_context(post_passage(session, args.exit_fix, report))
                else:
                    from ..experiments.adaptive import adaptive
                    session.window_title += f" - Near {args.adaptive_near:g} m"
                    if args.adaptive_brake:
                        session.window_title += " + Brake"
                    experiments.enter_context(adaptive(session, args.adaptive_near, report,
                                                        braking=args.adaptive_brake))
            return _run(session, args)
    return _run(session, args)


def _run(session, args):
    if args.lookahead_m is not None:
        title = getattr(session, "window_title", "Go2 - Original")
        session.window_title = f"{title} - Lookahead {args.lookahead_m:g} m"
        print(session.window_title, file=sys.stderr, flush=True)
    if args.headless:
        try:
            session.begin()
            while session.status in ("running", "braking"):
                if (args.improved or args.lookahead_m is not None) and session.step_index * session.control_period >= 45.:
                    session.finish("failed", "simulation_time_limit")
                    break
                session.tick()
        except ValueError as error:
            session.finish("failed",str(error))
        estimated, actual = session.goal_distances
        status = session.status
        reason = session.reason
        if status == "reached" and actual is not None and actual > session.navigator.stopping_radius:
            status, reason = "failed", "estimated_arrival_outside_goal"
        print(json.dumps(dict(status=status, reason=reason, controller_status=session.status,
            elapsed_s=session.step_index*session.control_period,
            estimated_remaining_m=estimated, actual_remaining_m=actual, visual=session.visual_counts,
            contact=session.plant.contact, fallen=session.plant.fallen), ensure_ascii=False), flush=True)
        return 0 if status == "reached" else 1
    from .live_view import run
    run(session, autostart=args.start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
