"""Observe the navigation and collision geometry at the experiment's normal tick rate."""

from contextlib import contextmanager
from unittest.mock import patch

import mujoco
import numpy as np


@contextmanager
def audit_arrival(session, record, *, period_s=.2):
    plant = session.plant
    tick = session.tick
    capture = session.capture
    step = mujoco.mj_step
    active = False
    beginnings = set()
    next_sample = 0.
    closest = [float('inf'), None]
    maximum_pose_error = [0., None]
    closest_snapshot = None
    start_time = 0.
    last_capture = previous_capture = pending_observations = None

    def captured():
        nonlocal last_capture, previous_capture, pending_observations
        pending_observations = []
        try:
            capture()
            previous_capture = last_capture
            last_capture = session.frame.frame_id, plant.xyyaw.tolist()
        finally:
            observations, pending_observations = pending_observations, None
        for event in observations:
            record_observation(event)

    def record_observation(event):
        if pending_observations is not None:
            pending_observations.append(event)
            return
        if last_capture is not None and event.get('frame_id') == last_capture[0]:
            event = dict(event, query_truth_pose=last_capture[1])
            if previous_capture is not None and event.get('previous_frame_id') == previous_capture[0]:
                event['previous_truth_pose'] = previous_capture[1]
        record(event)

    def snapshot():
        tracker = session.navigator.tracker
        estimate = None if tracker.x is None else tracker.x.tolist()
        estimated, actual = session.goal_distances
        goal = session.navigator.goal
        return dict(estimate=estimate, actual=plant.xyyaw.tolist(), estimated_remaining_m=estimated,
                    actual_remaining_m=actual, visual=dict(session.visual_counts), contact=plant.contact,
                    state=session.status, command=session.command.tolist(), actual_twist=plant.twist.tolist(),
                    goal_xy=None if goal is None else goal.navigation_position_xy.tolist(),
                    goal_image_xy=None if goal is None else goal.image_position_xy.tolist(),
                    goal_marker_xy=None if session.goal_marker is None else session.goal_marker.tolist())

    def stepped(model, data, *args, **kwargs):
        result = step(model, data, *args, **kwargs)
        if not active or data is not plant.data:
            return result
        for index, contact in enumerate(data.contact[:data.ncon]):
            pair = _obstacle_pair(contact.geom1, contact.geom2, plant.obstacles)
            if pair is None or pair in beginnings:
                continue
            beginnings.add(pair)
            link, obstacle = pair
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            x, y, yaw = plant.xyyaw
            dx, dy = contact.pos[:2] - (x, y)
            cosine, sine = np.cos(yaw), np.sin(yaw)
            record(dict(snapshot(), event='first_obstacle_contact',
                        contact_time_s=session.step_index * session.control_period + data.time - start_time,
                        link_geom=model.geom(link).name, link_body=model.body(model.geom_bodyid[link]).name,
                        obstacle_geom=model.geom(obstacle).name, contact_xy=contact.pos[:2].tolist(),
                        contact_body_xy=[cosine * dx + sine * dy, -sine * dx + cosine * dy],
                        separation_m=float(contact.dist), normal_force_n=float(force[0]),
                        constraint_address=int(contact.efc_address)))
        return result

    def observed_tick():
        nonlocal active, next_sample, closest_snapshot, start_time
        start_time = plant.data.time
        active = True
        try:
            tick()
        finally:
            active = False
        sim_time = session.step_index * session.control_period
        _, actual = session.goal_distances
        if actual is not None and actual < closest[0]:
            closest[:] = [actual, sim_time]
            closest_snapshot = snapshot()
        estimate = session.navigator.tracker.x
        if estimate is not None:
            error = float(np.linalg.norm(estimate[:2] - plant.xyyaw[:2]))
            if error > maximum_pose_error[0]:
                maximum_pose_error[:] = [error, sim_time]
        if sim_time + 1e-8 >= next_sample:
            record(dict(snapshot(), event='navigation_sample'))
            next_sample += period_s

    with (patch.object(mujoco, 'mj_step', stepped), patch.object(session, 'tick', observed_tick),
          patch.object(session, 'capture', captured)):
        try:
            yield record_observation
        finally:
            record(dict(event='arrival_audit', closest_actual_m=None if closest_snapshot is None else closest[0],
                        closest_time_s=closest[1], closest_snapshot=closest_snapshot,
                        maximum_pose_error_m=maximum_pose_error[0], maximum_error_time_s=maximum_pose_error[1],
                        obstacle_contact_pairs=len(beginnings)))


def _obstacle_pair(first, second, obstacles):
    if first in obstacles and second not in obstacles:
        return int(second), int(first)
    if second in obstacles and first not in obstacles:
        return int(first), int(second)
    return None
