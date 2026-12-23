"""Offline volleyball contact inference with team and player temporal networks."""

from __future__ import annotations

import json

import numpy as np

from . import contact_context_actor, contact_sequence
from .contact_attribution import _session, attach_boxes, track_features


def team_outputs(session, scene, x, near):
    """Run overlapping 10 Hz windows, retaining only predictions with full context."""
    ticks, players = near.shape
    if (
        not ticks
        or scene.shape != (ticks, 88)
        or x.shape != (ticks, players, 199)
        or not 2 <= players <= 12
    ):
        raise ValueError("Expected aligned scene, player and camera-side features")
    blocks = []
    # 96 ticks cover the entire receptive field, including the dilated scene stack.
    for start in range(0, ticks, 1024):
        lo, hi = max(0, start - 96), min(ticks, start + 1024 + 96)
        inputs = {
            name: np.ascontiguousarray(arr[None, lo:hi], dtype=np.float32)
            for name, arr in (("scene", scene), ("local", x), ("side", near))
        }
        outputs = session.run(["heat", "action", "actor"], inputs)
        blocks.append([v[0, start - lo : start - lo + 1024] for v in outputs])
    return dict(zip(("u", "a", "p"), (np.concatenate(group) for group in zip(*blocks))))


def decode_refined(*, stream, players, fps, scene, x, crops, ids, role_path, shot_path, params,
                   onset=False):
    """Resolve identities, primary contacts and simultaneous blocks after the base networks."""
    from . import contact_actions, contact_blocks, contact_role

    role = contact_role.load_model(role_path)
    stream = contact_role.refine(stream, ids, crops, x, role)
    adjusted = dict(stream, u=contact_actions.calibrate(stream))
    decoder = dict(params, width=1.32, bonus=2.6, penalty=1.6)
    events = contact_sequence.predict(**adjusted, players=players, fps=fps, **decoder)
    events = contact_actions.refine(events, stream, players, fps, x, scene, _session(shot_path))
    events = contact_blocks.decode(events, stream, players, fps, x)
    events = contact_actions.terminal_returns(events, stream, players, fps)
    if onset:
        from . import contact_onset

        return contact_onset.refine(events, stream, players, fps, x, scene)
    return events


def predict_features(
    *, team_path, context_path, players, fps, scene, x, near, valid,
    ids=None, crops=None, role_path=None, shot_path=None, onset=False, alternate=None,
    exchange_path=None, template_maps=None
):
    """Decode the recording, optionally averaging an alternate (scene, x) assignment."""
    if (role_path is None) != (shot_path is None):
        raise ValueError("Supply both role and shot models")
    if template_maps is not None and alternate is None:
        raise ValueError("Template mapping requires both landmark views")
    if exchange_path is not None and (role_path is not None or onset):
        raise ValueError("The exchange decoder has its own action and onset checks")
    if onset and role_path is None:
        raise ValueError("Audio onset checks require both role and shot models")
    if role_path is not None and (ids is None or crops is None):
        raise ValueError("Role refinement requires the original track assignments and crops")
    session = _session(team_path)
    params = json.loads(session.get_modelmeta().custom_metadata_map["contact.sequence"])

    def score(scene, x):
        raw = team_outputs(session, scene, x, near)
        if context_path is not None:
            raw["p"][:, 0] = contact_context_actor.predict(
                x, near, raw, context_path, prior_weight=0.22
            )
        return raw

    if context_path is None and alternate is None and exchange_path is None:
        raise ValueError("Supply a context model, exchange decoder or alternate landmark assignment")
    raw = score(scene, x)
    if alternate is not None:
        other = score(*alternate)
        if template_maps is None:
            raw = {k: 0.5 * (raw[k] + other[k]) for k in raw}
        else:
            from .contact_landmarks import combine

            raw["p"] = combine(raw["p"], other["p"], template_maps)
            for key in ("u", "a"):
                raw[key] = 0.5 * (raw[key] + other[key])
    if exchange_path is not None:
        from . import contact_exchange

        return contact_exchange.predict(
            **raw, valid=valid, near=near, players=players, fps=fps,
            scene=scene, x=x, head=exchange_path, **params
        )
    if role_path is not None:
        return decode_refined(
            stream=dict(raw, near=near, valid=valid), players=players, fps=fps,
            scene=scene, x=x, ids=ids, crops=crops, role_path=role_path,
            shot_path=shot_path, params=params, onset=onset
        )
    return contact_sequence.predict(
        **raw, valid=valid, near=near, players=players, fps=fps, **params
    )


def predict_cached(
    *, team_path, context_path, players, fps, anchors, near, valid, boxes, crops, gray, pose, audio,
    role_path=None, shot_path=None, onset=False, landmarks=None, exchange_path=None,
    templates=False
):
    """Predict touches, optionally supplying descriptors from contact_landmarks.extract.

    Both landmark assignments score the same roster. The leg-weighted assignment
    supplies output boxes and features for optional downstream refinements.
    """
    options = {}
    if templates and landmarks is None:
        raise ValueError("Player templates require landmark descriptors")
    if exchange_path is not None:
        options["exchange_path"] = exchange_path
    if landmarks is None:
        ids, tracks, scene, x = track_features(
            players=players,
            fps=fps,
            anchors=anchors,
            near=near,
            valid=valid,
            boxes=boxes,
            crops=crops,
            gray=gray,
            pose=pose,
            audio=audio,
        )
    else:
        from .contact_attribution import features
        from .contact_identity import recover_tracks
        from .contact_landmarks import track_views
        from .contact_trajectory import trajectory_features

        t = len(boxes)
        if (fps not in (30, 60) or t < 2 or near.shape != (t, len(players))
                or valid.shape != (t,) or valid.dtype != bool
                or gray.shape != (t, 144, 256) or audio.shape != (t, 36)):
            raise ValueError("Invalid roster, frame rate or 10 Hz input shapes")
        if templates:
            ids, other, options["template_maps"] = track_views(
                boxes, crops, pose, anchors, near, landmarks, templates=True, valid=valid
            )
        else:
            ids, other = track_views(boxes, crops, pose, anchors, near, landmarks)
        tracks = recover_tracks(boxes, ids, near=near, max_gap=5, pad=0.05)
        # Flight hypotheses use detector slots and are independent of the roster.
        paths = trajectory_features(gray, boxes)
        scene, x = features(gray, boxes, pose, audio, ids, valid, trajectories=paths)
        options["alternate"] = features(
            gray, boxes, pose, audio, other, valid, trajectories=paths
        )
        del paths
    events = predict_features(
        team_path=team_path,
        context_path=context_path,
        role_path=role_path,
        shot_path=shot_path,
        onset=onset,
        ids=ids,
        crops=crops,
        players=players,
        fps=fps,
        scene=scene,
        x=x,
        near=near,
        valid=valid,
        **options,
    )
    attach_boxes(events, players, fps, tracks, ids >= 0)
    return events, ids, tracks
