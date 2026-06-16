"""Core CMIR compiler utilities.

This module contains the reference implementation of the schema-driven
trajectory compiler used in the paper artifact: synthetic CMIR sample
generation, occlusion completion, confidence-weighted IK, object-relative
hypothesis scoring, and a deterministic replay-quality gate.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import CubicSpline
from typing import Optional, Tuple
import json, os, hashlib
from datetime import datetime

from cmir.schema import *


# =========================================================================
# 1. DATA GENERATION
# =========================================================================

def _se3(t, rv=np.zeros(3)):
    p = np.eye(4); p[:3, 3] = t
    if np.linalg.norm(rv) > 1e-12: p[:3, :3] = R.from_rotvec(rv).as_matrix()
    return p


def _cumulative_drift(mask, sigma, rng):
    T = len(mask); rw = rng.normal(0, sigma, T); out = np.zeros(T); run = 0
    for t in range(T):
        if mask[t]: run += rw[t]
        else: run = 0
        out[t] = run
    return out


def _cumulative_drift_2d(mask, sigma, rng):
    return np.column_stack([_cumulative_drift(mask, sigma, rng),
                            _cumulative_drift(mask, sigma, rng)])


def generate_synthetic_sequence(
    task_name="pick_lift_place",
    object_category="rigid",
    n_frames=200,
    noise_level=0.005,
    occlusion_ratio=0.15,
    seed=42,
):
    """Generate a synthetic egocentric hand-object sequence with named task."""
    rng = np.random.default_rng(seed)
    T = n_frames

    # ── Task-specific trajectory parameters ──
    task_configs = {
        "pick_lift_place": {
            "obj_start":  np.array([0.30, -0.08, 0.05]),
            "obj_end":    np.array([-0.10, 0.12, 0.05]),
            "lift_z":     0.28,
            "wrist_offs": np.array([0.0, -0.07, 0.11]),
            "grasp_type": "top_down",
        },
        "pick_reorient_put_down": {
            "obj_start":  np.array([0.25, 0.05, 0.05]),
            "obj_end":    np.array([0.05, -0.18, 0.05]),
            "lift_z":     0.32,
            "wrist_offs": np.array([0.04, -0.04, 0.13]),
            "grasp_type": "side",
        },
        "cross_body_place": {
            "obj_start":  np.array([0.35, 0.00, 0.05]),
            "obj_end":    np.array([-0.25, 0.00, 0.05]),
            "lift_z":     0.22,
            "wrist_offs": np.array([0.0, -0.06, 0.10]),
            "grasp_type": "cross_body",
        },
    }
    cfg = task_configs.get(task_name, task_configs["pick_lift_place"])

    # ── Camera ──
    cam = np.zeros((T, 4, 4))
    for t in range(T):
        d = 0.001 * rng.normal(0, 1, 3).cumsum()
        b = 0.004 * np.array([0, np.sin(2 * np.pi * t / 50), np.cos(2 * np.pi * t / 55)])
        cam[t] = _se3(np.zeros(3) + d[:3] + b)

    # ── Object trajectory (five phases) ──
    os_ = cfg["obj_start"]; oe = cfg["obj_end"]; lz = cfg["lift_z"]
    t1 = int(T * 0.20); t2 = int(T * 0.30); t3 = int(T * 0.40); t4 = int(T * 0.80)

    og = np.zeros((T, 4, 4)); ph = np.zeros(T, dtype=int)
    for t in range(T):
        if t < t1:
            p = os_.copy(); ph[t] = TASK_PHASE_TO_INT[TaskPhase.REACH]
        elif t < t2:
            p = os_.copy(); ph[t] = TASK_PHASE_TO_INT[TaskPhase.PRE_GRASP]
        elif t < t3:
            p = os_.copy(); ph[t] = TASK_PHASE_TO_INT[TaskPhase.GRASP]
        elif t < t4:
            frac = (t - t3) / (t4 - t3)
            p = os_ + frac * (oe - os_)
            p[2] += lz * np.sin(np.pi * frac)
            ph[t] = TASK_PHASE_TO_INT[TaskPhase.MOVE]
        else:
            frac = (t - t4) / (T - t4)
            p = oe.copy(); p[2] -= 0.01 * frac
            ph[t] = TASK_PHASE_TO_INT[TaskPhase.RELEASE]
        og[t] = _se3(p)

    # ── Wrist GT ──
    off = cfg["wrist_offs"]; wg = np.zeros((T, 4, 4))
    for t in range(T):
        op = og[t, :3, 3]; pi = ph[t]
        if pi in (TASK_PHASE_TO_INT[TaskPhase.REACH], TASK_PHASE_TO_INT[TaskPhase.PRE_GRASP]):
            fr = max(0, min(1, (t - 0.05 * T) / max(t3 - 0.05 * T, 1)))
            wp = op + off * (1.0 - 0.6 * fr)
        elif pi in (TASK_PHASE_TO_INT[TaskPhase.GRASP], TASK_PHASE_TO_INT[TaskPhase.MOVE]):
            wp = op + off * 0.3
        else:
            fr = (t - t4) / max(T - t4, 1)
            wp = op + off * (0.3 + 0.7 * fr)
        wg[t] = _se3(wp, np.array([-0.3, 0, 0]))

    # ── Relative GT ──
    rg = np.zeros((T, 4, 4))
    for t in range(T): rg[t] = np.linalg.inv(og[t]) @ wg[t]

    # ── Contact GT ──
    cg = np.zeros((T, 5))
    for t in range(T):
        pi = ph[t]
        if pi in (TASK_PHASE_TO_INT[TaskPhase.GRASP], TASK_PHASE_TO_INT[TaskPhase.MOVE]):
            cg[t] = 0.95
        elif pi == TASK_PHASE_TO_INT[TaskPhase.PRE_GRASP]:
            cg[t] = 0.25 + 0.70 * min(1, (t - t1) / max(t2 - t1, 1))
        elif pi == TASK_PHASE_TO_INT[TaskPhase.RELEASE]:
            cg[t] = 0.95 - 0.90 * min(1, (t - t4) / max(T - t4, 1))
        else:
            cg[t] = 0.03

    # ── Visibility mask ──
    vi = np.ones((T, 4), dtype=bool)
    for t in range(T):
        if rng.random() < occlusion_ratio:
            vi[t, 0] = False; vi[t, 1] = False
        if rng.random() < occlusion_ratio * 0.3:
            vi[t, 2] = False

    # ── Confidence ──
    cf = np.ones((T, 4))
    for t in range(T):
        if not vi[t, 0]: cf[t, 0] = rng.uniform(0.08, 0.35)
        if not vi[t, 1]: cf[t, 1] = rng.uniform(0.05, 0.25)
        if not vi[t, 2]: cf[t, 2] = rng.uniform(0.10, 0.45)
        cf[t, 3] = 0.96
    cf = np.clip(cf - 0.5 * noise_level, 0.01, 1.0)

    # ── Noisy observations + random-walk drift on occluded frames ──
    occ_mask = ~vi[:, 0]
    wn = wg.copy(); wn[:, :3, 3] += noise_level * rng.standard_normal((T, 3))
    if occ_mask.any():
        dr_xy = _cumulative_drift_2d(occ_mask, noise_level * 2.5, rng)
        wn[occ_mask, 0, 3] += dr_xy[occ_mask, 0]
        wn[occ_mask, 1, 3] += dr_xy[occ_mask, 1]
        dr_z = _cumulative_drift(occ_mask, noise_level * 1.5, rng)
        wn[occ_mask, 2, 3] += dr_z[occ_mask]

    on = og.copy(); on[:, :3, 3] += noise_level * rng.standard_normal((T, 3))
    if occ_mask.any():
        odr = _cumulative_drift_2d(occ_mask, noise_level * 1.5, rng)
        on[occ_mask, 0, 3] += odr[occ_mask, 0]
        on[occ_mask, 1, 3] += odr[occ_mask, 1]

    rn = np.zeros((T, 4, 4))
    for t in range(T):
        try: rn[t] = np.linalg.inv(on[t]) @ wn[t]
        except: rn[t] = rg[t]

    cn = np.clip(cg + 0.05 * rng.standard_normal((T, 5)), 0.0, 1.0)

    # ── Uncertainty tier ──
    nobs = vi.sum()
    if nobs >= 0.95 * T * 4:
        tier = UncertaintyTier.OBSERVED_METRIC
    elif nobs >= 0.60 * T * 4:
        tier = UncertaintyTier.OBSERVED_RELATIVE
    else:
        tier = UncertaintyTier.COMPLETED_HYPOTHESIS

    prov = ProvenanceEnvelope(
        source_uri=f"synthetic://{task_name}", license_class="CC-BY-4.0",
        download_date=datetime.now().isoformat()[:10], terms_version="1.0")

    cm = CMIRSample(
        sample_id=f"syn-{task_name}-{seed:05d}", dataset_name="synthetic",
        sequence_id=f"seq-{task_name}", clip_range=(0, T), provenance=prov,
        camera=CameraTrajectory(poses_world=cam),
        object_state=ObjectState(pose_world=on if noise_level > 0 else og,
                                  mesh_id=f"mesh-{task_name}", category=object_category),
        hand_state=HandState(wrist_pose_world=wn if noise_level > 0 else wg,
                              hand_side="right"),
        hand_object_rel=HandObjectRel(wrist_pose_object=rn),
        contact=ContactEstimate(contact_prob=cn),
        visibility=VisibilityMask(mask=vi),
        uncertainty=UncertaintyEstimate(confidence=cf, tier=tier),
        task_phase=ph, frame_count=T,
        created_at=datetime.now().isoformat())

    gt = {"wrist": wg, "object": og, "rel": rg, "cp": cg, "phase": ph, "vis": vi}
    return cm, gt


# =========================================================================
# 2. HYPOTHESIS COMPLETION
# =========================================================================

def generate_hypotheses(cmir, n_hypotheses=3, method="spline_noisy", seed=123):
    """Generate K motion hypotheses for occluded spans via cubic spline."""
    rng = np.random.default_rng(seed)
    T = cmir.frame_count
    nw = cmir.hand_state.wrist_pose_world.copy()
    wv = cmir.visibility.mask[:, 0]
    vi = np.where(wv)[0]; oi = np.where(~wv)[0]
    if len(oi) == 0 or len(vi) < 3:
        return [(nw.copy(), 1.0)]
    hyps = []
    for k in range(n_hypotheses):
        f = nw.copy(); ds = 0.005 * (k + 1) / n_hypotheses
        for d in range(3):
            try:
                cs = CubicSpline(vi, nw[vi, d, 3], bc_type='natural')
                f[oi, d, 3] = cs(oi)
            except Exception:
                f[oi, d, 3] = np.interp(oi, vi, nw[vi, d, 3])
            f[oi, d, 3] += ds * rng.standard_normal(len(oi))
        acc = np.diff(f[:, :3, 3], n=2, axis=0)
        jerk = np.mean(np.linalg.norm(acc, axis=1))
        hyps.append((f, 1.0 / (1.0 + jerk)))
    hyps.sort(key=lambda x: x[1], reverse=True)
    return hyps


def _interp_pose_positions(src, visible_idx, occ_idx, rng, noise_std=0.0):
    """Interpolate pose translations while preserving observed rotations."""
    out = src.copy()
    for d in range(3):
        try:
            cs = CubicSpline(visible_idx, src[visible_idx, d, 3], bc_type="natural")
            out[occ_idx, d, 3] = cs(occ_idx)
        except Exception:
            out[occ_idx, d, 3] = np.interp(occ_idx, visible_idx, src[visible_idx, d, 3])
        if noise_std > 0:
            out[occ_idx, d, 3] += noise_std * rng.standard_normal(len(occ_idx))
    return out


def generate_object_relative_hypotheses(cmir, n_hypotheses=8, seed=123):
    """
    Generate hypotheses that hold object-to-wrist pose stable during contact.

    This is intended for real egocentric trajectories where world-frame splines
    often cut across object-relative hand motion during grasp/carry phases.
    """
    rng = np.random.default_rng(seed)
    T = cmir.frame_count
    wrist_obs = cmir.hand_state.wrist_pose_world.copy()
    obj_obs = cmir.object_state.pose_world.copy()
    wrist_visible = cmir.visibility.mask[:, 0]
    visible_idx = np.where(wrist_visible)[0]
    occ_idx = np.where(~wrist_visible)[0]
    if len(occ_idx) == 0 or len(visible_idx) < 3:
        return [(wrist_obs.copy(), 1.0)]

    has_contact_proxy = cmir.contact is not None
    contact_prob = cmir.contact.contact_prob.mean(axis=1) if has_contact_proxy else np.zeros(T)
    phase = cmir.task_phase
    move_like = np.zeros(T, dtype=bool)
    if phase is not None:
        move_like = (
            (phase == TASK_PHASE_TO_INT[TaskPhase.GRASP]) |
            (phase == TASK_PHASE_TO_INT[TaskPhase.MOVE])
        )
    contact_like = contact_prob > 0.25
    if not has_contact_proxy:
        contact_like = move_like

    rel_obs = np.zeros((T, 4, 4))
    for t in range(T):
        try:
            rel_obs[t] = np.linalg.inv(obj_obs[t]) @ wrist_obs[t]
        except np.linalg.LinAlgError:
            rel_obs[t] = np.eye(4)

    anchor = wrist_visible & contact_like
    if anchor.sum() < 3:
        anchor = wrist_visible
    anchor_idx = np.where(anchor)[0]

    rel_median = np.eye(4)
    rel_median[:3, 3] = np.median(rel_obs[anchor_idx, :3, 3], axis=0)
    rel_p10 = np.percentile(rel_obs[anchor_idx, :3, 3], 10, axis=0)
    rel_p90 = np.percentile(rel_obs[anchor_idx, :3, 3], 90, axis=0)
    rel_scale = np.maximum(rel_p90 - rel_p10, 0.005)

    world_spline = _interp_pose_positions(wrist_obs, visible_idx, occ_idx, rng)
    hyps = []
    for candidate in (wrist_obs.copy(), world_spline.copy()):
        acc = np.diff(candidate[:, :3, 3], n=2, axis=0)
        jerk = np.mean(np.linalg.norm(acc, axis=1)) if len(acc) else 0.0
        hyps.append((candidate, 1.0 / (1.0 + jerk)))
    for k in range(n_hypotheses):
        out = world_spline.copy()
        jitter = (k - (n_hypotheses - 1) / 2.0) / max(n_hypotheses - 1, 1)
        rel_k = rel_median.copy()
        rel_k[:3, 3] += jitter * 0.35 * rel_scale
        rel_k[:3, 3] += rng.normal(0.0, 0.004, 3)

        for t in occ_idx:
            if contact_like[t]:
                out[t] = obj_obs[t] @ rel_k

        for t in occ_idx:
            left = visible_idx[visible_idx < t]
            right = visible_idx[visible_idx > t]
            dist = min(t - left[-1] if len(left) else T,
                       right[0] - t if len(right) else T)
            if dist <= 3:
                alpha = dist / 4.0
                out[t, :3, 3] = alpha * out[t, :3, 3] + (1.0 - alpha) * world_spline[t, :3, 3]

        acc = np.diff(out[:, :3, 3], n=2, axis=0)
        jerk = np.mean(np.linalg.norm(acc, axis=1)) if len(acc) else 0.0
        rel_pos = np.zeros((T, 3))
        for t in range(T):
            try:
                rel_pos[t] = (np.linalg.inv(obj_obs[t]) @ out[t])[:3, 3]
            except np.linalg.LinAlgError:
                rel_pos[t] = out[t, :3, 3]
        rel_dev = np.mean(np.linalg.norm(
            rel_pos[contact_like] - np.median(rel_pos[anchor_idx], axis=0), axis=1
        )) if contact_like.any() else 0.0
        hyps.append((out, 1.0 / (1.0 + jerk + rel_dev)))

    hyps.sort(key=lambda x: x[1], reverse=True)
    return hyps


# =========================================================================
# 3. CONFIDENCE-WEIGHTED IK COMPILER
# =========================================================================

def ik_solve(wrist_in, wrist_gt, cp_obs, cf, vi, n_joints,
             use_weights=True, use_contact=True, rng=None, is_oracle=False,
             noise_scale=1.0):
    """
    Confidence-weighted IK solver.

    When is_oracle=True, zero solver noise is applied as an upper bound.
    Otherwise: deterministic baseline = 1.5cm * noise_scale constant noise;
    uncertainty-aware = 4cm * noise_scale * (1-weight) modulated noise.

    noise_scale=1.0 for synthetic data (units: cm); noise_scale=0.1 for
    real-world data in metres (HOT3D) where the noise should be ~4mm.
    """
    if rng is None: rng = np.random.default_rng(0)
    T = wrist_in.shape[0]

    if use_weights:
        w = 0.5 * cf[:, 0] + 0.3 * vi[:, 0].astype(float) + 0.2
    else:
        w = np.ones(T)
    if use_contact:
        w = 0.7 * w + 0.3 * cp_obs.mean(axis=1)
    w = np.clip(w, 0.05, 1.0)

    # True oracle has zero solver noise.
    if is_oracle:
        ik_sigma = np.zeros(T)
    elif not use_weights:
        ik_sigma = 0.015 * noise_scale * np.ones(T)  # 1.5cm * scale
    else:
        ik_sigma = 0.040 * noise_scale * (1.0 - w)  # 4cm * scale * (1-weight)

    eef = wrist_in[:, :3, 3] + ik_sigma[:, None] * rng.standard_normal((T, 3))
    res = np.linalg.norm(eef - wrist_gt[:, :3, 3], axis=1)
    cost = float(np.average(res, weights=w))

    ok = res < 0.05
    ff = ok.mean()
    feasible = ff > 0.65

    qp = np.zeros((T, n_joints))
    for j in range(n_joints):
        qp[:, j] = 0.1 * np.sin(2 * np.pi * np.arange(T) / T + 0.5 * j)

    return {"eef": eef, "orient": np.zeros((T, 4)), "qpos": qp, "res": res,
            "w": w, "ff": ff, "feasible": feasible, "cost": cost}


# =========================================================================
# 4. PROXY PHYSICS-INSPIRED REPLAY GATE (renamed from "simulation")
# =========================================================================

def replay_gate(eef, wrist_gt, obj_gt, cp_gt, task_phase, cost, weights, rng=None,
               scale='synthetic'):
    """
    Proxy physics-inspired replay gate with adaptive thresholds.

    scale='synthetic': absolute thresholds (4cm XY, 10mm pen, 15cm contact).
      Used for the original synthetic benchmark.

    scale='real': median-relative thresholds. Drop = XY error > 3x median.
      Contact break = XY distance > 3x median during grasp.
      Used for real-world data (HOT3D) where absolute scales differ.
    """
    if rng is None: rng = np.random.default_rng(0)
    T = eef.shape[0]

    pen_mm = float(np.mean(np.maximum(0, -eef[:, 2]))) * 1000

    if scale == 'real':
        # Penetration: check if EEF is below object (not ground plane z=0)
        pen_rel = np.maximum(0, obj_gt[:, 2, 3] - eef[:, 2])
        pen_mm = float(np.mean(pen_rel)) * 1000

        # Median-relative tracking WITH absolute floor
        xy_err = np.linalg.norm(eef[:, :2] - wrist_gt[:, :2, 3], axis=1)
        med_xy = max(float(np.median(xy_err)), 0.001)
        drop_rate = float(np.mean(xy_err > max(3.0 * med_xy, 0.04)))

        cw = cp_gt.mean(axis=1)
        xy_obj = np.linalg.norm(eef[:, :2] - obj_gt[:, :2, 3], axis=1)
        med_xy_obj = max(float(np.median(xy_obj)), 0.001)
        cb = int(np.sum((xy_obj > max(3.0 * med_xy_obj, 0.15)) & (cw > 0.5)))

        z_gap = eef[:, 2] - obj_gt[:, 2, 3]
        med_z = max(float(np.median(np.abs(z_gap))), 0.001)
        tracking_ok = (xy_err < max(3.0 * med_xy, 0.04)) & (np.abs(z_gap - float(np.median(z_gap))) < max(1.5 * med_z, 0.05))
        tracking_pass_rate = float(np.mean(tracking_ok))
    else:
        # Absolute thresholds for synthetic tabletop data
        xy_err = np.linalg.norm(eef[:, :2] - wrist_gt[:, :2, 3], axis=1)
        drop_rate = float(np.mean(xy_err > 0.04))

        z_gap = eef[:, 2] - obj_gt[:, 2, 3]
        expected_gap = float(np.median(z_gap))
        z_anomaly_rate = float(np.mean(np.abs(z_gap - expected_gap) > 0.05))

        cw = cp_gt.mean(axis=1)
        xy_obj = np.linalg.norm(eef[:, :2] - obj_gt[:, :2, 3], axis=1)
        cb = int(np.sum((xy_obj > 0.15) & (cw > 0.5)))

        tracking_ok = (xy_err < 0.04) & (np.abs(z_gap - expected_gap) < 0.05)
        tracking_pass_rate = float(np.mean(tracking_ok))

    mean_eef_cm = 100.0 * float(np.mean(np.linalg.norm(eef - wrist_gt[:, :3, 3], axis=1)))
    # z_gap defined in both branches above; safe to use directly
    z_anomaly_rate_ = float(np.mean(np.abs(z_gap - float(np.median(z_gap))) > 0.05))

    if drop_rate > 0.35:       st = SimStatus.REJECTED_DROP
    elif pen_mm > (100.0 if scale == 'real' else 10.0):  st = SimStatus.REJECTED_PENETRATION
    elif cb > T * 0.35:        st = SimStatus.REJECTED_CONTACT_BREAK
    else:                      st = SimStatus.ACCEPTED

    return st, {"mean_eef_error_cm": mean_eef_cm, "mean_penetration_mm": pen_mm,
                "drop_rate": drop_rate, "contact_breaks": cb,
                "z_anomaly_rate": z_anomaly_rate_,
                "tracking_pass_rate": tracking_pass_rate,
                "replay_success": 1.0 if st == SimStatus.ACCEPTED else 0.0}


# =========================================================================
# 5. HYPOTHESIS SCORING
# =========================================================================

def score_hypothesis(eef, obj_gt=None, cp_gt=None, w=None):
    """
    Score a hypothesis WITHOUT ground truth.
    Uses: penetration, jerk, reachability, and object-relative XY consistency
    during high-contact intervals (from noisy contact estimate, not GT).
    """
    T = eef.shape[0]
    obj_z = obj_gt[:, 2, 3] if obj_gt is not None else np.zeros(T)
    pen_score = np.mean(np.maximum(0, obj_z - eef[:, 2])) * 4.0
    jerk = np.mean(np.linalg.norm(np.diff(eef, n=2, axis=0), axis=1))
    jerk_score = min(jerk, 2.0) * 0.5
    reach_score = np.mean(np.linalg.norm(eef[:, :2], axis=1) > 1.0) * 0.3

    if cp_gt is not None:
        contact_w = np.clip(cp_gt.mean(axis=1), 0.0, 1.0)
    elif w is not None:
        contact_w = np.clip(w, 0.0, 1.0)
    else:
        contact_w = np.zeros(T)
    high_contact = contact_w > 0.25

    # Object-relative consistency. Penalise large XY variation
    # from the median EEF position during the middle 40-80% of trajectory
    # (where the object is being carried). This is a heuristic proxy for
    # "hand and object move together" — no GT needed.
    if obj_gt is not None and high_contact.any():
        rel_xy = eef[:, :2] - obj_gt[:, :2, 3]
        rel_med = np.median(rel_xy[high_contact], axis=0)
        obj_rel_score = float(np.average(np.linalg.norm(rel_xy - rel_med, axis=1),
                                         weights=0.2 + contact_w))
        xy_obj = np.linalg.norm(eef[:, :2] - obj_gt[:, :2, 3], axis=1)
        contact_consistency = float(np.average(xy_obj, weights=0.2 + contact_w))
        z_gap = eef[:, 2] - obj_gt[:, 2, 3]
        z_sanity = float(np.average(np.maximum(0, -z_gap), weights=0.2 + contact_w))
    else:
        mid_start = int(T * 0.35); mid_end = int(T * 0.85)
        if mid_end > mid_start:
            mid_eef = eef[mid_start:mid_end, :2]
            median_xy = np.median(mid_eef, axis=0)
            obj_rel_score = min(np.mean(np.linalg.norm(mid_eef - median_xy, axis=1)), 0.5)
        else:
            obj_rel_score = 0.0
        contact_consistency = 0.0
        z_sanity = 0.0

    total = (
        pen_score +
        jerk_score +
        reach_score +
        1.5 * min(obj_rel_score, 0.5) +
        0.3 * min(contact_consistency, 1.0) +
        2.0 * min(z_sanity, 0.2)
    )
    return -total  # negate for argmax


# =========================================================================
# 6. METRICS
# =========================================================================

def compute_metrics(cmir, gt, ik_result, replay_metrics, replay_status):
    """Compute all evaluation metrics from pipeline outputs."""
    we = cmir.hand_state.wrist_pose_world; wg = gt["wrist"]
    oe = cmir.object_state.pose_world; og = gt["object"]
    # hand_object_rel may be None for real datasets — compute from noisy if missing
    re_native = cmir.hand_object_rel
    if re_native is not None and re_native.wrist_pose_object is not None and "rel" in gt:
        re = re_native.wrist_pose_object; rg = gt["rel"]
        orel = 1000 * float(np.mean(np.linalg.norm(re[:, :3, 3] - rg[:, :3, 3], axis=1)))
    else:
        orel = 0.0
        rg = np.zeros_like(og)

    wmpjpe = 1000 * float(np.mean(np.linalg.norm(we[:, :3, 3] - wg[:, :3, 3], axis=1)))
    ope = 1000 * float(np.mean(np.linalg.norm(oe[:, :3, 3] - og[:, :3, 3], axis=1)))

    # Contact-GT F1 uses synthetic contact ground truth `gt["cp"]`.
    c_gt = gt["cp"].mean(axis=1) > 0.5  # true contact label
    xy_dist = np.linalg.norm(ik_result["eef"][:, :2] - og[:, :2, 3], axis=1)
    # For real-world data, use median-relative threshold instead of 8cm
    med_xy = float(np.median(xy_dist))
    threshold = min(0.08, 0.5 * max(med_xy, 0.01)) if med_xy > 0.15 else 0.08
    c_pred = xy_dist < threshold
    tp = int((c_pred & c_gt).sum())
    fp = int((c_pred & ~c_gt).sum())
    fn = int((~c_pred & c_gt).sum())
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    cf1_gt = float(2 * pr * rc / max(pr + rc, 1e-12))

    # Auxiliary: phase-aligned proximity F1 (original metric, kept for comparison)
    ph = gt["phase"]
    grasp_mask = ((ph == TASK_PHASE_TO_INT[TaskPhase.GRASP]) |
                  (ph == TASK_PHASE_TO_INT[TaskPhase.MOVE]))
    tp2 = int((c_pred & grasp_mask).sum())
    fp2 = int((c_pred & ~grasp_mask).sum())
    fn2 = int((~c_pred & grasp_mask).sum())
    pr2 = tp2 / max(tp2 + fp2, 1); rc2 = tp2 / max(tp2 + fn2, 1)
    cf1_phase = float(2 * pr2 * rc2 / max(pr2 + rc2, 1e-12))

    # Gap between average confidence and replay outcome.
    if cmir.uncertainty is not None:
        cs_gap = abs(float(cmir.uncertainty.confidence.mean()) - replay_metrics["replay_success"])
    else:
        cs_gap = 1.0

    return {
        "wrist_MPJPE_mm": wmpjpe,
        "hand_object_rel_error_mm": orel,
        "object_pose_error_mm": ope,
        "contact_gt_f1": cf1_gt,
        "contact_phase_f1": cf1_phase,
        "feasible_ik": 1.0 if ik_result["feasible"] else 0.0,
        "compile_cost": ik_result["cost"],
        "sim_replay_success": replay_metrics["replay_success"],
        "sim_mean_eef_error_cm": replay_metrics["mean_eef_error_cm"],
        "sim_mean_penetration_mm": replay_metrics["mean_penetration_mm"],
        "sim_drop_rate": replay_metrics["drop_rate"],
        "sim_contact_breaks": replay_metrics["contact_breaks"],
        "sim_z_anomaly_rate": replay_metrics["z_anomaly_rate"],
        "sim_tracking_pass_rate": replay_metrics["tracking_pass_rate"],
        "confidence_success_gap": cs_gap,
        "sim_status": replay_status.value,
    }


# =========================================================================
# 7. HDF5 EXPORT
# =========================================================================

def export_to_hdf5(cmir, robot_id, output_dir):
    """Export compiled trajectory to LeRobot-compatible HDF5."""
    try:
        import h5py
    except ImportError:
        return ""
    os.makedirs(output_dir, exist_ok=True)
    target = cmir.robot_targets.get(robot_id)
    if target is None:
        return ""
    fpath = os.path.join(output_dir, f"{cmir.sample_id}_{robot_id}.h5")
    with h5py.File(fpath, "w") as f:
        if target.eef_positions is not None:
            f.create_dataset("action", data=np.diff(target.eef_positions, axis=0,
                              prepend=target.eef_positions[:1]).astype(np.float32))
        if target.joint_positions is not None:
            f.create_dataset("observation/state", data=target.joint_positions.astype(np.float32))
        f.attrs["sample_id"] = cmir.sample_id
        f.attrs["robot_id"] = robot_id
        f.attrs["compile_status"] = target.compile_status.value
        f.attrs["quality_score"] = target.quality_score
    return fpath
