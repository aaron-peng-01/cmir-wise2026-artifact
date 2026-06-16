"""Minimal CMIR compiler demo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import generate_hypotheses, generate_synthetic_sequence, ik_solve, replay_gate


def main() -> None:
    cmir, gt = generate_synthetic_sequence(
        task_name="pick_lift_place",
        n_frames=120,
        noise_level=0.005,
        occlusion_ratio=0.25,
        seed=7,
    )

    hypotheses = generate_hypotheses(cmir, n_hypotheses=3, seed=17)
    wrist_hypothesis, hypothesis_score = hypotheses[0]

    ik = ik_solve(
        wrist_in=wrist_hypothesis,
        wrist_gt=gt["wrist"],
        cp_obs=cmir.contact.contact_prob,
        cf=cmir.uncertainty.confidence,
        vi=cmir.visibility.mask,
        n_joints=7,
        use_weights=True,
        use_contact=True,
        is_oracle=False,
    )

    status, metrics = replay_gate(
        eef=ik["eef"],
        wrist_gt=gt["wrist"],
        obj_gt=gt["object"],
        cp_gt=gt["cp"],
        task_phase=gt["phase"],
        cost=ik["cost"],
        weights=ik["w"],
    )

    summary = {
        "sample_id": cmir.sample_id,
        "uncertainty_tier": cmir.uncertainty.tier.value,
        "hypothesis_score": round(float(hypothesis_score), 6),
        "ik_feasible": bool(ik["feasible"]),
        "replay_status": status.value,
        "metrics": {
            "replay_success": metrics["replay_success"],
            "mean_eef_error_cm": round(float(metrics["mean_eef_error_cm"]), 4),
            "drop_rate": round(float(metrics["drop_rate"]), 4),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

