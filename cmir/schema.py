"""
CMIR: Canonical Motion Intermediate Representation
Schema definition and Python bindings.
Version: 1.0.0
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import json
import numpy as np

CMIR_SCHEMA_VERSION = "1.0.0"

class UncertaintyTier(str, Enum):
    OBSERVED_METRIC = "observed_metric"
    OBSERVED_RELATIVE = "observed_relative"
    COMPLETED_HYPOTHESIS = "completed_hypothesis"
    INVALID_FOR_CONTROL = "invalid_for_control"

class TaskPhase(str, Enum):
    REACH = "reach"
    PRE_GRASP = "pre_grasp"
    GRASP = "grasp"
    MOVE = "move"
    RELEASE = "release"

# Integer codes for numpy array storage
TASK_PHASE_INT = {
    0: TaskPhase.REACH,
    1: TaskPhase.PRE_GRASP,
    2: TaskPhase.GRASP,
    3: TaskPhase.MOVE,
    4: TaskPhase.RELEASE,
}
TASK_PHASE_TO_INT = {v: k for k, v in TASK_PHASE_INT.items()}

class CompileStatus(str, Enum):
    PENDING = "pending"
    FEASIBLE = "feasible"
    INFEASIBLE_IK = "infeasible_ik"
    JOINT_LIMIT = "joint_limit"
    SELF_COLLISION = "self_collision"
    UNREACHABLE = "unreachable"

class SimStatus(str, Enum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED_DROP = "rejected_drop"
    REJECTED_PENETRATION = "rejected_penetration"
    REJECTED_CONTACT_BREAK = "rejected_contact_break"

@dataclass
class ProvenanceEnvelope:
    """Metadata about data origin, licensing, and processing history."""
    source_uri: str
    license_class: str
    download_date: str
    terms_version: str
    content_hash: Optional[str] = None
    human_curated: bool = False

@dataclass
class CameraTrajectory:
    """World-frame camera poses over time."""
    poses_world: np.ndarray  # (T, 4, 4) or None
    def to_list(self):
        return self.poses_world.tolist() if self.poses_world is not None else None

@dataclass
class ObjectState:
    """Object 6DoF pose and mesh reference."""
    pose_world: np.ndarray      # (T, 4, 4)
    mesh_id: str
    category: str = "rigid"
    def to_list(self):
        return self.pose_world.tolist() if self.pose_world is not None else None

@dataclass
class HandState:
    """Hand pose (wrist + fingers) over time."""
    wrist_pose_world: np.ndarray   # (T, 4, 4)
    mano_params: Optional[np.ndarray] = None  # (T, 61) if available
    hand_side: str = "right"
    def to_list(self):
        return self.wrist_pose_world.tolist() if self.wrist_pose_world is not None else None

@dataclass
class HandObjectRel:
    """Hand poses expressed in the object frame, independent of robot embodiment."""
    wrist_pose_object: np.ndarray  # (T, 4, 4)
    fingertip_positions_object: Optional[np.ndarray] = None  # (T, 5, 3)
    def to_list(self):
        return self.wrist_pose_object.tolist() if self.wrist_pose_object is not None else None

@dataclass
class ContactEstimate:
    """Per-finger contact probabilities over time."""
    contact_prob: np.ndarray  # (T, n_fingers) in [0,1]
    contact_force_est: Optional[np.ndarray] = None  # (T, n_fingers)
    def to_list(self):
        return self.contact_prob.tolist() if self.contact_prob is not None else None

@dataclass
class VisibilityMask:
    """What was actually observed vs imputed."""
    mask: np.ndarray  # (T, n_channels) boolean
    channel_names: list = field(default_factory=lambda: [
        "wrist", "fingers", "object", "camera"
    ])

@dataclass
class UncertaintyEstimate:
    """Continuous per-channel confidence [0,1] over time."""
    confidence: np.ndarray  # (T, n_channels)
    tier: UncertaintyTier = UncertaintyTier.OBSERVED_METRIC
    channel_names: list = field(default_factory=lambda: [
        "wrist", "fingers", "object", "camera"
    ])

@dataclass
class MotionHypothesis:
    """A completed motion trajectory for occluded spans."""
    hypothesis_id: int = 0
    wrist_pose_world: Optional[np.ndarray] = None
    object_pose_world: Optional[np.ndarray] = None
    hand_object_rel: Optional[np.ndarray] = None
    completion_method: str = "spline"
    completion_score: float = 0.0

@dataclass
class RobotTarget:
    """Compiled robot-specific targets."""
    robot_id: str
    eef_positions: np.ndarray = None      # (T, 3) or (T, n_eef, 3)
    eef_orientations: np.ndarray = None   # (T, 4) quaternions
    joint_positions: Optional[np.ndarray] = None
    grasp_aperture: Optional[np.ndarray] = None
    compile_status: CompileStatus = CompileStatus.PENDING
    compile_cost: float = 0.0
    sim_status: SimStatus = SimStatus.PENDING
    quality_score: float = 0.0
    failure_flags: list = field(default_factory=list)

@dataclass
class CMIRSample:
    """Top-level CMIR container for one egocentric hand-object sequence."""
    # Identifiers
    sample_id: str
    dataset_name: str
    sequence_id: str
    clip_range: tuple  # (start_frame, end_frame)
    cmir_version: str = CMIR_SCHEMA_VERSION

    # Provenance
    provenance: Optional[ProvenanceEnvelope] = None

    # Core signals
    camera: Optional[CameraTrajectory] = None
    object_state: Optional[ObjectState] = None
    hand_state: Optional[HandState] = None

    # Object-centric signals
    hand_object_rel: Optional[HandObjectRel] = None
    contact: Optional[ContactEstimate] = None

    # Observability
    visibility: Optional[VisibilityMask] = None
    uncertainty: Optional[UncertaintyEstimate] = None

    # Multi-hypothesis completion
    hypotheses: list = field(default_factory=list)  # list[MotionHypothesis]

    # Task structure
    task_phase: Optional[np.ndarray] = None  # (T,) int with TaskPhase values

    # Compiled robot targets
    robot_targets: dict = field(default_factory=dict)  # robot_id -> RobotTarget

    # Acceptance metadata
    quality_score: float = 0.0
    compile_status: CompileStatus = CompileStatus.PENDING
    sim_status: SimStatus = SimStatus.PENDING

    # Timestamps
    created_at: str = ""
    processed_at: str = ""
    frame_count: int = 0

    def to_dict(self, include_arrays: bool = False) -> dict:
        """Serialize to lightweight dict (arrays elided unless requested)."""
        d = {
            "sample_id": self.sample_id,
            "dataset_name": self.dataset_name,
            "sequence_id": self.sequence_id,
            "clip_range": list(self.clip_range),
            "cmir_version": self.cmir_version,
            "provenance": {
                "source_uri": self.provenance.source_uri,
                "license_class": self.provenance.license_class,
            } if self.provenance else None,
            "uncertainty_tier": self.uncertainty.tier.value if self.uncertainty else None,
            "quality_score": self.quality_score,
            "compile_status": self.compile_status.value,
            "sim_status": self.sim_status.value,
            "frame_count": self.frame_count,
            "num_hypotheses": len(self.hypotheses),
        }
        if include_arrays:
            d["camera_poses"] = self.camera.to_list() if self.camera else None
            d["object_poses"] = self.object_state.to_list() if self.object_state else None
            d["wrist_poses"] = self.hand_state.to_list() if self.hand_state else None
            d["hand_object_rel"] = self.hand_object_rel.to_list() if self.hand_object_rel else None
            d["contact_prob"] = self.contact.to_list() if self.contact else None
            d["visibility_mask"] = self.visibility.mask.tolist() if self.visibility else None
            d["confidence"] = self.uncertainty.confidence.tolist() if self.uncertainty else None
        return d


# JSON Schema for validation and documentation
CMIR_JSON_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://ego2robot.org/cmir-v1.schema.json",
    "title": "CMIR v1.0.0",
    "description": "Canonical Motion Intermediate Representation for egocentric hand-object to robot compilation",
    "type": "object",
    "required": ["sample_id", "dataset_name", "sequence_id", "cmir_version"],
    "properties": {
        "sample_id": {"type": "string", "description": "Unique sample identifier"},
        "dataset_name": {"type": "string", "enum": ["HOT3D", "H2O", "ARCTIC", "synthetic"]},
        "sequence_id": {"type": "string"},
        "clip_range": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "integer"}},
        "cmir_version": {"type": "string", "pattern": "^\\d+\\.\\d+\\.\\d+$"},
        "uncertainty_tier": {"type": "string", "enum": [t.value for t in UncertaintyTier]},
        "provenance": {"$ref": "#/definitions/Provenance"},
    },
    "definitions": {
        "Provenance": {
            "type": "object",
            "properties": {
                "source_uri": {"type": "string"},
                "license_class": {"type": "string"},
                "download_date": {"type": "string", "format": "date"},
                "terms_version": {"type": "string"},
            }
        }
    }
}
