# Artifact Scope

Included:

- CMIR Python data classes and JSON Schema metadata.
- Core compiler utilities:
  - synthetic CMIR sample generation;
  - spline and object-relative occlusion completion;
  - confidence-weighted IK;
  - hypothesis scoring;
  - replay-quality gating;
  - optional HDF5 export helper.
- A minimal runnable synthetic demo.

Excluded:

- Raw HOT3D/H2O data.
- Dataset caches and converted pose dumps.
- Large-scale experiment runners and intermediate result tables.
- Paper build artifacts and temporary figures.
- Internal tuning notes.

The excluded files are either governed by third-party data terms, too large for
a compact artifact, or specific to local experiment management.

