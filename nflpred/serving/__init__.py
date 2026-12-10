"""Phase 3 serving layer: everything that touches files or the clock (snapshots, artifact registry, the run orchestration).

The pure rules live in `nflpred.predictions` (status, guard, artifact, engine), which the Phase 2 contract tests keep free of I/O.
This package is the only place that reads a snapshot or the model registry for a prediction; it never scores a reserved window.
"""
