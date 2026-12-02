ASL gesture-detection benchmark

Current specifications (committed metadata)
  source_splits/: the frozen source audit and train/validation/test assignments.
    Frozen assignments and source inventories apply to all splits.
  validation/: the current 24-case synthetic validation suite: case manifests, stream annotations,
    coverage/reuse report and construction verification. This is development validation data.
  archive/validation_pilot/: metadata for the original six-case validation pilot.
  test/: the held-out 24-case test suite; reserved test sources and fixed validation thresholds.
  experiment.json: architectures, background weights, seeds and selection rules declared before test scoring.

Generated data and results (git-ignored)
  runs/asl_detection/validation/streams/: current landmark streams, demonstrations and animated previews.
  runs/asl_detection/validation/evaluations/conv_seed0/: seven-model comparison, thresholds, scores and reports.
  runs/asl_detection/training/dual_shape_seed0/: four NOG-only training jobs, using an immutable source snapshot.
  runs/asl_detection/test/streams/: held-out streams, demonstrations and previews.
  runs/asl_detection/test/evaluations/seed0/: fixed-threshold Conv/Dual-shape comparison, certificates and scores.
  runs/asl_detection/archive/validation_pilot/: original generated examples, six-case suite and diagnostics.
  runs/asl_detection/archive/evaluation_cpu_attempt/: incomplete CPU attempt superseded by the completed GPU run.
  Model training runs and checkpoints keep their existing locations; evaluation plans record their exact hashes.

Open the current streams:
  open runs/asl_detection/validation/streams/index.html
Open the current model comparison:
  open runs/asl_detection/validation/evaluations/conv_seed0/report.html
Open the held-out test comparison:
  open runs/asl_detection/test/evaluations/seed0/report.html

Generate the current layout into a NEW directory:
  .venv/bin/python -m gesture.data.synthetic_suite --layout expanded --seed 0 --out runs/asl_detection/validation/streams_regenerated
Evaluate a model into a NEW results directory:
  .venv/bin/python -m gesture.synthetic_suite_detection --suite runs/asl_detection/validation/streams --run <training-run> --out runs/asl_detection/validation/evaluations/<experiment>

Source paths default to benchmarks/asl_detection/source_splits/. Override with --source-splits.
Suite generation also offers --layout pilot to generate a six-case example in the current file format.

Folder names describe purpose, not revisions. Existing suites are frozen: do not overwrite their
contents. Archive a superseded suite under a descriptive name if its scientific definition changes.
Internal schema identifiers and historical provenance fields remain intact to preserve hashes.

Tools accept only the canonical paths, metadata filenames and command-line options described above.
Archived runs retain their original path strings and source snapshots as historical records; they
are not rewritten or supported through compatibility links or legacy metadata readers.
