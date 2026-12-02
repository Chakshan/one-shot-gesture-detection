ASL gesture-detection benchmark

Current specifications (committed metadata)
  source_splits/: the frozen source audit and train/validation/test assignments.
    The five original audit files are preserved byte for byte. This directory applies to all splits.
  validation/: the current 24-case synthetic validation suite: case manifests, stream annotations,
    coverage/reuse report and construction verification. This is development validation data.
  archive/validation_pilot/: metadata for the original six-case validation pilot.
  test/: will be added when a test suite has been generated and frozen; no test suite exists yet.

Generated data and results (git-ignored)
  runs/asl_detection/validation/streams/: current landmark streams, demonstrations and animated previews.
  runs/asl_detection/validation/evaluations/conv_seed0/: seven-model comparison, thresholds, scores and reports.
  runs/asl_detection/archive/validation_pilot/: original generated examples, six-case suite and diagnostics.
  runs/asl_detection/archive/evaluation_cpu_attempt/: incomplete CPU attempt superseded by the completed GPU run.
  Model training runs and checkpoints keep their existing locations; evaluation plans record their exact hashes.

Open the current streams:
  open runs/asl_detection/validation/streams/index.html
Open the current model comparison:
  open runs/asl_detection/validation/evaluations/conv_seed0/report.html

Generate the current layout into a NEW directory:
  .venv/bin/python -m gesture.data.synthetic_suite --layout expanded --seed 0 --out runs/asl_detection/validation/streams_regenerated
Evaluate a model into a NEW results directory:
  .venv/bin/python -m gesture.synthetic_suite_detection --suite runs/asl_detection/validation/streams --run <training-run> --out runs/asl_detection/validation/evaluations/<experiment>

Source paths default to benchmarks/asl_detection/source_splits/. Override with --source-splits;
the previous --protocol option remains an alias. Suite generation still offers the explicit
--layout pilot option for reproducing the archived six-case experiment.

Folder names describe purpose, not revisions. Existing suites are frozen: do not overwrite their
contents. Archive a superseded suite under a descriptive name if its scientific definition changes.
Internal schema identifiers and historical provenance fields remain intact to preserve hashes.

Historical paths under protocols/ and runs/asl_synthetic_v1/ or runs/asl_synthetic_v2/ are
compatibility symlinks. Saved plans, reports, checkpoints and source snapshots keep their original
path strings and hashes. Use the canonical paths above for new work. Historical source-code cache
guards still reject source revisions that differ; directory aliases do not bypass those checks.
