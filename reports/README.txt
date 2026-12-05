ASL detection results

Separate classification accuracy tables and plots are also available:
  open runs/asl_classification/reports/index.html
  .venv/bin/python -m gesture.classification_report
Edit reports/asl_classification.json for their presentation. Task definitions,
eligibility, checkpoints and per-query outputs: benchmarks/asl_classification/README.txt.
Classification scores localized sign windows; detection evaluates continuous streams.

Open the current report from the repository root:
  open runs/asl_detection/reports/index.html

Regenerate tables and figures from saved results (no inference or training):
  .venv/bin/python -m gesture.detection_report

Files to edit
  reports/asl_detection.json: table columns, order, labels, precision, filters,
    figure sizes, colors, font size and export formats.
  benchmarks/asl_detection/runs.json: canonical locations of training and
    evaluation artifacts. Add a record here when adding a new experiment.
  src/gesture/detection_report.py: aggregation, rendering and figure code.

The main table contains TEST metrics only. Validation has its own table.
An appendix contains the full seed-0 NOG background-weight grid. All use the
budget_0.5 policy: thresholds selected to maximize validation recall subject to
0.5 FP/total-stream-minute, then applied unchanged to test. Actual test FP/min
can exceed this ceiling. These four configurations were declared for repeats
using validation evidence; do not choose a different winner using test results.

Changing presentation
  column_sets.detection controls the shared columns for all three tables.
  Reorder or remove entries, change label/decimals, or set spread=false to show
  means alone. For a table-specific layout, replace its columns string with a
  list of column definitions. Available numeric keys:
    recall, precision, f1, false_positives_per_minute, true_positives,
    false_positives, misses, minutes, threshold, timing_median_s.
  Metadata keys include architecture, background_weight, negative_policy,
  configuration and n (completed training seeds).
  Formats: text, number, percent (multiplies proportions by 100).

  Table filters select one split, policy, vocabulary group and condition.
  Examples: group=5way or 10way; condition=control or mixed; policy=max_f1
  (maximum VALIDATION F1). A list matches any listed value. Aggregation rejects
  mixed evaluation slices or duplicate seeds instead of pooling them together.
  A new figure using another configuration also needs its label and color.

Interpreting variability and completeness
  Four selected configurations have training seeds 0, 1 and 2 planned.
  Incomplete rows show 1/3 or 2/3. Means and sample SD use completed seeds only;
  no SD is shown at n=1. SD describes training-seed variation on the SAME
  footage; it is not a confidence interval or additional independent exposure.
  DTW is one seed-independent baseline and is never repeated across seeds.
  The validation-to-test figure uses only seeds completed on BOTH splits for
  each configuration, even if another seed has completed validation alone.
  Timing is the detection offset from the annotated target end (seconds),
  conditional on detection; a negative value means detection before the end.
  If any seed has undefined timing, its aggregate timing is undefined too.

Generated outputs in runs/asl_detection/reports/ (git-ignored)
  index.html: readable tables, figures and completion status.
  main_test.*, validation.*, seed0_grid.*: CSV, Markdown and LaTeX tables.
    LaTeX uses booktabs (\usepackage{booktabs}).
  recall_fp.*: actual test FP/min versus recall, with individual seeds and means.
  validation_test.*: matched-seed validation/test comparison.
    Figures export PNG, PDF and SVG. Error bars show sample SD when available.
  measurements.csv: full-precision per-seed metrics for all available policies,
    vocabulary sizes and conditions, including validation-only ablations.
  summary.json: numeric seed summaries, provenance, missing artifacts and status.
  presentation.json, runs.json: exact configuration and registry used to render.

The generator checks suite hashes and each test result's threshold certificate,
including its validation result hashes and unchanged thresholds. It never
selects a test threshold or reads scores for another sweep. Missing evaluations
are pending; corrupt existing artifacts fail explicitly.

Automatic updates while the batch runs:
  .venv/bin/python -m gesture.detection_report --watch
This checks for new results and presentation edits every 30 seconds, and exits
after the batch completes, stops or fails. Refresh the browser to see updates.
The launched watcher writes watcher.log and watcher.json in the output folder.
After the batch finishes, rerun the ordinary command for formatting changes.

Directory organization
  runs/asl_detection/training/{conv_seed0,dual_shape_seed0,repeatability}/
  runs/asl_detection/validation/{streams,evaluations}/
  runs/asl_detection/test/{streams,evaluations}/
  runs/asl_detection/reports/
  runs/asl_detection/archive/: earlier ASL detection diagnostics.
  runs/archive/: older unrelated/historical training and generated artifacts.

The runs root has README.txt and index.html entry points. Cleanup relocated
older runs without deleting checkpoints. runs/archive/inventory.json records
those moves. Stored historical plans keep original path strings; use the
committed registry for current locations. No compatibility links are created.
