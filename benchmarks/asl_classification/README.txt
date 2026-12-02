Held-out ASL classification benchmark

experiment.json fixes the existing standard classification task definitions:
  - 5-, 10- and 20-way, one support and one query per sign per episode.
  - 500 deterministic episodes for each vocabulary size, shared by all models.
  - Support and matching query come from different held-out people.
  - The 50 test signs and six test people come from the frozen ASL source audit
    in benchmarks/asl_detection/source_splits/; source hashes are verified.
  - Supports require >=70% hand presence; queries require >=50% over the recent
    second. These are standard sampler eligibility rules, so classification
    accuracy is conditional on eligible sign windows. No tracking interpolation.
  - No training augmentation, background windows, persistence or rejection.

An episode gives one demo for each candidate sign. Each query is assigned the
label of its nearest demo embedding (top-1 accuracy); DTW uses the same windows
and chooses the demo with the lowest distance. Chance is 20%, 10% and 5%.

Windows follow the established standard sampler: they end at the annotated sign
end. The support's annotated duration x 1.25, capped at 3 seconds, determines
both that support's window length and its matching query's window length. Thus
this scores classification of localized sign windows, not searching a continuous
stream. It does not measure false-positive rate, gesture boundaries or rejection.

The models come from benchmarks/asl_detection/runs.json. The classification
evaluator uses the exact validation-selected checkpoint recorded by detection;
it never selects or tunes on classification test accuracy. Mixed-negative
validation-only ablations use their already-selected validation checkpoint too.
TCN remains deferred; only the models in the current registry are evaluated.

Generated artifacts (git-ignored)
  runs/asl_classification/experiment.json: exact task specification.
  runs/asl_classification/tasks.json: each episode's sign list, support/query
    video, window end and duration; set definitions and distinct-pair coverage.
  runs/asl_classification/evaluations/<model>/predictions.csv: one row per query,
    including nearest label, own distance and nearest other distance.
  runs/asl_classification/evaluations/<model>/summary.json: per-task accuracy,
    correct/query counts, distinct pairs, checkpoint, episode and code hashes.
  runs/asl_classification/evaluations/dtw/: one seed-independent DTW reference.
  runs/asl_classification/reports/: tables, plots and machine-readable metrics.
  runs/asl_classification/status.json, worker.log: background evaluation status.

Evaluate all completed models once (CPU, at most two Torch threads):
  .venv/bin/python -m gesture.encoder.classification
Evaluate existing models and automatically include the ongoing training batch:
  .venv/bin/python -m gesture.encoder.classification --watch
Only one evaluator should run per output directory. The launched worker already
runs with --watch; no second launch is needed. It exits after the training batch
finishes, stops or fails. An interrupted evaluation leaves atomic completed model
outputs reusable by the same code/task definition. Incomplete model outputs are
not published as completed evaluations.

Regenerate only presentation, with no new inference:
  .venv/bin/python -m gesture.classification_report
Open:
  open runs/asl_classification/reports/index.html

Edit reports/asl_classification.json for table columns, labels, precision, figure
sizes, colors and PNG/PDF/SVG export choices. main_test contains means and sample
SD over completed training seeds of the four preselected configurations, plus
DTW. all_models contains every completed checkpoint individually, including the
full background-weight grid and mixed-negative runs. The background-weight figure
uses seed 0 only, so it is not confused with the selected repeatability experiment.

Every model and seed sees the same held-out episodes. The 500 episodes reuse a
limited set of recordings and support/query pairs: they are not 500 independent
people or independent datasets. Reported SD is across TRAINING seeds, with no SD
at n=1; it is not a confidence interval. The main table labels incomplete seed
counts (1/3, 2/3). No repeated DTW seed or fabricated error bar is introduced.
