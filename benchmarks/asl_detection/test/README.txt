Held-out synthetic ASL test suite

24 paired cases: twelve five-sign cases (60s each) and twelve ten-sign cases (120s each).
48 streams, 36 minutes per condition, 72 evaluated minutes, 180 target occurrences per condition.
All 50 test signs are represented, using 180 distinct target recordings. Each of the six test
people supplies two demonstration cases and two stream cases per vocabulary size.

Only reserved test sources from ../source_splits/ are used. Training/validation/test subjects,
recordings and ASL sign families are disjoint. Stream tracking gaps are retained. Demos obey the
existing presence rule; NOG crops are disjoint within each stream. Across-case reuse is measured.
The control/mixed pair shares target performances and background outside replacement slots.
One target pair has a 0.3s gap; distractor replacements have five-second target isolation buffers.

Generation was fixed before model scoring: expanded layout, seed 1000, coverage-based selections.
Perfectly balanced signer pairings use an exact dynamic program with the same common-sign and
lexicographic tie rules as validation, avoiding enumeration of 30-choose-12 candidate pairings.
See ../experiment.json for the declared architectures, background weights, seeds and selection rules.

Frozen files
  suite.json: selected cases/order, per-case hashes, rules, coverage and reuse totals.
  cases/<case>/case_manifest.json: exact source ranges, demonstrations and integrity hashes.
  cases/<case>/stream_annotations.csv: reference activities, frame intervals and source mappings.
  source_usage.csv, report.txt: source reuse and coverage; paired footage is counted explicitly.
  verification.json: source separation, byte-identical reproduction and target-context checks.

Generated streams/previews:
  runs/asl_detection/test/streams/
Open:
  open runs/asl_detection/test/streams/index.html
Model comparison, including validation and actual test FP/min at identical thresholds:
  open runs/asl_detection/test/evaluations/seed0/report.html
Per-model threshold certificates, raw scores, event attribution and reports are stored below
  runs/asl_detection/test/evaluations/seed0/models/
Regenerate into a NEW directory using the same sources and code:
  .venv/bin/python -m gesture.data.synthetic_suite --split test --layout expanded --seed 1000 --out runs/asl_detection/test/streams_regenerated

Test evaluation uses saved validation thresholds without a sweep or model selection on test:
  .venv/bin/python -m gesture.test_detection export --run <training-run-directory> --validation-results <validation-results-directory> --out <thresholds.json>
  .venv/bin/python -m gesture.test_detection evaluate --run <training-run-directory> --thresholds <thresholds.json> --suite runs/asl_detection/test/streams --out <test-results-directory>
Certificates bind thresholds to a selected checkpoint, source assignments, scoring rules and
inference code. The actual test FP/min may exceed the validation budget and is reported unchanged.
All planned configurations are reported; later configuration choices use validation results.
Original tracking gaps remain part of the headline evaluation: 21 of 180 target performances
fall below the demonstration-quality presence threshold and were retained as stream targets.
