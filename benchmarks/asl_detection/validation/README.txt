Frozen synthetic ASL validation suite

24 paired cases: twelve 5-sign cases (60s each) and twelve 10-sign cases (120s each).
Each case has matching control and mixed streams: 48 streams, 36 minutes per condition,
72 evaluated minutes, and 180 target occurrences per condition. Paired occurrences and
reused source performances are not independent samples.

Generated landmarks, demonstrations and interactive previews:
  runs/asl_detection/validation/streams/
Open the overview:
  open runs/asl_detection/validation/streams/index.html

Source splits and audit: benchmarks/asl_detection/source_splits/. Only its validation sources are used.
The original benchmarks/asl_detection/archive/validation_pilot/ and runs/asl_detection/archive/validation_pilot/suite_s0/ remain unchanged.
The current suite was generated separately, rather than appended to the original six cases.

Selection
  5-way: choose twelve of eighteen eligible directed demo/stream person pairings, maximizing
    balanced stream-person case counts, then balanced demo-person counts, then shared-sign counts.
    Exact ties use lexicographic order. All five validation people supply stream performances.
  10-way: all twelve eligible directed pairings. Only P21/P26/P39 have enough validation signs
    to supply ten distinct targets plus four distinct unregistered signs. Each supplies four cases.
  Cases alternate 5-way/10-way in suite.json's case_order, with fixed seeds 0 through 23.
  Across that order, prefer less-used target/distractor signs, then person/sign/role uses;
    prefer less-used ASL recordings, with seeded tie breaking. Demos must satisfy the existing
    70% hand-presence rule. Stream signs are not filtered by tracking quality.
  Unregistered means outside that case's registered vocabulary; a sign may be a target in another case.
  NOG crops use independent case seeds and never overlap source frames within one stream.
    Cross-case reuse is allowed and measured. No model scores influence case or source selection.

Assembly
  Target rate: five events/minute. Mixed adds two unregistered signs/minute by replacing
    duration-matched NOG; target performances, demonstrations, timing and total duration match control.
  One adjacent target pair per case has a 0.3s annotation-to-annotation gap; remaining gaps are sparse.
  Each replacement clip has at least five seconds to the nearest target clip on either side.
    This covers the default TCN's roughly 4.2s history as well as the Conv window cap; the TCN
    detection/training adapters still require implementation/verification before comparison.
  Coordinates and tracking gaps are copied exactly. Only idle edges at the adjacent target pair
    are shortened. There is no interpolation, smoothing, invented padding, or within-stream reuse.

Files
  suite.json: frozen case identities/order, settings, per-case hashes, pairing rules, sign/person
    coverage, tracking diagnostics and source-usage summary.
  cases/<case>/case_manifest.json: original construction recipe, demonstrations, target vocabulary,
    source segment/frame mappings, replacement slots, settings and source/output/code hashes.
  cases/<case>/stream_annotations.csv: reference activity/sign labels, stream intervals and source
    mappings. Start is included; end is excluded; frame rate is 30fps.
    part is a zero-based inserted-segment index within that case and condition. Several intervals
    can belong to one segment (idle/sign/idle); indices restart in each condition.
  source_usage.csv: per-recording exact source-frame reuse, collapsing intentional paired sharing.
  report.txt: readable inventory, coverage, retained low-tracking targets, and reuse totals.
  verification.json: reproducibility, source integrity, target-context isolation and review checks.
  Actual landmark arrays, demonstration copies and previews remain under git-ignored runs/.

Regenerate the entire suite into a NEW directory with unchanged code and source data:
  .venv/bin/python -m gesture.data.synthetic_suite --layout expanded --seed 0 --out runs/asl_detection/validation/streams_regenerated
Compare generated suite.json, case manifests and annotations against this frozen metadata.
The full suite order matters: coverage selection depends on previous cases. A single case's seed
alone is insufficient to reproduce its coverage-based selections; its manifest records all inputs.
Code hashes change across generator revisions. Never overwrite frozen metadata or generated suites.

Use
  These are development validation data for choosing thresholds and configurations, not test results.
  Re-score each existing checkpoint into a new results directory and select one threshold per model
    across the suite under the existing FP/min budgets. Report both conditions and vocabulary sizes.
  The current continuous evaluator supports window-based models; these artifacts do not establish
    support for the TCN adapter. Source annotations and hard joins retain the existing limitations.
