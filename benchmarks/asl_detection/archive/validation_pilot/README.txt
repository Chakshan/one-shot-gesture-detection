Archived six-case ASL validation pilot

This directory preserves the selected cases, source frame mappings, annotations, hashes, and source reuse report.
Generated landmark arrays, demonstration copies, and HTML previews live in runs/asl_detection/archive/validation_pilot/suite_s0/.
These metadata files are intended to be committed; generated arrays and results remain under git-ignored runs/.

Files
  suite.json: case order, signer pairs, vocabularies, case-manifest hashes, rules and source reuse.
  cases/<case>/case_manifest.json: construction recipe for the paired control/mixed streams,
    including demonstrations, registered signs, source clips and frame ranges, replacement slots,
    generation settings and source/output integrity hashes. Actual landmarks are stored separately.
  cases/<case>/stream_annotations.csv: reference labels and their positions in each resulting stream,
    with source-recording/frame mappings. Model predictions are written only to evaluation outputs.
  source_usage.csv: exact source-frame reuse across cases, collapsing intentional paired sharing.
  report.txt: readable case inventory and source-usage totals.

Annotation columns
  condition: control or mixed.
  part: zero-based index of an inserted source segment in that case and condition's manifest.
    One segment may contain idle/gesture/idle intervals, so multiple annotation rows can share it.
    Part indices restart per stream; matching numbers across conditions need not mean identical clips.
  activity: target, distractor, nog or idle; label: the source sign code, NOG or A00 (idle).
  start/end: synthetic-stream frame interval, with start included and end excluded, at 30 fps.
  dataset/source_video/source_subject: source identity; source_start/source_end: original frame interval.

To regenerate into a NEW directory using the current source data and generator:

.venv/bin/python -m gesture.data.synthetic_suite --layout pilot --out runs/asl_detection/archive/validation_pilot/reproduced

Compare the selected source ranges, demonstrations, vocabularies, annotations and output_sha256
values with these frozen cases. Code-provenance hashes change when generator/preview code changes,
so regenerated metadata need not be byte-identical across code revisions. Two runs using the same
code and inputs are checked for byte-identical output by the tests.

Filename migration
  case_manifest.json was originally named example.json; stream_annotations.csv was timeline.csv.
  This directory was renamed without changing case-manifest contents, annotation rows, selected
  sources or generated landmark hashes. suite.json now calls its per-case hash case_manifest_sha256.
  Original suite.json SHA-256: 49613f7451ddfbd746295f5f7a7a7b648f881c86bbe35e4f57aafd9a31854731.
  Stored code hashes describe the original generation revision and were deliberately retained.
  Current tools accept only case_manifest.json, stream_annotations.csv and current hash fields.
  Existing generated suites, saved reports and overnight source snapshots are left unchanged.
  Evaluation caches require identical code fingerprints; evaluate into a new directory after code
  changes rather than editing old cache metadata. Original generated runs are historical records.

The cases are development validation data. No test subjects or test sign pool are used.
Each case has matching control and mixed streams; reuse across cases is explicit in source_usage.csv.
