"""Coverage-based ASL selection for expanded suites, independent of model scores."""

from collections import Counter


class SelectionHistory:
    """Prefer less-used signs and recordings across cases; randomize exact ties.

    Counts collapse the control/mixed sharing. Stream tracking quality is never
    consulted. The caller observes a case only after it has been written successfully.
    """

    def __init__(self):
        self.target_signs = Counter()
        self.distractor_signs = Counter()
        self.person_signs = Counter()
        self.recordings = Counter()

    def labels(self, available, count, person, role, rng):
        counts = self.target_signs if role == "target" else self.distractor_signs
        shuffled = rng.permutation(sorted(available)).tolist()
        ranked = sorted(shuffled, key=lambda code: (counts[code], self.person_signs[person, code, role]))
        return ranked[:count]

    def recording(self, rows, rng):
        shuffled = [rows[int(i)] for i in rng.permutation(len(rows))]
        return min(shuffled, key=lambda row: self.recordings[row["video"]])

    def observe(self, manifest, sources):
        videos = {d["video"] for d in manifest["demonstrations"]}
        for part in manifest["streams"]["mixed"]:
            if part["dataset"] != "asl":
                continue
            videos.add(part["video"])
            rec = sources.get("asl", part["video"])
            code = next(str(code) for code in rec.labels if code != "A00")
            role = part["kind"]
            counts = self.target_signs if role == "target" else self.distractor_signs
            counts[code] += 1
            self.person_signs[rec.subject, code, role] += 1
        self.recordings.update(videos)
