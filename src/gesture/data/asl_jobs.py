"""Build the extraction job list for ASL Citizen from the zip's split CSVs and ASL-LEX sign types.
priority 0 = one-handed signs (ASL-LEX SignType.2.0 == OneHanded), 1 = all others (incl. no ASL-LEX entry).
SIGNDATA_CSV is ASL-LEX 2.0's signdata.csv.
Usage: asl_jobs.py ZIP SIGNDATA_CSV OUT_CSV"""
import csv, io, sys, zipfile
from collections import Counter
z = zipfile.ZipFile(sys.argv[1])
sign_type = {r["Code"]: r["SignType.2.0"] for r in csv.DictReader(open(sys.argv[2], encoding="utf-8", errors="replace"))}
members = {n for n in z.namelist() if n.endswith(".mp4")}
rows, missing = [], []
for split in ("train", "val", "test"):
    for r in csv.DictReader(io.TextIOWrapper(z.open(f"ASL_Citizen/splits/{split}.csv"), encoding="utf-8")):
        member = f"ASL_Citizen/videos/{r['Video file']}"
        if member not in members:
            missing.append(member); continue
        st = sign_type.get(r["ASL-LEX Code"], "")
        rows.append(dict(member=member, split=split, gloss=r["Gloss"], participant=r["Participant ID"],
                         asl_lex_code=r["ASL-LEX Code"], sign_type=st, priority=0 if st == "OneHanded" else 1))
with open(sys.argv[3], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} jobs; {len(missing)} listed videos missing from the zip; {len(members) - len(rows)} zip videos in no split")
print("by split:", Counter(r["split"] for r in rows))
print("by sign type:", Counter(r["sign_type"] or "(no ASL-LEX entry)" for r in rows).most_common())
print("one-handed: videos", sum(r["priority"] == 0 for r in rows), "signs", len({r["gloss"] for r in rows if r["priority"] == 0}))
print("glosses", len({r["gloss"] for r in rows}), "participants", len({r["participant"] for r in rows}))
