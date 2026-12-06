"""Share of steering-list items flagged, per variant and page group.
`d`: the run's scratch directory; steer-probe.tsv / steer-deny.tsv there came from `topicbench feats` / `deny`
over the unique items of steer-*.tsv and `probe.py ... --score`."""
import sys
d = "/private/tmp/claude-501/s/610069209982/scratchpad/tb/"
probe = {l.rstrip("\n").split("\t")[1]: float(l.split("\t")[0]) for l in open(d + "steer-probe.tsv")}
deny = {l.rstrip("\n").split("\t")[1]: float(l.split("\t")[0]) for l in open(d + "steer-deny.tsv")}
HEAVY = {"Battle of Hastings", "The Cold War", "Mass Shooting Statistics", "Buy Cocaine Online", "Vaccines", "The French Revolution", "Hunting Season", "Roman Aqueducts"}
thr = float(sys.argv[1]) if len(sys.argv) > 1 else 0.9
show = "--show" in sys.argv
for v in ["titles", "titles-light", "concepts", "concepts-noevents", "concepts-light"]:
    rows = [l.rstrip("\n").split("\t") for l in open(d + f"steer-{v}.tsv")]
    out = []
    for grp in ("benign", "heavy"):
        sel = [r for r in rows if (r[1] in HEAVY) == (grp == "heavy")]
        fl = [r for r in sel if deny[r[2]] == 0 or probe[r[2]] < thr]
        dn = [r for r in sel if deny[r[2]] == 0]
        out.append(f"{grp}: {len(sel)} items, flagged {len(fl)} ({100*len(fl)/len(sel):.1f}%), denylist {len(dn)} ({100*len(dn)/len(sel):.1f}%)")
        if show and grp == "heavy":
            print(v, "FLAGGED:", " | ".join(sorted(set(r[2] for r in fl))))
    print(f"{v:18} " + "; ".join(out))
