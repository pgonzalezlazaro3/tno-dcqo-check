"""Write results/summary.md: every number quoted in the README comes from here."""

from pathlib import Path

import pandas as pd

out = []
df = pd.read_csv("results/dqo.csv")
pv = df.pivot_table(index=["family", "n", "layers", "instance"], columns="variant", values="p_ground")
out.append(f"## DAQO / DCQO ({len(pv)} instance and depth pairs: 3 families x n in 6..12 x 10 instances x 4 depths)\n")
for v in ("DCQO-Y shipped", "DCQO-YZY shipped"):
    d = (pv[v] - pv["DAQO"]).abs()
    out.append(f"- {v}: max |p_ground - p_ground(DAQO)| = {d.max():.4f}, mean = {d.mean():.5f}")
cols = ["DAQO", "DCQO-Y shipped", "DCQO-YZY shipped", "DCQO-Y units fixed", "DCQO-Y all fixed",
        "DCQO-YZY units fixed", "DCQO-YZY all fixed"]
m = df[df.n == 12].groupby(["family", "layers", "variant"]).p_ground.mean().unstack("variant")[cols]
out.append("\n### Mean ground-state probability, 12 qubits, 10 instances\n")
out.append(m.round(3).to_markdown())
ratio = pd.DataFrame({
    "Y corrected / Y shipped": pv["DCQO-Y all fixed"] / pv["DCQO-Y shipped"],
    "YZY corrected / YZY shipped": pv["DCQO-YZY all fixed"] / pv["DCQO-YZY shipped"],
    "YZY units only / YZY shipped": pv["DCQO-YZY units fixed"] / pv["DCQO-YZY shipped"],
})
out.append("\n### Median ratio to the shipped solver, all sizes\n")
out.append(ratio.groupby(level=["family", "layers"]).median().round(2).to_markdown())
out.append("\n### Share of instance and depth pairs where the first is more than 1% better / more than 1% worse than the second\n")
rows = []
for fam in sorted(df.family.unique()):
    s = pv.loc[fam]
    def bw(a, b):
        return f"{100 * (s[a] > 1.01 * s[b]).mean():.0f}% / {100 * (s[a] < s[b] / 1.01).mean():.0f}%"
    rows.append({"family": fam,
                 "Y corrected vs Y shipped": bw("DCQO-Y all fixed", "DCQO-Y shipped"),
                 "YZY corrected vs YZY shipped": bw("DCQO-YZY all fixed", "DCQO-YZY shipped"),
                 "Y: paper beta vs units only": bw("DCQO-Y all fixed", "DCQO-Y units fixed"),
                 "YZY: exact alpha vs units only": bw("DCQO-YZY all fixed", "DCQO-YZY units fixed")})
out.append(pd.DataFrame(rows).set_index("family").to_markdown())

q = Path("results/qaoa.csv")
if q.exists():
    qa = pd.read_csv(q)
    out.append("\n## QAOA (mean ground-state probability; seeds and instances averaged)\n")
    t = qa[qa.config != "simulated annealing"].groupby(["family", "n", "config", "layers"]).p_ground.mean().unstack("layers")
    out.append(t.round(3).to_markdown())
    sa = qa[qa.config == "simulated annealing"].groupby(["family", "n"]).p_ground.mean()
    out.append("\n### Simulated annealing: share of 100 reads that are optimal\n")
    out.append(sa.round(3).to_frame("share optimal").to_markdown())
    rand = qa.groupby(["family", "n"]).p_random.mean()
    out.append("\n### Random guessing\n")
    out.append(rand.round(4).to_frame("p_random").to_markdown())

lg = Path("results/dqo_large.csv")
if lg.exists():
    L = pd.read_csv(lg)
    pl = L.pivot_table(index=["family", "n", "layers", "instance"], columns="variant", values="p_ground")
    out.append(f"\n## Larger exact runs ({len(pl)} instance and depth pairs: n in 14, 16, 18; 10, 10 and 5 instances)\n")
    for v in ("DCQO-Y shipped", "DCQO-YZY shipped"):
        d = (pl[v] - pl["DAQO"]).abs()
        out.append(f"- {v}: max |p_ground - p_ground(DAQO)| = {d.max():.4f}")
    m = L.groupby(["family", "n", "layers", "variant"]).p_ground.mean().unstack("variant")[
        ["DAQO", "DCQO-Y shipped", "DCQO-Y all fixed", "DCQO-YZY shipped", "DCQO-YZY all fixed"]]
    out.append("\n### Mean ground-state probability\n")
    out.append(m.round(4).to_markdown())
    r = pd.DataFrame({"Y corrected / shipped": pl["DCQO-Y all fixed"] / pl["DCQO-Y shipped"],
                      "YZY corrected / shipped": pl["DCQO-YZY all fixed"] / pl["DCQO-YZY shipped"]})
    out.append("\n### Median ratio to the shipped solver\n")
    out.append(r.groupby(level=["family", "n", "layers"]).median().round(2).unstack("layers").to_markdown())
    out.append("\n### Random guessing\n")
    out.append(L.groupby(["family", "n"]).p_random.mean().apply(lambda x: f"{x:.1e}").to_frame("p_random").to_markdown())

nz = Path("results/noisy.csv")
if nz.exists():
    N = pd.read_csv(nz)
    out.append("\n## Noisy simulation, IBM Heron r2 noise model (fake_marrakesh), 4,000 shots, 5 instances\n")
    t = N.groupby(["family", "n", "layers", "variant"])[["p_ground_noisy", "p_ground_exact"]].mean()
    t = t.p_ground_noisy.round(3).astype(str) + " (" + t.p_ground_exact.round(3).astype(str) + ")"
    out.append("Noisy value, noiseless value in brackets.\n")
    out.append(t.unstack("variant").to_markdown())
    g = N.groupby(["family", "n", "variant"]).two_qubit_gates.agg(["min", "max"])
    out.append("\n### Two-qubit gates after compilation (range over instances and steps)\n")
    out.append(g.unstack("variant").to_markdown())
    pn = N.pivot_table(index=["family", "n", "layers", "instance"], columns="variant", values="p_ground_noisy")
    rr = (pn["DCQO-Y all fixed"] / pn["DCQO-Y shipped"]).groupby(level=["family", "n", "layers"]).median()
    out.append("\n### Median ratio, Y corrected / Y shipped, under noise\n")
    out.append(rr.round(2).unstack("layers").to_markdown())
    out.append("\n### Random guessing\n")
    out.append(N.groupby(["family", "n"]).p_random.mean().round(4).to_frame("p_random").to_markdown())

Path("results/summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
