import os
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from grover_coloring import PROBLEMS, oracle

os.makedirs("figures", exist_ok=True)
n, edges, fixed = PROBLEMS["P2"]

# G1: exam conflict graph, coloured with the valid solution 01010
solution = "01010"
fig, ax = plt.subplots(figsize=(8, 2.4))
for i, j in edges:
    ax.plot([i, j], [0, 0], color="gray", lw=2, zorder=1)
for i, bit in enumerate(solution):
    color = "#f4b942" if bit == "0" else "#5b8def"
    ax.scatter(i, 0, s=1800, color=color, edgecolor="black", zorder=2)
    ax.text(i, 0, "ABCDE"[i], ha="center", va="center", fontsize=16, zorder=3)
    ax.text(i, -0.75, "morning" if bit == "0" else "afternoon", ha="center")
ax.set_xlim(-0.6, 4.6)
ax.set_ylim(-1, 0.7)
ax.axis("off")
fig.savefig("figures/G1_graph.png", dpi=200, bbox_inches="tight")

# G2: oracle circuit with its three steps labelled
names = list("ABCDE") + ["A≠B", "B≠C", "C≠D", "D≠E", "out"]
source = oracle(n, edges, fixed)
qc = QuantumCircuit(source.num_qubits)
labels = {0: "1) compute", 8: "2) mark", 9: "3) uncompute"}
for k, inst in enumerate(source.data):
    if k in labels:
        qc.barrier(label=labels[k])
    qc.append(inst.operation, [source.find_bit(q).index for q in inst.qubits])
fig = qc.draw("mpl", fold=-1)
for text in fig.axes[0].texts:                 # q_0, q_1 ... -> A, A≠B ...
    for i, name in enumerate(names):
        if text.get_text().replace("$", "") in (f"{{q}}_{{{i}}}", f"q_{{{i}}}", f"q_{i}"):
            text.set_text(name)
fig.savefig("figures/G2_oracle.png", dpi=200, bbox_inches="tight")
print("OK")
