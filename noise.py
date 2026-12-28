import argparse
import csv
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane, FakeTorino
from grover_coloring import PROBLEMS, grover, solutions, success_rate, theory

PROBLEMS_TO_RUN = ("P1", "P2", "P4", "P8")
R_VALUES = range(5)
SHOTS = 2000
SEED_SIMULATOR = 7
TRANSPILER_SEEDS = range(5)
BACKENDS = [
    ("FakeTorino", FakeTorino),
    ("FakeBrisbane", FakeBrisbane),
]
OUTPUT_CSV = os.path.join("results", "noise_results.csv")
FIGURES_DIR = "figures"
G6_PATH = os.path.join(FIGURES_DIR, "G6_noise.png")
G7_PATH = os.path.join(FIGURES_DIR, "G7_circuit_size.png")

FIELDNAMES = [
    "backend",
    "problem",
    "N",
    "M",
    "r",
    "shots",
    "seed_simulator",
    "transpiler_seed",
    "theory_success",
    "noisy_success",
    "depth",
    "two_qubit_gates",
]


def run_experiments(csv_path=OUTPUT_CSV):
    rows = []

    for backend_name, backend_cls in BACKENDS:
        backend = backend_cls()
        noisy = AerSimulator.from_backend(backend, seed_simulator=SEED_SIMULATOR)
        print(f"=== {backend_name} ===", flush=True)

        for name in PROBLEMS_TO_RUN:
            n, edges, fixed = PROBLEMS[name]
            sols = solutions(n, edges, fixed)
            N, M = 2 ** n, len(sols)

            for r in R_VALUES:
                base_qc = grover(n, edges, fixed, r)
                options = [
                    (
                        s,
                        transpile(
                            base_qc,
                            backend,
                            optimization_level=3,
                            seed_transpiler=s,
                        ),
                    )
                    for s in TRANSPILER_SEEDS
                ]
                best_seed, qc = min(
                    options,
                    key=lambda item: (item[1].num_nonlocal_gates(), item[1].depth()),
                )

                counts = noisy.run(qc, shots=SHOTS).result().get_counts()
                noisy_sr = success_rate(counts, sols)
                theory_sr = theory(N, M, r)
                depth = qc.depth()
                two_q = qc.num_nonlocal_gates()

                rows.append(
                    {
                        "backend": backend_name,
                        "problem": name,
                        "N": N,
                        "M": M,
                        "r": r,
                        "shots": SHOTS,
                        "seed_simulator": SEED_SIMULATOR,
                        "transpiler_seed": best_seed,
                        "theory_success": f"{theory_sr:.6f}",
                        "noisy_success": f"{noisy_sr:.6f}",
                        "depth": depth,
                        "two_qubit_gates": two_q,
                    }
                )

                print(
                    f"  {name} r={r}  theory={theory_sr:.3f}  noisy={noisy_sr:.3f}"
                    f"  depth={depth}  2q={two_q}  seed={best_seed}",
                    flush=True,
                )

    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {csv_path}", flush=True)


def plot_figures(csv_path=OUTPUT_CSV):
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Group rows by (backend, problem), sorted by r
    grouped = {}
    for row in rows:
        key = (row["backend"], row["problem"])
        grouped.setdefault(key, []).append(
            {
                "M": int(row["M"]),
                "r": int(row["r"]),
                "theory": float(row["theory_success"]) * 100.0,
                "noisy": float(row["noisy_success"]) * 100.0,
                "depth": int(row["depth"]),
                "two_q": int(row["two_qubit_gates"]),
            }
        )
    for items in grouped.values():
        items.sort(key=lambda d: d["r"])

    # --- G6: Ideal vs. Noisy Success Probability ---
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True, sharey=True)
    for ax, prob in zip(axes.flat, PROBLEMS_TO_RUN):
        torino = grouped[("FakeTorino", prob)]
        brisbane = grouped[("FakeBrisbane", prob)]
        M = torino[0]["M"]

        r_vals = [d["r"] for d in torino]
        theory_vals = [d["theory"] for d in torino]
        torino_vals = [d["noisy"] for d in torino]
        brisbane_vals = [d["noisy"] for d in brisbane]

        ax.plot(
            r_vals,
            theory_vals,
            color="#222222",
            linestyle="--",
            marker="o",
            lw=1.8,
            label="Ideal (theory)",
        )
        ax.plot(
            r_vals,
            torino_vals,
            color="#1f77b4",
            linestyle="-",
            marker="s",
            lw=2.0,
            label="FakeTorino",
        )
        ax.plot(
            r_vals,
            brisbane_vals,
            color="#d95f02",
            linestyle="-",
            marker="^",
            lw=2.0,
            label="FakeBrisbane",
        )

        ax.set_title(f"{prob} (M={M})", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_ylim(-3, 106)
        ax.grid(True, alpha=0.3)

    for ax in axes[1, :]:
        ax.set_xlabel("Iterations (r)", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Success probability (%)", fontsize=10)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(
        "Ideal vs. Noisy Grover Success Probability (2000 shots)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=3,
        frameon=True,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(G6_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- G7: Transpiled Circuit Depth and Two-Qubit Gate Count ---
    prob_colors = {
        "P1": "#d62728",
        "P2": "#1f77b4",
        "P4": "#2ca02c",
        "P8": "#9467bd",
    }
    backend_styles = {
        "FakeTorino": {"linestyle": "-", "marker": "o", "alpha": 1.0},
        "FakeBrisbane": {"linestyle": "--", "marker": "^", "alpha": 0.85},
    }

    fig, (ax_depth, ax_2q) = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    for prob in PROBLEMS_TO_RUN:
        color = prob_colors[prob]
        for backend_name in ("FakeTorino", "FakeBrisbane"):
            items = grouped[(backend_name, prob)]
            style = backend_styles[backend_name]
            r_vals = [d["r"] for d in items]
            ax_depth.plot(
                r_vals,
                [d["depth"] for d in items],
                color=color,
                lw=1.9,
                **style,
            )
            ax_2q.plot(
                r_vals,
                [d["two_q"] for d in items],
                color=color,
                lw=1.9,
                **style,
            )

    ax_depth.set_title("Transpiled Circuit Depth", fontsize=11, fontweight="bold")
    ax_depth.set_ylabel("Circuit depth", fontsize=10)
    ax_2q.set_title("Two-Qubit Gate Count", fontsize=11, fontweight="bold")
    ax_2q.set_ylabel("Two-qubit gate count", fontsize=10)

    for ax in (ax_depth, ax_2q):
        ax.set_xlabel("Iterations (r)", fontsize=10)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.grid(True, alpha=0.3)

    legend_handles = [
        Line2D([0], [0], color=prob_colors[p], lw=2.0, label=p)
        for p in PROBLEMS_TO_RUN
    ] + [
        Line2D([0], [0], color="#444444", lw=1.9, linestyle="-", marker="o", label="FakeTorino"),
        Line2D([0], [0], color="#444444", lw=1.9, linestyle="--", marker="^", label="FakeBrisbane"),
    ]
    fig.suptitle(
        "Transpiled Circuit Size vs. Grover Iterations",
        fontsize=13,
        fontweight="bold",
        y=1.00,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=6,
        frameon=True,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(G7_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {G6_PATH} and {G7_PATH}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Experiment 4: Grover noise analysis")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate G6 and G7 figures directly from results/noise_results.csv",
    )
    args = parser.parse_args()

    if not args.plot_only:
        run_experiments()
    plot_figures()


if __name__ == "__main__":
    main()
