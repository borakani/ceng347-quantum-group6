"""Deney 2 (tur sayısına göre başarı) ve Deney 3 (Grover ve random search).

python experiments.py              deneyleri çalıştırır, CSV'leri ve G3, G4, G5, G8'i üretir
python experiments.py --plot-only  sadece grafikleri var olan CSV'lerden yeniden çizer
"""
import argparse
import csv
import math
import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import transpile
from qiskit_aer import AerSimulator
from grover_coloring import (PROBLEMS, best_r, grover, is_valid, solutions,
                             success_rate, theory)

MAIN = ("P1", "P2", "P4", "P8")
R_VALUES = range(7)
SHOTS = 4096
TRIALS = 10_000
SEED = 7

ROUNDS_CSV = os.path.join("results", "rounds.csv")          # Deney 2
COUNTS_CSV = os.path.join("results", "counts.csv")          # ölçüm dağılımları
SEARCH_CSV = os.path.join("results", "search.csv")          # Deney 3, çağrı sayısına göre başarı
AVG_CSV = os.path.join("results", "average_calls.csv")      # Deney 3, çözüme kadar ortalama çağrı

BLUE, ORANGE, GREEN, GRAY = "#1f77b4", "#d95f02", "#1b7f5c", "#8a8a8a"


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {path}")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --- Deney 2 ---------------------------------------------------------------

def run_rounds():
    sim = AerSimulator(seed_simulator=SEED)
    rounds, dist = [], []
    for name in MAIN + ("P0",):
        n, edges, fixed = PROBLEMS[name]
        sols = solutions(n, edges, fixed)
        N, M = 2 ** n, len(sols)
        for r in R_VALUES:
            qc = transpile(grover(n, edges, fixed, r), sim)
            counts = sim.run(qc, shots=SHOTS).result().get_counts()
            measured, expected = success_rate(counts, sols), theory(N, M, r)
            rounds.append({"problem": name, "N": N, "M": M, "r": r, "shots": SHOTS,
                           "seed": SEED, "theory": f"{expected:.6f}",
                           "simulation": f"{measured:.6f}"})
            for i in range(N):
                bits = format(i, f"0{n}b")              # A B C D E sırası
                dist.append({"problem": name, "r": r, "assignment": bits,
                             "valid": int(bits in sols),
                             "count": counts.get(bits[::-1], 0), "shots": SHOTS})
            print(f"  {name} r={r}  theory={expected:.3f}  sim={measured:.3f}")
    write_csv(ROUNDS_CSV, rounds)
    write_csv(COUNTS_CSV, dist)
    worst = max(abs(float(d["theory"]) - float(d["simulation"])) for d in rounds)
    print(f"Largest theory-simulation gap: {100 * worst:.2f} points")
    return rounds


# --- Deney 3 ---------------------------------------------------------------

def random_tries(rng, n, edges, fixed):
    """Random search: geçerli yerleşim bulana kadar yapılan deneme sayısı."""
    tries = 1
    while not is_valid([rng.randint(0, 1) for _ in range(n)], edges, fixed):
        tries += 1
    return tries


def no_repeat_tries(rng, n, edges, fixed):
    """Tekrarsız klasik: denediği yerleşimi bir daha denemez."""
    order = list(range(2 ** n))
    rng.shuffle(order)
    for tries, i in enumerate(order, start=1):
        if is_valid([int(b) for b in format(i, f"0{n}b")], edges, fixed):
            return tries
    raise ValueError("Bu problemin çözümü yok")


def run_search(rounds):
    rng = random.Random(SEED)
    measured = {(d["problem"], int(d["r"])): float(d["simulation"]) for d in rounds}
    search, average = [], []
    for name in MAIN:
        n, edges, fixed = PROBLEMS[name]
        N, M = 2 ** n, len(solutions(n, edges, fixed))
        rand = [random_tries(rng, n, edges, fixed) for _ in range(TRIALS)]
        norep = [no_repeat_tries(rng, n, edges, fixed) for _ in range(TRIALS)]

        for r in R_VALUES:
            q = r + 1                       # r tur + çıkan cevabı bir kez kontrol
            search.append({
                "problem": name, "M": M, "r": r, "calls": q,
                "grover_theory": f"{theory(N, M, r):.6f}",
                "grover_simulation": f"{measured[name, r]:.6f}",
                "random_theory": f"{1 - (1 - M / N) ** q:.6f}",
                "random_simulation": f"{sum(t <= q for t in rand) / TRIALS:.6f}",
                "no_repeat_theory": f"{1 - math.comb(N - M, q) / math.comb(N, q):.6f}",
                "no_repeat_simulation": f"{sum(t <= q for t in norep) / TRIALS:.6f}",
                "trials": TRIALS, "seed": SEED})

        r = best_r(N, M)
        average.append({
            "problem": name, "M": M, "best_r": r, "calls_per_run": r + 1,
            "grover_theory": f"{(r + 1) / theory(N, M, r):.4f}",
            "grover_simulation": f"{(r + 1) / measured[name, r]:.4f}",
            "random_theory": f"{N / M:.4f}",
            "random_simulation": f"{sum(rand) / TRIALS:.4f}",
            "no_repeat_theory": f"{(N + 1) / (M + 1):.4f}",
            "no_repeat_simulation": f"{sum(norep) / TRIALS:.4f}",
            "trials": TRIALS, "seed": SEED})
        a = average[-1]
        print(f"  {name} best r={r}  average calls: Grover={a['grover_simulation']}"
              f"  random={a['random_simulation']}  no-repeat={a['no_repeat_simulation']}")
    write_csv(SEARCH_CSV, search)
    write_csv(AVG_CSV, average)


# --- Grafikler (sadece CSV'lerden) -----------------------------------------

def save(fig, filename):
    path = os.path.join("figures", filename)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_histogram(problem, r, title, filename, ymax=None):
    rows = [d for d in read_csv(COUNTS_CSV)
            if d["problem"] == problem and int(d["r"]) == r]
    values = [100 * int(d["count"]) / int(d["shots"]) for d in rows]
    valid = [d["valid"] == "1" for d in rows]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(range(len(rows)), values, width=0.75,
           color=[BLUE if v else GRAY for v in valid])
    uniform = 100 / len(rows)
    ax.axhline(uniform, color="#222222", ls="--", lw=1.2,
               label=f"Uniform guess ({uniform:.1f}%)")
    if any(valid):
        ax.bar(0, 0, color=BLUE, label="Valid assignment")
        for i, (value, ok) in enumerate(zip(values, valid)):
            if ok:
                ax.text(i, value + 1, f"{value:.1f}%", ha="center", fontsize=10)
    ax.bar(0, 0, color=GRAY, label="Invalid assignment")
    ax.set_xticks(range(len(rows)), [d["assignment"] for d in rows],
                  rotation=90, family="monospace", fontsize=8)
    ax.set_xlim(-0.7, len(rows) - 0.3)
    ax.set_ylim(0, ymax or 1.15 * max(values))
    ax.set_xlabel("Assignment (A B C D E; 0 = morning, 1 = afternoon)")
    ax.set_ylabel("Measured (%)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=3)
    save(fig, filename)


def panels(title, xlabel, xticks):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True, sharey=True)
    for ax in axes.flat:
        ax.set_xticks(xticks)
        ax.set_ylim(-3, 106)
        ax.grid(True, alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel("Success probability (%)")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    return fig, axes


def finish_panels(fig, axes, ncol):
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, 0.945), ncol=ncol)
    fig.tight_layout(rect=[0, 0, 1, 0.945])


def plot_rounds():
    rows = read_csv(ROUNDS_CSV)
    fig, axes = panels("Grover Success Probability vs. Iterations",
                       "Iterations (r)", list(R_VALUES))
    for ax, name in zip(axes.flat, MAIN):
        data = [d for d in rows if d["problem"] == name]
        N, M, shots = int(data[0]["N"]), int(data[0]["M"]), data[0]["shots"]
        last = int(data[-1]["r"])
        dense = [last * i / 300 for i in range(301)]
        ax.plot(dense, [100 * theory(N, M, r) for r in dense],
                color="#222222", lw=1.5, label="Theory")
        ax.plot([int(d["r"]) for d in data],
                [100 * float(d["simulation"]) for d in data],
                ls="", marker="o", ms=8, color=BLUE, label=f"Simulation ({shots} shots)")
        r = best_r(N, M)
        ax.axvline(r, color=ORANGE, ls="--", lw=1.5, zorder=0, label="Optimal r (first peak)")
        ax.set_title(f"{name} (M={M}, optimal r={r})", fontsize=11, fontweight="bold")
    finish_panels(fig, axes, 3)
    save(fig, "G4_iterations.png")


def plot_search():
    rows = read_csv(SEARCH_CSV)
    best = {d["problem"]: int(d["best_r"]) for d in read_csv(AVG_CSV)}
    fig, axes = panels("Grover vs. Classical Search at Equal Oracle Calls",
                       "Oracle calls (Grover: r iterations + 1 check)",
                       [r + 1 for r in R_VALUES])
    series = (("grover", "Grover", BLUE, "o"),
              ("no_repeat", "Classical without repeats", GREEN, "^"),
              ("random", "Random search", ORANGE, "s"))
    for ax, name in zip(axes.flat, MAIN):
        data = [d for d in rows if d["problem"] == name]
        calls = [int(d["calls"]) for d in data]
        for key, label, color, marker in series:
            ax.plot(calls, [100 * float(d[f"{key}_theory"]) for d in data],
                    color=color, lw=1.8)
            ax.plot(calls, [100 * float(d[f"{key}_simulation"]) for d in data],
                    ls="", marker=marker, ms=7, color=color, label=label)
        ax.axvline(best[name] + 1, color="#222222", ls=":", lw=1.4, zorder=0,
                   label="Optimal Grover run")
        ax.set_title(f"{name} (M={data[0]['M']})", fontsize=11, fontweight="bold")
    finish_panels(fig, axes, 4)
    fig.text(0.5, -0.01, "Lines: theory. Markers: simulation.", ha="center", fontsize=9)
    save(fig, "G5_grover_vs_random.png")


def plot_figures():
    os.makedirs("figures", exist_ok=True)
    plot_histogram("P2", 3, "P2 Measurement Results after r=3 Iterations",
                   "G3_histogram.png", ymax=60)
    plot_rounds()
    plot_search()
    plot_histogram("P0", 3, "P0 (No Valid Assignment) after r=3 Iterations",
                   "G8_no_solution.png", ymax=8)


def main():
    parser = argparse.ArgumentParser(description="Experiments 2 and 3")
    parser.add_argument("--plot-only", action="store_true",
                        help="Regenerate the figures from the CSV files in results/")
    args = parser.parse_args()
    if not args.plot_only:
        print("=== Experiment 2 ===")
        rounds = run_rounds()
        print("=== Experiment 3 ===")
        run_search(rounds)
    plot_figures()


if __name__ == "__main__":
    main()
