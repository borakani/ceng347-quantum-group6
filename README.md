# Grover Search for Constraint Satisfaction: Exam Scheduling as Graph Coloring

CENG347 project, Group G06, Ankara Yıldırım Beyazıt University

We use Grover's algorithm to place five exams (A to E) into two time slots so that conflicting exams never share a slot. This is the 2-coloring of a five-vertex graph. The oracle is built only from the list of conflicts and does not contain the answer.

![Conflict graph with a valid assignment](figures/G1_graph.png)

## Demo video

[Watch the demo on YouTube](https://youtu.be/4WG8ITsTlSE)

## Problems

All problems have N = 32 possible assignments. Changing the rules changes the number of solutions M.

| Name | Rules | M | Best r | Qubits |
|---|---|---|---|---|
| P1 | A≠B, B≠C, C≠D, D≠E, A = 0 | 1 | 4 | 10 |
| P2 | A≠B, B≠C, C≠D, D≠E | 2 | 3 | 10 |
| P4 | A≠B, B≠C, D≠E | 4 | 2 | 9 |
| P8 | A≠B, C≠D | 8 | 1 | 8 |
| P0 | A≠B, B≠C, C≠D, D≠E, E≠A | 0 | – | 11 |

Bit strings are written in the order ABCDE, with 0 = morning and 1 = afternoon.

## How the oracle works

1. **Compute:** two CNOT gates per conflict write the XOR of the two exams into an ancilla. The ancilla is 1 when the rule is satisfied.
2. **Mark:** a multi-controlled X gate acts on the output qubit, prepared in |−⟩, when all rules hold. This flips the sign of the valid assignments.
3. **Uncompute:** the first step is repeated in reverse, so every ancilla returns to 0.

![Oracle circuit of P2](figures/G2_oracle.png)

## Setup

Requires Python 3.11 or newer.

```
git clone https://github.com/borakani/ceng347-quantum-group6.git
cd ceng347-quantum-group6
python3 -m venv .venv            # Windows: python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

| Command | What it does |
|---|---|
| `python test_oracle.py` | Checks the oracle on every possible input |
| `python figures.py` | Draws G1 and G2 |
| `python experiments.py` | Success against iterations, and Grover against random search (G3, G4, G5, G8) |
| `python noise.py` | Runs P1 to P8 with the FakeTorino and FakeBrisbane noise models (G6, G7) |

`experiments.py` and `noise.py` also accept `--plot-only`, which redraws the figures from the CSV files in `results/`.

## Main result

Mean number of oracle calls needed to find a solution, simulated without noise:

| Problem | Grover | Random search | Search without repeats |
|---|---|---|---|
| P1 (M = 1) | 5.0 | 32.1 | 16.7 |
| P2 (M = 2) | 4.2 | 16.1 | 11.0 |
| P4 (M = 4) | 3.2 | 7.8 | 6.5 |
| P8 (M = 8) | 2.0 | 4.0 | 3.7 |

![Grover and random search at equal numbers of oracle calls](figures/G5_grover_vs_random.png)

With noise the advantage shrinks, because every extra iteration makes the circuit longer. The noise numbers in the report come from a run with the package versions in `requirements.txt`. The committed `results/noise_results.csv` is from a separate run and differs from them by up to 3 percentage points.

## Team

- **Ekrem Bora Kani:** oracle, circuit and correctness test
- **Yahya Murat Koçoğlu:** ideal experiments and classical comparison
- **Eren Köse:** noise study
