import math
from itertools import product
from qiskit import QuantumCircuit

# ad: (düğüm sayısı, kenarlar, sabit kurallar {düğüm: değer})
PROBLEMS = {
    "P1": (5, [(0, 1), (1, 2), (2, 3), (3, 4)], {0: 0}),
    "P2": (5, [(0, 1), (1, 2), (2, 3), (3, 4)], {}),
    "P4": (5, [(0, 1), (1, 2), (3, 4)], {}),
    "P8": (5, [(0, 1), (2, 3)], {}),
    "P0": (5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], {}),
    "S2x2": (4, [(0, 1), (2, 3), (0, 2), (1, 3)], {}),
}


def is_valid(bits, edges, fixed):
    """Klasik kontrol: bütün kurallar sağlanıyor mu?"""
    return (all(bits[i] != bits[j] for i, j in edges)
            and all(bits[i] == v for i, v in fixed.items()))


def solutions(n, edges, fixed):
    """Brute force. Sadece sonucu kontrol etmek için, oracle bunu kullanmaz."""
    return ["".join(map(str, b)) for b in product((0, 1), repeat=n)
            if is_valid(b, edges, fixed)]


def oracle(n, edges, fixed):
    m = len(edges)
    out = n + m
    compute = QuantumCircuit(n + m + 1)
    for k, (i, j) in enumerate(edges):      # ancilla = renk_i XOR renk_j
        compute.cx(i, n + k)
        compute.cx(j, n + k)
    for i, v in fixed.items():              # "A = 0" kuralı
        if v == 0:
            compute.x(i)

    qc = QuantumCircuit(n + m + 1)
    qc.compose(compute, inplace=True)                          # 1) compute
    qc.mcx([n + k for k in range(m)] + list(fixed), out)       # 2) mark
    qc.compose(compute.inverse(), inplace=True)                # 3) uncompute
    return qc


def diffuser(n):
    q = list(range(n))
    qc = QuantumCircuit(n)
    qc.h(q)
    qc.x(q)
    qc.h(n - 1)
    qc.mcx(q[:-1], n - 1)
    qc.h(n - 1)
    qc.x(q)
    qc.h(q)
    return qc


def grover(n, edges, fixed, r, measure=True):
    total = n + len(edges) + 1
    qc = QuantumCircuit(total, n)
    qc.h(range(n))              # bütün yerleşimler eşit olasılıkta
    qc.x(total - 1)
    qc.h(total - 1)             # çıkış qubit'i |->
    for _ in range(r):
        qc.compose(oracle(n, edges, fixed), inplace=True)
        qc.compose(diffuser(n), range(n), inplace=True)
    if measure:
        qc.measure(range(n), range(n))
    return qc


def best_r(N, M):
    return math.floor(math.pi / (4 * math.asin(math.sqrt(M / N))))


def theory(N, M, r):
    return math.sin((2 * r + 1) * math.asin(math.sqrt(M / N))) ** 2


def success_rate(counts, sols):
    # Qiskit bitleri ters yazar, [::-1] ile A B C D E sırasına çeviriyoruz
    good = sum(c for s, c in counts.items() if s[::-1] in sols)
    return good / sum(counts.values())
