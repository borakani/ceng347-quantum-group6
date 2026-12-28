from itertools import product
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from grover_coloring import PROBLEMS, is_valid, oracle

for name, (n, edges, fixed) in PROBLEMS.items():
    total = n + len(edges) + 1
    for bits in product((0, 1), repeat=n):
        before = QuantumCircuit(total)
        for i, b in enumerate(bits):
            if b:
                before.x(i)
        before.x(total - 1)
        before.h(total - 1)
        after = before.compose(oracle(n, edges, fixed))
        # Ancilla'lar temizlenmezse çarpım 0 çıkar, yani uncompute da test ediliyor
        sign = Statevector(before).inner(Statevector(after)).real
        expected = -1 if is_valid(bits, edges, fixed) else 1
        assert abs(sign - expected) < 1e-9, (name, bits, sign)
    print(name, "OK")
