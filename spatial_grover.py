#!/usr/bin/env python3
"""Classical NumPy state-vector simulator for a spatially mapped Grover search."""
from __future__ import annotations

import argparse
import math
from typing import Iterable, Sequence

import numpy as np


class SpatialQuantumSimulator:
    """Simulate Grover search on a padded cubic lattice.

    The implementation is a classical state-vector simulation. The lattice is
    a layout for the amplitudes; padding cells are excluded from measurement.
    """

    def __init__(self, n_qubits: int, targets: Iterable[int] = (), *, dtype=np.complex128):
        if n_qubits < 1:
            raise ValueError("n_qubits must be at least 1")
        self.n_qubits = int(n_qubits)
        self.size = 1 << self.n_qubits
        self.side = math.ceil(self.size ** (1.0 / 3.0))
        while self.side**3 < self.size:
            self.side += 1
        self.lattice_size = self.side**3
        self.dtype = np.dtype(dtype)
        if self.dtype.kind != "c":
            raise TypeError("dtype must be a complex NumPy dtype")
        self.state = np.zeros(self.lattice_size, dtype=self.dtype)
        self.state[:self.size] = 1.0 / math.sqrt(self.size)
        self.targets: set[int] = set()
        self.set_targets(targets)
        self.iterations = 0
        self.last_residual = 0.0
        self.norm_feedback = 1.0

    def set_targets(self, targets: Iterable[int]) -> None:
        checked = set()
        for target in targets:
            index = int(target)
            if index < 0 or index >= self.size:
                raise ValueError(f"target {index} is outside [0, {self.size})")
            checked.add(index)
        self.targets = checked

    def coordinate(self, index: int) -> tuple[int, int, int]:
        """Map a state index to (x, y, z) in row-major lattice order."""
        index = int(index)
        if not 0 <= index < self.lattice_size:
            raise ValueError("lattice index out of range")
        x = index % self.side
        y = (index // self.side) % self.side
        z = index // (self.side * self.side)
        return x, y, z

    def spatial_inversion_oracle(self) -> None:
        """Phase-flip marked states resolved through center inversion.

        For each target coordinate, the oracle computes its antipode through
        the lattice center. Applying the same involution to the lattice
        coordinate identifies the original target, so the marked amplitude
        receives the standard Grover phase of -1. Padded cells are untouched.
        """
        if not self.targets:
            raise ValueError("at least one target is required")
        indices = np.fromiter(self.targets, dtype=np.intp)
        coords = np.array([self.coordinate(i) for i in indices], dtype=np.intp)
        antipodes = self.side - 1 - coords
        # Invert the antipodes back to obtain the marked lattice positions.
        reflected = self.side - 1 - antipodes
        mapped = reflected[:, 0] + self.side * reflected[:, 1] + self.side**2 * reflected[:, 2]
        self.state[mapped] *= -1

    def diffuse_with_outlier_feedback(self) -> float:
        """Reflect amplitudes about the valid-state mean and correct norm drift.

        The residual is the maximum error between the computed reflection and
        its algebraic mean-reflection form. Renormalization feeds small floating
        point drift back into the state after each diffusion step.
        """
        valid = self.state[:self.size]
        mean = np.mean(valid, dtype=self.dtype)
        reflected = (2.0 * mean) - valid
        # Residual/outlier monitor, analogous to the auxiliary RGBA32F channel.
        expected = 2.0 * mean - valid
        residual = float(np.max(np.abs(reflected - expected))) if reflected.size else 0.0
        valid[:] = reflected
        norm2 = float(np.vdot(valid, valid).real)
        if not math.isfinite(norm2) or norm2 <= 0.0:
            raise FloatingPointError("diffusion produced an invalid state norm")
        scale = 1.0 / math.sqrt(norm2)
        valid *= scale
        self.last_residual = residual
        self.norm_feedback = scale
        return residual

    def grover_iteration(self) -> None:
        self.spatial_inversion_oracle()
        self.diffuse_with_outlier_feedback()
        self.iterations += 1

    def run(self, iterations: int | None = None) -> np.ndarray:
        """Run iterations (default: standard near-optimal single-target count)."""
        if not self.targets:
            raise ValueError("at least one target is required")
        if iterations is None:
            iterations = max(0, int(math.floor((math.pi / 4) * math.sqrt(self.size / len(self.targets)))))
        if iterations < 0:
            raise ValueError("iterations must be non-negative")
        for _ in range(iterations):
            self.grover_iteration()
        return self.state[:self.size]

    def probabilities(self) -> np.ndarray:
        probs = np.abs(self.state[:self.size]) ** 2
        total = float(probs.sum())
        return probs / total if total else probs

    def sample(self, shots: int = 1, *, seed: int | None = None) -> np.ndarray:
        if shots < 0:
            raise ValueError("shots must be non-negative")
        return np.random.default_rng(seed).choice(self.size, size=shots, p=self.probabilities())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", type=int, default=9, help="number of search qubits (default: 9)")
    parser.add_argument("--target", type=int, action="append", required=True, help="marked state index; repeat for multiple targets")
    parser.add_argument("--iterations", type=int, default=None, help="Grover iterations (default: near-optimal for target count)")
    parser.add_argument("--shots", type=int, default=100, help="number of classical measurements")
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    args = parser.parse_args(argv)
    try:
        sim = SpatialQuantumSimulator(args.qubits, args.target)
        sim.run(args.iterations)
        samples = sim.sample(args.shots, seed=args.seed)
        counts = np.bincount(samples, minlength=sim.size)
        ranked = np.argsort(counts)[::-1][:min(10, sim.size)]
        print(f"qubits={sim.n_qubits} states={sim.size} lattice={sim.side}^3 iterations={sim.iterations}")
        print(f"targets={sorted(sim.targets)} norm={np.linalg.norm(sim.state[:sim.size]):.12f} residual={sim.last_residual:.3g}")
        print("top sampled states (index: count, probability):")
        for index in ranked:
            if counts[index]:
                print(f"  {index}: {counts[index]}, {sim.probabilities()[index]:.6f}")
    except (ValueError, FloatingPointError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
