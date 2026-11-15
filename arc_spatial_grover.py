#!/usr/bin/env python3
"""Search a compact ARC-style transformation DSL with the 3D Grover engine.

This is a bounded synthesis demonstration: it enumerates a 12-bit DSL, marks
programs matching all supplied examples, then uses SpatialQuantumSimulator to
amplify those candidates. It does not implement a general ARC solver.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from spatial_grover import SpatialQuantumSimulator

DSL_BITS = 12
PROGRAM_COUNT = 1 << DSL_BITS
OPCODES = {
    0: "identity", 1: "rotate90", 2: "rotate180", 3: "rotate270",
    4: "flip_horizontal", 5: "flip_vertical", 6: "transpose", 7: "anti_transpose",
    8: "reverse_rows", 9: "reverse_columns", 10: "permute_colors",
    11: "recolor_nonzero", 12: "crop_zero_border", 13: "invert_binary",
    14: "swap_two_colors", 15: "reserved_identity",
}


def apply_program(grid: Sequence[Sequence[int]], program: int) -> list[list[int]]:
    """Interpret a 12-bit program: high four bits opcode, low eight argument."""
    if not 0 <= int(program) < PROGRAM_COUNT:
        raise ValueError("program must be a 12-bit integer")
    opcode, arg = (int(program) >> 8) & 0xF, int(program) & 0xFF
    a = np.asarray(grid, dtype=np.int64)
    if a.ndim != 2 or a.size == 0:
        raise ValueError("each ARC grid must be a non-empty 2D array")
    if opcode == 0 or opcode == 15:
        out = a.copy()
    elif opcode == 1:
        out = np.rot90(a, 1)
    elif opcode == 2:
        out = np.rot90(a, 2)
    elif opcode == 3:
        out = np.rot90(a, 3)
    elif opcode == 4:
        out = np.fliplr(a)
    elif opcode == 5:
        out = np.flipud(a)
    elif opcode == 6:
        out = a.T
    elif opcode == 7:
        out = np.rot90(a.T, 2)
    elif opcode == 8:
        out = a[::-1, :]
    elif opcode == 9:
        out = a[:, ::-1]
    elif opcode == 10:
        # Cyclically permute ARC colors 1..9; zero remains background.
        shift = arg % 9
        lut = np.arange(10, dtype=np.int64)
        lut[1:] = np.roll(np.arange(1, 10), shift)
        out = lut[np.clip(a, 0, 9)]
    elif opcode == 11:
        color = arg % 9 + 1
        out = np.where(a != 0, color, 0)
    elif opcode == 12:
        occupied = np.argwhere(a != 0)
        if occupied.size == 0:
            out = a.copy()
        else:
            lo = occupied.min(axis=0)
            hi = occupied.max(axis=0) + 1
            out = a[lo[0]:hi[0], lo[1]:hi[1]]
    elif opcode == 13:
        out = np.where(a == 0, 1, np.where(a == 1, 0, a))
    else:  # opcode 14: swap two distinct colors, with zero preserved.
        first = arg % 9 + 1
        second = ((arg // 9) % 9) + 1
        if second == first:
            second = second % 9 + 1
        out = a.copy()
        out[a == first] = -1
        out[a == second] = first
        out[out == -1] = second
    return np.asarray(out, dtype=np.int64).tolist()


def matches_examples(program: int, examples: Sequence[dict[str, Any]]) -> bool:
    try:
        return all(apply_program(item["input"], program) == item["output"] for item in examples)
    except (KeyError, TypeError, ValueError):
        return False


def solve(examples: Sequence[dict[str, Any]], *, seed: int | None = None,
          iterations: int | None = None, shots: int = 128) -> dict[str, Any]:
    """Find DSL matches and amplify them with the shared Grover state vector."""
    if not examples:
        raise ValueError("provide at least one training example")
    # The classical oracle scan constructs the truth table required by an
    # explicit state-vector simulator; it is intentionally transparent and
    # does not imply a computational advantage over direct enumeration.
    marked = [p for p in range(PROGRAM_COUNT) if matches_examples(p, examples)]
    if not marked:
        return {"solutions": [], "message": "No program in the 12-bit DSL matches all examples."}
    sim = SpatialQuantumSimulator(DSL_BITS, marked)
    sim.run(iterations)
    measured = sim.sample(shots, seed=seed)
    ranked = sorted(marked, key=lambda p: (-int(np.count_nonzero(measured == p)), p))
    return {
        "solutions": [
            {"program": p, "bits": format(p, "012b"), "opcode": OPCODES[p >> 8],
             "argument": p & 0xFF, "predictions": [apply_program(e["input"], p) for e in examples],
             "measurement_probability": float(sim.probabilities()[p])}
            for p in ranked
        ],
        "matching_program_count": len(marked),
        "grover_iterations": sim.iterations,
        "state_count": sim.size,
        "dsl": "4-bit opcode + 8-bit argument",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", required=True, help="JSON array of {input, output} grid examples")
    parser.add_argument("--iterations", type=int, default=None, help="Grover iterations; default is near-optimal for known match count")
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    try:
        examples = json.loads(Path(args.examples).read_text(encoding="utf-8"))
        if not isinstance(examples, list):
            raise ValueError("examples JSON must be an array")
        result = solve(examples, seed=args.seed, iterations=args.iterations, shots=args.shots)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
