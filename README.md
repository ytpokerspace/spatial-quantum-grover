# Spatial Quantum Grover

A small, inspectable **3D spatial-inversion Grover state-vector simulator**. It lays a one-dimensional state vector onto a cubic lattice, applies a phase oracle selected by geometric inversion, then performs Grover diffusion with norm/outlier-residual feedback. The Python implementation is the executable reference; the GLSL ES 3.00 file sketches the corresponding WebGL2 oracle pass.

> **Scope:** this is a classical NumPy state-vector simulation, not quantum hardware and not a source of quantum speedup. Memory and runtime still grow exponentially with the number of qubits. The RGBA32F language refers to the float render-target representation used by the WebGL2 experiment; Python uses NumPy complex arrays.

## Design

`SpatialQuantumSimulator` stores `2**n_qubits` amplitudes and maps them to a `side × side × side` lattice, padding to the next cube when necessary. The spatial oracle reflects lattice coordinates through the cube center (`(x,y,z) → (side−1−x, side−1−y, side−1−z)`) to resolve marked locations and applies the usual Grover phase flip. Diffusion is the reflection about the state-vector mean. A feedback step records the float residual from the ideal mean reflection and corrects accumulated norm drift, which provides a useful analogue for a GPU RGBA32F residual-feedback pass.

The ARC-AGI example uses the same engine to search a bounded **12-bit transformation DSL** (4-bit opcode, 8-bit argument). It is a demonstrator for program synthesis over supplied input/output examples, not a general ARC solver or a claim that the DSL covers the benchmark.

## Quickstart

Requires Python 3.10+ and NumPy.

```bash
python -m pip install numpy
python spatial_grover.py --qubits 9 --target 42 --shots 1000 --seed 7
python arc_spatial_grover.py --examples examples.json --seed 7
```

The ARC solver expects a JSON array, for example:

```json
[
  {"input": [[1, 0], [0, 2]], "output": [[2, 0], [0, 1]]}
]
```

Use `python arc_spatial_grover.py --help` for options. The DSL includes identity, rotations/reflections, color permutation, nonzero recoloring, and row/column reversal operations. The browser capability probe is `webgl2_harness.html`; serve it from a local HTTP server if your browser restricts local-file access.

## Scaling

The table reports the state-vector storage floor for complex128 amplitudes (16 bytes each), excluding temporary arrays and runtime overhead. The cubic lattice is padded to the next cube; simulator memory is governed by the number of amplitudes, not the visualization shape.

| Qubits | Amplitudes | State-vector floor | Padded lattice |
|---:|---:|---:|:---|
| 10 | 1,024 | 16 KiB | 11³ |
| 15 | 32,768 | 512 KiB | 32³ |
| 20 | 1,048,576 | 16 MiB | 102³ |
| 25 | 33,554,432 | 512 MiB | 324³ |
| 30 | 1,073,741,824 | 16 GiB | 1024³ |

A practical run generally needs several state-sized temporaries, so the upper rows require substantially more RAM than the floor shown.

## Files

- `spatial_grover.py` — NumPy lattice state vector, phase oracle, residual-feedback diffusion, sampling, and CLI.
- `arc_spatial_grover.py` — bounded DSL enumeration and Grover-based candidate search for ARC-style examples.
- `webgl2_spatial_grover.glsl` — WebGL2 spatially inverted phase-oracle fragment pass.
- `webgl2_harness.html` — probes WebGL2 3D textures and `EXT_color_buffer_float`.

## License

MIT © 2026 William Gunnell Cox. See [LICENSE](LICENSE).
