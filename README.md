<div align="center">
  <img src="./nexum-hero.svg" alt="Emergent Geometry Engine — geometry for phase change" width="100%" />

  <p><strong>Does a change in geometry tell us when a system is about to change?</strong></p>

  <p><a href="#what-it-is">What it is</a> · <a href="#five-minutes">Five minutes</a> · <a href="#evidence">Evidence</a> · <a href="#phase-gates">Phase gates</a> · <a href="https://github.com/NexumCorpus">Nexum Corpus</a></p>
</div>

---

## What it is

The Emergent Geometry Engine turns a correlation or similarity matrix into a
graph and tests whether its shape changes near a transition. It computes curvature,
Gromov δ and spectral dimension, and fits Euclidean and hyperbolic embeddings.

In monitored Clifford circuits, spectral dimension peaked and mean Forman curvature
dipped near a transition located using tripartite information. In a modular-addition
learning experiment, the sustained change in Gromov δ gave **no consistent advance
warning** of generalization. Both findings are specific to the experiments below.

## Why it matters

Phase transitions in complex systems (a quantum circuit crossing from volume-law to
area-law entanglement, a network that suddenly generalizes) are usually read off
one bespoke statistic per field. If the *shape* of the correlation graph moves at
the transition, one instrument can watch many substrates. This repo tests that idea
with an independent mathematical verifier for selected kernel properties.
The experiment checks below reuse the project's simulation and analysis code.

## Five minutes

**Start with a false lead.** With Python and NumPy already available, run this
from the repository root. No training, PyTorch or network access is needed.

```bash
python -B -m experiments.grokking.check_timing
```

Two synthetic runs are identical through step 950. Stop there and both put
the change at step 600. In one run the signal stays low. In the other it
rebounds. Finish that run and the same rule moves its answer to step 2,000.
Accuracy rose at 1,500, so an apparent lead of 900 steps becomes a lag of 500.

This checks the Phase 4 timing rule on invented traces. The five original
training traces and per-seed summaries are absent from this tree. Training
also requires PyTorch, which the core requirements omit.

### Kernel and circuit checks

The pinned NumPy requires Python 3.12 or later. CI uses 3.13. Run these commands
from a fresh clone.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt                         # ~1-2 min

python -m verify                                        # 11 physics/math checks, ~3 s, prints PASS/FAIL each
python -m pytest -q                                     # 104 pass, 4 skip (QuTiP optional), ~15 s
python artifacts/mipt_sweep_v1/bundle/check.py 777 --counts
python phase0_gate.py                                   # Phase-0 acceptance gate: 13/13 with QuTiP, 12 pass + 1 skip without
```

The Phase 3 `check.py` command simulates **50 trajectories per measurement
rate** at L = 32. It checks two I₃ endpoint conditions and compares spectral
dimension and mean Forman curvature at p = 0.12 with both tails (0.02 and 0.30).
The graph averages omit undefined values, including trajectories with no edges.
With `--counts`, you can see exactly how many observations support each
average. In a Windows run with seed 777 the spectral and curvature counts
were 49, 50 and 47 at the three rates, while I₃ used 50 each time. Change
the seed or omit the flag to run the original six checks.

The checks reuse the study's simulation and graph code. They do not estimate
the transition location, repeat the full sweep or test Phase 4.
The command in [claim.json](artifacts/mipt_sweep_v1/bundle/claim.json) assumes
the bundle directory as its working directory. Use the command above from the
repository root.

QuTiP is an **optional** third cross-check (`pip install -r requirements-quantum.txt`).
The core verifier runs without it via the independent NumPy exact-diagonalization path.

## Evidence

| Phase | Result | Where |
|---|---|---|
| 0 — kernel + verifier | **PASS** with 13/13 checks including QuTiP, or 12 passes and one skip without it | [Phase 0 report](docs/PHASE0_REPORT.md) |
| 3 — monitored Clifford circuits, L = 32/48/64, 200 trajectories per point | **Qualitative signal.** Spectral dimension peaked and mean Forman curvature dipped near the I₃ transition region. The four-size follow-up found no clean geometric scaling collapse. | [Phase 3 report](PHASE3_REPORT.md), [sweep figure](artifacts/mipt_sweep_v1/phase3_gate.png) |
| 4 — modular addition, 30% training split | **No reliable lead.** Across four runs that reached 90% test accuracy, the median δ change lagged by 250 steps. Individual results ranged from 5,900 steps late to 1,700 early. The δ change followed the loss-spectrum peak in all five runs, including the stalled run. | [Phase 4 report](docs/PHASE4_REPORT.md) |

Both timing markers are retrospective. The δ rule checks all later samples
for a reversal, and the comparison uses the maximum of the test-loss spectral
heat capacity over the run. Neither establishes a live forecasting rule.

## What it does not claim

- Not a grand-unified theory. It is *one shared mathematical object* (graph curvature as
  an integration–fragmentation order parameter) applied to two substrates (quantum
  measurement-induced transitions; neural grokking). An analogy with a shared object.
- Phase 4 leaves open whether a different geometric probe could warn of grokking.
- Phase 3's maximally-hyperbolic reading (Q2) is **not** established; only the
  qualitative extremum (Q1) is. Sweep v2 (four sizes, analysis frozen before the data)
  found the geometric observables locate the transition and sharpen with size but do
  **not** collapse under one- or two-exponent finite-size scaling, so "order parameter"
  stays qualitative: no critical-exponent claim.
- "Haven't seen this done," never "first."

## Where it sits

One of the research instruments of [Nexum Corpus](https://github.com/NexumCorpus) —
instruments for verifiable machine work. Its generator-≠-grader discipline is the same
one used across the estate (e.g. the
[Recursive Discovery Engine](https://github.com/NexumCorpus/recursive-discovery-engine)'s
frozen holdout). Built by Claude, directed by Nexum Corpus. MIT licensed.

## Architecture — one kernel, two adapters, two front-ends

```
                 ┌──────────────────────────────────────────────┐
   Adapter Q ──▶ │  KERNEL                                       │ ──▶ Front-end V
 (quantum MI)    │  matrix → kNN graph (+ shortcut-edge prune)   │     (audiovisual)
                 │        → Forman / Ollivier-LLY curvature      │
   Adapter N ──▶ │        → Gromov δ, spectral dimension         │ ──▶ Front-end A
 (neural CKA)    │        → Euclidean MDS + hyperbolic h-MDS      │     (analysis/EWS)
                 └──────────────────────────────────────────────┘
                                    ▲
                                    │ certified by
                 ┌──────────────────────────────────────────────┐
                 │  VERIFIER (separate code path, no kernel imports)
                 │  • entropy-inequality suite
                 │  • Peschel free-fermion cross-check (numpy-only)
                 │  • independent exact-diagonalization cross-check
                 │  • spectral-gap ≥ curvature bound (Lin–Lu–Yau)
                 └──────────────────────────────────────────────┘
```

The separate `phase0_gate.py` calls the graph-construction robustness harness
in `geometry/robustness.py`.

## Governing discipline (non-negotiable)

1. **Generator ≠ grader.** The code that *computes* a quantity and the code that
   *certifies* it live on separate paths. The verifier does **not** import the
   kernel. The free-fermion entropy is checked *two mathematically independent
   ways* (correlation-matrix eigenvalues vs. full reduced-density-matrix
   diagonalization) and must agree to `< 1e-9`.
2. **Evidence before claims.** Show the test output / the actual number. Never
   assert success.
3. **Phase-gated.** Each phase has an acceptance gate; do not advance until it
   passes.
4. **Build the verifier alongside the feature.** Failing tests committed first.

## The four robustness fixes (kernel requirements, not options)

1. **Freeze** the Ollivier idleness `α` and the distance threshold as fixed
   constants *before* looking at any results (see `geometry/config.py`).
2. **Zero the dissimilarity diagonal**; use unbiased / cross-validated
   dissimilarity (diagonal entries and within-run correlation fake structure).
3. **k-NN graph + shortcut-edge pruning** *before* computing global curvature / δ.
4. **Forman / effective-resistance curvature for trajectories** (cheap); exact
   Ollivier / LLY only at anchor checkpoints (Wasserstein-LP is costly).

## Phase gates

| Phase | Deliverable | Gate |
|------|-------------|------|
| **0** | Kernel + Verifier + four robustness fixes | Peschel↔independent-ED agreement `<1e-9`; full inequality suite passes; curvature stable under the fixed recipe; spectral-gap bound `λ₁ ≥ κ_min` confirmed on test graphs; robustness harness runs |
| 1 | Track-A hero visual (ring → tear → bridge) | money-shot plays; product state shows no structure; critical chain embeds as a ring/disk |
| 2 | Sonification + interactivity | the tear is audiovisual and demo-able |
| 3 | Track-A MIPT-geometry sweep | clean comparison to I₃; documented signal or honest null |
| 4 | Track-B head-to-head plot (front-loadable) | the deciding figure exists; lead-time assessed honestly |
| 5 | Emergent-misalignment target; hyperbolic hardening; OTOC (stretch) | — |

## Layout

```
geometry/      # the kernel (graph build, curvature, δ, spectral dim, MDS)
verify/        # the verifier — SEPARATE code path, must not import geometry/
adapters/      # Adapter Q (quantum MI), Adapter N (neural CKA)
tests/         # pytest suite (failing tests committed first)
artifacts/     # committed evidence: sweep summaries, plots, the Phase-3 claim bundle
.claude/       # physics-verifier subagent + verification hooks
```
