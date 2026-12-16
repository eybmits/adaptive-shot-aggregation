<div align="center">

# From Quantum Shots to Training Data

### Reorganizing Measurement Records in Quantum Machine Learning

Markus Baumann<sup>1</sup>, Maximilian Zorn<sup>1</sup>, Thomas Gabor<sup>2</sup>, Claudia Linnhoff-Popien<sup>1</sup>, and Jonas Stein<sup>1</sup>

<sup>1</sup>QAR-Lab, Department of Computer Science, LMU Munich, Munich, Germany<br>
<sup>2</sup>Department of Computer Science, University of Exeter, Exeter, United Kingdom

**Accepted and presented at [IEEE QAI 2026](https://attend.ieee.org/qai-2026/)**<br>
2nd IEEE International Conference on Quantum Artificial Intelligence<br>
Nottingham, UK · 13–16 December 2026

[![arXiv](https://img.shields.io/badge/arXiv-2604.28160-b31b1b.svg)](https://arxiv.org/abs/2604.28160)
[![IEEE QAI 2026](https://img.shields.io/badge/IEEE%20QAI-2026-00629B.svg)](https://attend.ieee.org/qai-2026/)
[![Talk](https://img.shields.io/badge/talk-12%20min%20video-2E7D32.svg)](talk/QAI2026-168_talk_recording.mp4)
[![CI](https://github.com/eybmits/adaptive-shot-aggregation/actions/workflows/verify.yml/badge.svg)](https://github.com/eybmits/adaptive-shot-aggregation/actions/workflows/verify.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**[Paper (PDF)](output/pdf/adaptive_shot_aggregation.pdf)** ·
**[Supplement](output/pdf/adaptive_shot_aggregation_supplement.pdf)** ·
**[Talk video](talk/QAI2026-168_talk_recording.mp4)** ·
**[Reproduction guide](docs/REPRODUCIBILITY.md)**

</div>

---

> **In short.** Quantum machine learning usually averages all measurement shots
> into one expectation value per input. In quantum reservoir computing for
> time-series forecasting, we average **smaller groups of shots** instead and
> choose the group size by validation. This lowers mean forecasting error by
> **9%** across four tasks **at the same quantum cost**, because the spread
> between the groups acts as a free regularizer for the classical readout.

## Why it matters

- **No extra quantum cost.** Only the classical step that turns measured shots
  into training data changes. Circuits and measurement records stay the same,
  so the method also applies to existing shot records, as long as the
  individual shots were kept.
- **Gains on every task.** Under a fixed budget of 10,000 circuit executions
  (500 time steps × 20 shots), grouping lowers mean test error on all four
  forecasting tasks, by 6.5% to 11.1%.
- **Biggest when training data is scarce.** Spending the same budget as 40 shots
  at each of 250 time steps raises the gain to 0.112–0.170 NRMSE. Spreading it
  over 1,000 time steps with 10 shots each shrinks it to 0.008–0.016.
- **A clear mechanism.** For a linear readout with squared loss, training on the
  groups is exactly EV training plus a shot-covariance penalty. A control that
  adds this penalty to EV by hand (Regularized EV) performs almost the same,
  within 0.0021–0.0116 NRMSE.
- **Transfers to real hardware.** On two unmitigated IBM processors, `ibm_fez`
  and `ibm_marrakesh`, grouping improves every task and is more accurate in 19
  of 20 measurement blocks on each processor.
- **Available to every measurement-based reservoir.** Keep the individual shot
  outcomes, and tune the group size together with the ridge strength instead of
  always averaging everything. Once shots are reduced to expectation values,
  other groupings cannot be recovered.

The claims concern how to organize a given measurement record, not quantum
advantage.

## The idea

A quantum experiment measures the same circuit many times; each measurement is
a **shot**. Usually all `N` shots of a time step are averaged into one
expectation value, so every time step becomes one training example. Shot
grouping averages disjoint groups of `k` shots instead, so every time step
becomes `N / k` training examples with the same target.

| Representation | Shots averaged per training example | Examples per time step |
|---|---:|---:|
| Raw | `1` | `N` |
| Grouped | `k` | `N / k` |
| Expectation value (EV) | `N` | `1` |

The group size `k` and the ridge strength are chosen together on chronological
validation data; the test data are used only after that choice. Raw (`k = 1`)
and EV (`k = N`) stay in the search, so Grouped can always fall back to either.

<p align="center">
  <a href="paper/gfx/fig1_shot_organization.pdf">
    <img src="docs/assets/shot_grouping_overview.svg"
         alt="The same measurement record becomes one EV example, several grouped examples, or individual raw examples"
         width="760">
  </a>
</p>

### Why does it help?

For a linear readout with squared loss, the grouped training loss splits
exactly into two parts. At time step $`t`$ there are $`G = N/k`$ groups with mean
features $`\bar{x}_t^{(g)}`$. Their average $`\bar{x}_t`$ is the EV feature vector,
and $`C_{k,t}`$ is the covariance of the group means around it:

```math
\frac{1}{G}\sum_{g=1}^{G}\bigl(y_t-b-w^\top\bar{x}_t^{(g)}\bigr)^2
=\underbrace{\bigl(y_t-b-w^\top\bar{x}_t\bigr)^2}_{\text{EV loss}}
+\underbrace{w^\top C_{k,t}\,w}_{\text{shot-covariance penalty}}
```

The penalty discourages large weights on feature combinations that fluctuate
between groups. On a common feature scale and averaged over random groupings,
it equals the shot covariance times $`\frac{N-k}{k(N-1)}`$, which is 1 at $`k = 1`$
(Raw) and 0 at $`k = N`$ (EV). Choosing `k` therefore mainly chooses a
regularization strength. The [method guide](docs/METHOD.md) gives the procedure
and a practical checklist.

## Results

<p align="center">
  <img src="docs/assets/results_overview.svg"
       alt="Four panels: test error of EV, Grouped and Raw; U-shaped error versus group size k; the same dip below EV on all four tasks; EV minus Grouped with 95% intervals above zero for every task"
       width="560">
</p>

**Balanced budget: 500 time steps × 20 shots.** (a) Test error of EV, Grouped,
and Raw across twenty Mackey–Glass trajectories. (b) Error is U-shaped in the
group size $`k`$; the star marks the validated choice. (c) All four tasks show
the same dip below EV. (d) Paired EV-minus-Grouped test improvements; positive
values favor Grouped. Large markers and bars are means and 95% intervals.
Panels (b, c) use development data and (a, d) test data.

| Task | EV | Grouped | Relative error reduction | 95% interval for EV minus Grouped |
|---|---:|---:|---:|---:|
| Mackey–Glass | 0.4838 | 0.4392 | 9.21% | [0.0372, 0.0519] |
| Santa Fe laser | 0.7644 | 0.6797 | 11.09% | [0.0174, 0.1522] |
| Rössler | 0.4137 | 0.3788 | 8.44% | [0.0139, 0.0559] |
| Sunspots | 0.5531 | 0.5171 | 6.50% | [0.0103, 0.0616] |

Values are mean test NRMSE (normalized root-mean-square error; lower is
better). The relative reduction is `(EV - Grouped) / EV`. Across tasks, mean
NRMSE falls from 0.5537 to 0.5037: a 9.04% reduction at the same quantum
execution cost. Santa Fe was added after the original task outcomes were known;
its intervals are exploratory, not a preregistered confirmation.
[The result guide](docs/RESULTS.md) identifies the source tables.

<p align="center">
  <img src="docs/assets/budget_allocation.svg"
       alt="Four panels, one per task: the gain of Grouped over EV is largest at 250 time steps and shrinks toward zero at 1000 time steps"
       width="560">
</p>

**Same budget, different splits.** EV-minus-Grouped NRMSE when the 10,000
executions are spent on 250, 500, or 1,000 time steps. Moving right spends the
budget on more steps and fewer shots; gains are largest with many shots and few
steps. Markers and bars are means and 95% intervals.

Regularized EV closely matches Grouped. This supports the paper's explanation:
grouping adds a regularization effect from the record's own shot fluctuations.
These results do not establish quantum advantage or one best group size for
every task. Keeping quantum execution cost fixed also does not mean classical
training costs are identical.

The hardware results use archived shots from `ibm_fez` and `ibm_marrakesh`.
They test the grouping procedure on a separate ten-qubit circuit; the simulation
uses six qubits. Each device/task result comes from one acquisition split into
twenty shot blocks. Its intervals describe variation within that acquisition.
See [hardware records and limits](docs/HARDWARE.md).

## Conference talk

<p align="center">
  <a href="talk/QAI2026-168_talk_recording.mp4">
    <img src="docs/assets/talk_thumbnail.jpg"
         alt="Title slide of the IEEE QAI 2026 talk with a play button; opens the 12-minute video"
         width="640">
  </a>
</p>

A 12-minute narrated version of our IEEE QAI 2026 talk is in
[`talk/QAI2026-168_talk_recording.mp4`](talk/QAI2026-168_talk_recording.mp4).
It explains the idea for a machine-learning audience: why grouping shots acts as
a free regularizer, and where it helps most. The narration uses a synthetic voice.

## Start here

Use **Python 3.11**, Git, and a terminal. These commands work on macOS and Linux;
Windows users can use WSL. Run commands from the repository root.

```bash
git clone https://github.com/eybmits/adaptive-shot-aggregation.git
cd adaptive-shot-aggregation
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
make check
```

`make check` runs the implementation tests and checks the saved simulation tables
against their recorded hashes and row counts. It needs only Python dependencies;
it does not run the full simulation or rebuild the paper. Success ends with a
passed test summary and `validated ... and 8 frozen tables`.

If `make` is unavailable, use the same two commands directly:

```bash
python -m pytest -q
python scripts/build_santa_fe_manuscript_results.py --validate-only
```

The lock file gives exact package versions. `requirements.txt` is available for
experiments with other versions; that environment is not the pinned one.

## Choose what to reproduce

You can check the saved evidence and rebuild the paper without an IBM account or
a quantum computer.

| Goal | Command | Extra requirements |
|---|---|---|
| Check tests and saved simulation tables | `make check` | None beyond the Python setup |
| Rerun one complete paper simulation job | `make replay` | Same Python setup; compares 38 saved rows |
| Also check published PDFs and manuscript values | `make verify` | Poppler (`pdfinfo`, `pdftotext`) |
| Reanalyze the archived hardware shots | `make hardware` | Python setup; rewrites hardware tables and Figure 5 |
| Rebuild all figures and paper PDFs | `make figures paper verify` | LaTeX, `latexmk`, and Poppler |
| Rebuild and verify all publication packages | `make all` | Same tools as the paper build |
| Run new simulations | See [the full guide](docs/REPRODUCIBILITY.md#run-new-simulations) | More computation time; a new output directory |

The [reproduction guide](docs/REPRODUCIBILITY.md) gives system installation
commands, expected outputs, the exact paper-to-file map, and separate commands
for the original simulation configurations. Run rebuilds in a disposable clone:
`make hardware`, `make figures`, `make paper`, and `make all` rewrite generated
files. PDF bytes and small floating-point differences can depend on the platform.

Saved evidence and the retained code can be checked and rebuilt. The four source
files hashed for the Mackey–Glass run can be recovered exactly; two older
simulation source hashes are absent from Git history. See
[version history and replay limits](docs/REPRODUCIBILITY.md#version-history-and-replay-limits)
before treating a new run as an exact historical replay.

## Where are the files?

| Location | Contents |
|---|---|
| [`configs/`](configs/) | Frozen experiment settings and the current four-task benchmark |
| [`data/`](data/) | Pinned Santa Fe laser and sunspot time series |
| [`results/`](results/) | Saved simulation results, hardware shots, and provenance records |
| [`scripts/`](scripts/) | Simulation, analysis, plotting, verification, and packaging code |
| [`tests/`](tests/) | Tests for the scientific implementation and reporting rules |
| [`paper/`](paper/) | LaTeX sources and final figures |
| [`output/pdf/`](output/pdf/) | Published paper and supplement PDFs, with checksums |
| [`docs/`](docs/) | [Method](docs/METHOD.md), [results](docs/RESULTS.md), [hardware](docs/HARDWARE.md), [data](docs/DATA.md), [validation](docs/VALIDATION.md), and [reproduction](docs/REPRODUCIBILITY.md) guides |
| [`talk/`](talk/) | Narrated video of the IEEE QAI 2026 talk |

The paper uses the merged tables in
[`results/qai_robust_protocol_santa_fe_manuscript/`](results/qai_robust_protocol_santa_fe_manuscript/).
Its manifest links each table to its original result directory. Older directory
names are retained so those links remain valid. The full reproduction guide
explains which parts of the older runs enter the paper.

## Cite this work

```bibtex
@article{baumann2026quantumshots,
  title = {From Quantum Shots to Training Data: Reorganizing Measurement Records in Quantum Machine Learning},
  author = {Baumann, Markus and Zorn, Maximilian and Gabor, Thomas and Linnhoff-Popien, Claudia and Stein, Jonas},
  year = {2026},
  eprint = {2604.28160},
  archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2604.28160},
  url = {https://arxiv.org/abs/2604.28160}
}
```

GitHub's **Cite this repository** button uses [`CITATION.cff`](CITATION.cff).
See [CONTRIBUTING.md](CONTRIBUTING.md) for corrections and bug reports.

## Acknowledgment

This work was supported by the LMU Sustainability Fund (EfOiE), the German
Federal Ministry of Research, Technology and Space (BMFTR) through QuCUN,
QuaRDS, and CAQAO, the Munich Quantum Valley consortia K5 and K7, and the
Bavarian Ministry of Economic Affairs project 6GQT.

## License

The software and original documentation use the [MIT License](LICENSE).
Included third-party data keep their providers' terms; see
[data provenance](docs/DATA.md). The repository does not relicense those data.
