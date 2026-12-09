# Shapes and the math

## Count before fitting a network

Each score event contributes one triple: chord quality, beat within the bar, and `(pitch − chord root) mod 12`. Three `[Event]` arrays become **`[Quality, 4, 12]`** counts. Summing over beat gives **`[Quality, 12]`**. Smoothing adds a little of that pooled distribution back to each beat-specific row. Shifting the 12 classes by the chord's root lifts them to **`[128]`** MIDI weights. This is a preference over pitch class, not register: two C's an octave apart get the same multiplier. A separate `[PreviousRegister, Pitch]` table gives the downbeat planner its octave preference.

## A one-line soft landing

For clip $c$ and proposed fill $k$, GPT produces a next-pitch distribution $p_{ckn}$. The chord and register tables give it a weight $w_{cn}$ for landing on pitch $n$:

$$m_{ck} = \sum_n p_{ckn} w_{cn}.$$

`landing_mass` takes **`[Clip, Candidate, 128]`** and **`[Clip, 128]`**. Insert the singleton axis for candidates before multiplying, then reduce over pitch. Keep the mass *before* normalizing: a bar leading naturally into many plausible notes should get more weight. The Markov backward message in `probability.py` illustrates exact summation over a compact transition state; the GPT sampler instead compares a finite batch of proposed fills.

## What to check, and when

- **Static shape:** logits are `[Clip, Beat, 128]`; target pitches and the scoring mask are `[Clip, Beat]`. Training and held-out clips can have different leading extents, but their beat widths agree.
- **Runtime contract:** `score_batch` checks those shared pitches/mask axes again at the data boundary. Sum loss and the number of scored positions, then divide once across batches so a short final batch does not get overweighted.
- **Semantic tests:** shape alone cannot tell you that a square transition matrix was transposed, that a pitch mask was associated with the wrong clip, or that two performances of one tune leaked across partitions. Use unequal extents and the *square* case, a scalar oracle, explicit split tests, and the actual pitch constraints.

The [runtime shapes prototype](https://github.com/stroxler/pyrefly-shape-library-prototypes/blob/runtime-shapes-v0/runtime-shapes-v0/REPORT.md) suggests a natural extension: declare a chart request once, with shared beat axes for chord labels, note weights and pinned notes, then generate both valid requests and one-field mismatch tests. The same contract would help a notebook or JSON upload; there is no need to add a FastAPI server to the current static viewer. This starter uses a small explicit eager check, not the prototype's annotation-derived runtime engine.

## Two array libraries

The Torch pipeline uses native shape annotations. `jax_kernels.py` spells the same axes with runtime jaxtyping declarations and provides runnable companion kernels. The parity tests share actual counts and MLP parameter values, including the transpose between Torch and JAX weight conventions. Where operator-level stubs are gradual, the tests are the evidence—not a zero-error claim about the entire JAX operator graph.
