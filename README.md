# GIST

**More Tasks, Less Signal: Generalizing Interaction Feedback for Success Tracking in Adaptive Curricula**

Chao Tang · Lijun Liu · Kaihua Tang · Donghua Zhao<sup>†</sup> · Xian-Sheng Hua<br>
Tongji University, Shanghai, China · <sup>†</sup> Corresponding author

[Paper (arXiv:2612.22333)](https://arxiv.org/abs/2612.22333) · [Project website](https://gist-rl.github.io/) · [Interactive results](https://gist-rl.github.io/#results) · [Evidence](https://gist-rl.github.io/?audit=counts#evidence) · [Film](https://gist-rl.github.io/#film) · [Simulation clips](https://gist-rl.github.io/#clips)

[![Watch the film. ANYmal-D crosses a narrow beam, SharpaWave turns a cube and Franka assembles a gear.](assets/demos/gallery.webp)](https://gist-rl.github.io/#film)

When a robot learns to cross one gap, what does that tell us about the next gap? **GIST** uses task descriptions and recent outcomes to estimate the probability of success across related tasks, including ones the robot has yet to try. A curriculum can then use those estimates to choose what to practice.

This release contains three simulation benchmarks, their evaluation interfaces, and aggregate results. Bring your own controller. Training pipelines, curriculum algorithms, and model weights are outside the scope of this release.

## Benchmarks

| Environment | Training configurations | Held-out evaluation | Results |
| --- | ---: | --- | --- |
| [ANYmal-D locomotion](benchmarks/anymal_locomotion/) | 104,000 | 2,080 routes across 13 terrain families | [JSON](results/anymal_locomotion_main_results.json) |
| [SharpaWave in-hand manipulation](benchmarks/sharpawave_inhand/) | 1,000,000 | 1,280 hard tasks × 4 grasps across 5 families | [JSON](results/sharpawave_inhand_main_results.json) |
| [Franka nut threading](benchmarks/franka_nut_threading/) | 32,768 · 1M · 4M | 3,456 tasks across 12 geometries and 3 starting conditions | [JSON](results/franka_nut_threading_main_results.json) |

## Main results

[![Mean held-out success. ANYmal-D 75.2%, SharpaWave 45.8%, and Franka 35.9%, 46.5%, and 54.6% as the pool grows.](assets/figures/results.svg)](https://gist-rl.github.io/#results)

The bars and lines show mean held-out success in simulation. **SGS** uses the sharp kernel, **kNN** denotes kNN-SGS, and **GSGS** denotes Grid-SGS. Each arm point uses the same 5,000-update budget. The horizontal axis uses a logarithmic scale.

- **Locomotion.** GIST reached 75.2% across four seeds, 11.9 percentage points above SGS.
- **Dexterity.** GIST reached 45.8% macro success across three seeds, 4.4 points above kNN-SGS (41.3%). The gains were 18.4 points on fingertip lift and 9.2 on polyhedron reorientation. We calculate differences before rounding the means.
- **Assembly.** As the task pool grew from 32,768 to 4 million, SGS fell from 34.3% to 2.0%. GIST rose from 35.9% to 54.6%. Grid-SGS reached 31.1% at 4M. The 1M result varied substantially across seeds.

<details>
<summary>All six methods at each pool size</summary>

| Method | ANYmal-D | SharpaWave | Franka 32K | Franka 1M | Franka 4M |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 57.6% | 39.0% | 5.0% | 1.8% | 3.3% |
| SGS | 63.3% | 37.4% | 34.3% | 29.3% | 2.0% |
| kNN-SGS | 58.3% | 41.3% | 9.5% | 21.0% | 21.1% |
| Grid-SGS | 58.4% | 37.1% | 34.8% | 35.5% | 31.1% |
| **GIST** | **75.2%** | **45.8%** | **35.9%** | **46.5%** | **54.6%** |
| GIST-Opt | 73.6% | 40.8% | 24.2% | 39.6% | 43.5% |

The JSON files include standard deviations. The locomotion and in-hand manipulation files also report PLR and SGS-default.

</details>

### What changes as the pool grows?

With about **122×** as many nut-threading tasks, recent effective feedback per task dropped by a factor of **158**. [Explore the feedback density](https://gist-rl.github.io/#overview).

In a separate [counts-only replay](https://gist-rl.github.io/?audit=counts#evidence), GIST received task descriptions and the same success and attempt counts as SGS. Squared error dropped by **71–89%** across the five pools. At 4M, the three **6,000-update** checkpoints gave mean squared errors of 0.0608 for SGS and 0.0071 for GIST. GIST achieved 0.943 AUROC on tasks that SGS scored zero.

## Simulation demos

[Watch the film (1:50)](https://gist-rl.github.io/#film) or [browse all 21 clips](https://gist-rl.github.io/#clips). The film illustrates how GIST shares feedback across tasks, then shows four complete ANYmal-D courses (S1–S4) side by side, followed by the hand and arm demonstrations. These are selected demonstrations. The benchmark scores above come from the held-out task catalog.

**[ANYmal-D · 13 terrains](https://gist-rl.github.io/#anymal)**

[Stairs](https://gist-rl.github.io/assets/clips/anymal/01.mp4) · [Contour](https://gist-rl.github.io/assets/clips/anymal/02.mp4) · [Gap](https://gist-rl.github.io/assets/clips/anymal/03.mp4) · [Maze](https://gist-rl.github.io/assets/clips/anymal/04.mp4) · [Pit](https://gist-rl.github.io/assets/clips/anymal/05.mp4) · [Parallel boxes](https://gist-rl.github.io/assets/clips/anymal/06.mp4) · [Box climb](https://gist-rl.github.io/assets/clips/anymal/07.mp4) · [Inverted slope](https://gist-rl.github.io/assets/clips/anymal/08.mp4) · [Stepping stones](https://gist-rl.github.io/assets/clips/anymal/09.mp4) · [Box jump](https://gist-rl.github.io/assets/clips/anymal/10.mp4) · [Floating island](https://gist-rl.github.io/assets/clips/anymal/11.mp4) · [Balance beam](https://gist-rl.github.io/assets/clips/anymal/12.mp4) · [Radial beam](https://gist-rl.github.io/assets/clips/anymal/13.mp4)

**[SharpaWave · 5 skills](https://gist-rl.github.io/#dexhand)**

[Pen spinning](https://gist-rl.github.io/assets/clips/dexhand/01.mp4) · [Axial rolling](https://gist-rl.github.io/assets/clips/dexhand/02.mp4) · [Six-face reorientation](https://gist-rl.github.io/assets/clips/dexhand/03.mp4) · [Fingertip spin](https://gist-rl.github.io/assets/clips/dexhand/04.mp4) · [Bottle opening (BC + DAgger)](https://gist-rl.github.io/assets/clips/dexhand/05.mp4)

**[Franka · 3 assembly tasks](https://gist-rl.github.io/#franka)**

[M16 nut threading](https://gist-rl.github.io/assets/clips/franka/01.mp4) · [Peg insertion](https://gist-rl.github.io/assets/clips/franka/02.mp4) · [Gear assembly](https://gist-rl.github.io/assets/clips/franka/03.mp4)

## Getting started

Run the CPU checks from the repository root with Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

These tests cover terrain meshes, stable arrival, hand catalog splits, observation packing, nested arm pools, and geometric tolerances. For simulation, use a separate GPU-enabled Isaac Lab environment. Each benchmark guide lists the required robot assets and how to evaluate a controller.

## Keywords

- **Research problem** — robot reinforcement learning, automatic curriculum learning, task selection, sparse interaction feedback, large task spaces, cross-task generalization
- **Success estimation** — online success probability estimation, task descriptors, competence estimation, recency weighting, per-task counts, stale estimates
- **Evaluation** — held-out success, frozen-policy rollouts, counts-only replay, probability calibration, squared error, AUROC, task-pool scaling
- **Robotics** — quadruped locomotion, procedural terrain, dexterous in-hand manipulation, contact-rich assembly, nut threading
- **Platforms** — ANYmal-D, SharpaWave, Franka, NVIDIA Isaac Lab, PhysX, MuJoCo

## Acknowledgements

This work was supported by the National Natural Science Foundation of China (Grant No. 52675344).

The computations in this paper were supported by Tongji University Intelligent Computing Center.

## License

See [LICENSE](LICENSE), [NOTICE](NOTICE), and [third-party sources](THIRD_PARTY.md). Robot models and simulator binaries are obtained separately.
