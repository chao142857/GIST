# Third-Party Sources and Licensing

The repository license applies to original research contributions. Retained source notices and the texts below apply to upstream material and derivatives. No endorsement by upstream authors is implied.

| Source | Version checked | License and treatment |
|---|---|---|
| [IIT DLS Lab basic-locomotion-isaaclab](https://github.com/iit-DLSLab/basic-locomotion-isaaclab/tree/8bda7c7df8b223acf649e0b212635a92c8528900) | `8bda7c7df8b223acf649e0b212635a92c8528900` | BSD-3-Clause. External framework and task configuration concepts. [text](LICENSES/IIT-DLS-BSD-3-Clause.txt) retained |
| [LeggedManip_Lab](https://github.com/zzzJie-Robot/LeggedManip_Lab/tree/4e12109d1eccb1d9da2e4a35f189fabea3f13677) | `4e12109d1eccb1d9da2e4a35f189fabea3f13677` | Apache-2.0. Historical framework and task adapters. [original license/copyright text](LICENSES/LeggedManip_Lab-Apache-2.0.txt) retained |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab/tree/b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8) | Source revision linked here | BSD-3-Clause. External simulator framework with [license](LICENSES/IsaacLab-BSD-3-Clause.txt) |
| [RSL-RL](https://github.com/leggedrobotics/rsl_rl/tree/v5.0.1) | 5.0.1 | BSD-3-Clause. Historical training dependency with [license](LICENSES/RSL-RL-BSD-3-Clause.txt) retained |
| [SGS paper](https://arxiv.org/abs/2610.12465v1) | v1, §3.2 and Appendix B.2 | Comparison method credited to Zhang et al. Results only |

The historical sources above document the project's origins. The present tree contains benchmark interfaces and results. Simulation requires separate installations of Isaac Lab and its dependencies. The hand reset generator also uses MuJoCo.

The ANYmal-D, SharpaWave and Franka models are external inputs. The arm benchmark generates its collision files locally from user-supplied Factory assets. The included table is a procedural primitive. The repository excludes simulator binaries, third-party robot models, derived collision meshes, training trajectories and policy checkpoints.
