# inverse_kinematics_prediction

Early experiments (spring 2025) toward learning inverse kinematics for
robot arms. **This repository is archived.** The learned work continued in
[generative-graphik](https://github.com/cjstahoviak/generative-graphik),
a fork of GGIK with the GGIK+ changes and write-up.

What is here:

| Path | Contents |
| ---- | -------- |
| [utils/robot_arm.py](utils/robot_arm.py) | A serial-arm model: forward kinematics, per-joint poses (position and quaternion) and random joint sampling |
| [utils/ik_solver.py](utils/ik_solver.py) | Numerical IK baselines: damped least squares, Jacobian transpose and pseudoinverse |
| [notebooks/data_generator.ipynb](notebooks/data_generator.ipynb) | Builds `data/raw/dataset.csv`: 100,000 random configurations of a 4-joint arm with every joint's pose |
| [notebooks/ik_testing.ipynb](notebooks/ik_testing.ipynb) | Runs the three solvers on one target and compares success, time and the pose reached |
| [notebooks/visualize_arm_configuration.ipynb](notebooks/visualize_arm_configuration.ipynb) | Plots an arm configuration in 3D with Plotly |
| [notebooks/model.ipynb](notebooks/model.ipynb) | An unfinished first pass at a graph network (PyTorch Geometric) |

## Setup

The Conda environment is in `environment.yml`:

```bash
conda env create -f environment.yml
conda activate Inverse-Kinematics-Prediction
```

`model.ipynb` also needs `torch_geometric`, which the environment does not
install.
