# inverse_kinematics_prediction

Supervised learning for inverse kinematics (March to April 2025, with
Gabriel Urbaitis): predicting a robot arm's joint angles directly from its
end-effector pose. Standalone work from before
[GGIK+](https://github.com/cjstahoviak/generative-graphik), which took a
different, generative approach.

What is here:

| Path | Contents |
| ---- | -------- |
| [utils/robot_arm.py](utils/robot_arm.py) | A serial-arm model: forward kinematics, per-joint poses (position and quaternion) and random joint sampling |
| [utils/ik_solver.py](utils/ik_solver.py) | Numerical IK baselines: damped least squares, Jacobian transpose and pseudoinverse |
| [notebooks/data_generator.ipynb](notebooks/data_generator.ipynb) | Builds `data/raw/dataset.csv`: 100,000 random configurations of a 4-joint arm with every joint's pose |
| [notebooks/ik_testing.ipynb](notebooks/ik_testing.ipynb) | Runs the three solvers on one target and compares success, time and the pose reached |
| [notebooks/visualize_arm_configuration.ipynb](notebooks/visualize_arm_configuration.ipynb) | Plots an arm configuration in 3D with Plotly |
| [notebooks/model.ipynb](notebooks/model.ipynb) | A first learned model: a small graph network (PyTorch Geometric) trained to map the end-effector pose to joint angles. Unfinished, and not yet run |

## Setup

The Conda environment is in `environment.yml`:

```bash
conda env create -f environment.yml
conda activate Inverse-Kinematics-Prediction
```

`model.ipynb` also needs `torch_geometric`, which the environment does not
install.
