# Error-driven adaptive quantum simulation of open quantum dynamics

Companion Python notebooks for the four-site Fenna–Matthews–Olson (FMO) simulations by **Teng Ma, Shintaro Ae, Alexander Yosifov, and Jinzhao Sun**.

How much does an adaptive time step improve accuracy for a fixed number of circuit updates? The notebooks follow an excitation initially at site 6, select Pauli rotations by orthogonal matching pursuit (OMP), and compare the simulated dynamics with the exact solution of the master equation.

![Site 6 population and global Frobenius error over 888 updates. Adaptive steps track the exact population more closely than fixed steps.](docs/fmo-stepping.png)

After 888 updates with the doubled-register encoding, the adaptive run gives a site 6 population of **0.271** near 1 ps, close to the exact value of **0.276**. The fixed-step run gives **0.034**. The plot shows the raw simulated populations, including a brief negative value in the fixed-step run. The doubled-register update does not enforce positivity.

## Quick start

Use Python 3.11. From the repository root, run the following commands on macOS or Linux.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-fmo.txt
python -m pip install jupyterlab
python -m jupyterlab
```

Open [the FMO notebooks](GITS_Package/main_v7_time/) in JupyterLab. They construct the Hamiltonian and initial state directly and run on a classical computer. Keep the `GITS_Package/` and `MT_QI_Basic/` directories together at the repository root. The mixed-state notebooks also import a helper from `GITS_Package/main_v1_RandomAdded/` through `select_Pauli.py`.

### Compare adaptive and fixed steps

Choose an encoding below and run the three notebooks in order. The simulation notebooks default to dephasing alone. To reproduce the example above and the dynamics in Fig. 3, set the following flags in **both** simulation notebooks before running all cells. This enables dephasing, trapping, and uniform loss.

```python
include_dephasing = True
non_Hermitian = True
```

| Encoding | 1. Fixed steps | 2. Adaptive steps | 3. Compare results |
|---|---|---|---|
| DS · doubled-register | [dyntau0](GITS_Package/main_v7_time/v7_step_compression_DS_dyntau0.ipynb) | [dyntau1](GITS_Package/main_v7_time/v7_step_compression_DS_dyntau1.ipynb) | [DS comparison](GITS_Package/main_v7_time/v7_step_compression_DS_compare.ipynb) |
| SS · mixed-state | [dyntau0](GITS_Package/main_v7_time/v7_step_compression_SS_dyntau0.ipynb) | [dyntau1](GITS_Package/main_v7_time/v7_step_compression_SS_dyntau1.ipynb) | [SS comparison](GITS_Package/main_v7_time/v7_step_compression_SS_compare.ipynb) |

DS encodes the column-stacked density matrix on four qubits and tracks its norm classically. SS uses a shared two-qubit circuit to prepare the eigenstates and stores their weights classically.

### Reference results

The table gives the global Frobenius error at the last recorded time of each run. Each pair uses the same number of updates. The final times can differ slightly because the adaptive solver takes only complete steps.

| Encoding | Steps per run | Fixed time (ps) | Adaptive time (ps) | Fixed error | Adaptive error |
|---|---:|---:|---:|---:|---:|
| DS | 888 | 0.997505 | 0.997505 | 0.341 | 0.00963 |
| SS | 765 | 0.994500 | 0.998040 | 0.326 | 0.00599 |

## How the circuit adapts

1. **OMP selects a rotation** by maximizing the absolute value of the real inner product between its tangent vector and the current residual. The solver then refits the angle rates of all selected rotations together.
2. **OMP with parameter tuning (OMP-PT) reuses gates** by fitting the existing rotations first. It expands the circuit only if the residual norm exceeds the tolerance and a candidate can improve the fit.
3. **Adaptive stepping chooses the step size** from the local error estimate $\eta\tau + \kappa\tau^2$, where $\eta$ is the residual norm and $\kappa$ is the error curvature. The notebooks measure the actual error separately by exact propagation.

| Parameter in the compression notebooks | DS | SS | Reference value |
|---|---|---|---:|
| Residual norm tolerance | `eta_tol` | `epmax` | `1e-3` per ps |
| Local error target for adaptive steps | `local_error_tol` | `vepmax` | `1e-4` |

## Guide to the figures

The code uses zero-based site indices. The paper’s sites 3–6 correspond to `sites = [2, 3, 4, 5]`, with `init_site = 5` and `sinking_site = 2`. Times are in picoseconds.

The flag pairs below are ordered as `(include_dephasing, non_Hermitian)`.

| Experiment | Notebooks | Flag pairs |
|---|---|---|
| OMP convergence, Figs. 2 and S3 | [DS single-step](GITS_Package/main_v7_time/v7_single_step_DS.ipynb) or [SS single-step](GITS_Package/main_v7_time/v7_single_step_SS.ipynb) | `(True, False)` and `(False, True)` |
| Local and global errors, Fig. 3 | Fixed, adaptive, then comparison | `(True, True)` |
| Pauli rotation counts, Figs. 4 and S4 | Single-step OMP and fixed-step OMP-PT on the same grid | `(True, False)` |
| Site populations, Figs. 5 and S5 | Fixed and adaptive OMP-PT | `(True, True)` and `(False, True)` |

For the rotation-count comparison, set `N` and `tau_fix` in the single-step notebook to match the fixed-step compression run. Use 1,406 steps of `7e-4` ps for DS and 6,121 steps of `1.6317247751000105e-4` ps for SS.

## Reading the outputs

Paths below are relative to `GITS_Package/main_v7_time/`. The compression notebooks save DS results in `data/step_compression_DS/`, SS results in `data/`, and plots under `figs/`. To revisit a particular pair, set `fixed_result` and `adaptive_result` to the two saved `.npz` filenames in the comparison notebook.

- `tlist` contains the output times, including the initial time. `tau_list` contains the step sizes.
- `populations` and `populations_exact` give the simulated and reference populations in site order.
- `local_error` compares each update with exact propagation from that step’s **simulated starting state**. `global_error` compares each output with exact evolution from the **original initial state**.

## Citation

If you use these simulations, please cite Teng Ma, Shintaro Ae, Alexander Yosifov, and Jinzhao Sun, *Error-driven adaptive quantum simulation of open quantum dynamics*.
