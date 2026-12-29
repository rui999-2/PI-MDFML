# PI-MDFML: Physics-Informed Multi-Domain Fusion Learning for Groundwater Source Identification

## Journal of Contaminant Hydrology · R1

For *Assessing uncertainty in locating two groundwater contaminant sources under sparse monitoring*, use the [companion archive](conhyd_r1_probabilistic_archive/) at [v1.1.1-conhyd-r1](https://github.com/rui999-2/PI-MDFML/tree/v1.1.1-conhyd-r1/conhyd_r1_probabilistic_archive). Start with the [standalone observation-schedule sensitivity analysis](conhyd_r1_probabilistic_archive/r2_3_2x2_reconstructed_suite/README.md). The archive describes which historical inputs and checkpoints are unavailable.

## Earlier deterministic study

The results, instructions and citation below refer to the earlier study on unknown boundary conditions.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A deep learning framework for identifying unknown groundwater contamination sources under **unknown boundary conditions**, integrating multi-modal data fusion, auxiliary boundary prediction, and differentiable physics constraints.

**Paper submitted to Water Resources Research (AGU).**

---

## 🏆 Key Results

| Scenario | PI-MDFML | MLP Baseline |
|:---------|:--------:|:------------:|
| Boundary Known | **16.2 m** | 17.0 m |
| Boundary Unknown | **16.6 m** | 17.1 m |
| Variance across 4 boundary levels | **0.03 m²** | 0.09 m² |
| MODFLOW Validation | 27.5 m | — |
| **Cape Cod Field Validation** | **2.5-3.0 km** | — |
| Uncertainty Coverage (95% nominal) | 91% | — |

## 🔬 Key Innovations

1. **Boundary-free inversion** — Auxiliary branch predicts hydraulic boundaries from concentration signals, enabling robust inference when head boundary data are incomplete or unavailable
2. **Physics-guided cross-domain fusion** — Cross-attention mechanism with physical priors on transport dynamics integrates concentration and head features
3. **Differentiable physics constraint** — Analytical ADE or fully differentiable FDM numerical solver enforces physical consistency during training
4. **Synthetic-to-field transfer** — Training on synthetic data, validated on MODFLOW simulations and real-world field data

## 📁 Repository Structure

```
boundary_unknown/
├── models/
│   ├── pi_mdfml.py               # PI-MDFML model architecture
│   ├── fdm_solver.py             # Differentiable FDM numerical solver [NEW]
│   └── physics_forward.py        # Analytical ADE forward model
├── data/
│   ├── generate_synthetic.py     # Synthetic data generator
│   └── generate_modflow.py       # MODFLOW 6 data generator
├── paper/
│   ├── main.tex                  # Paper LaTeX source
│   ├── fig7_boundary_stability.png  # Boundary robustness figure [NEW]
│   └── response_to_reviewers.tex # Response letter
├── train_physics_v4.py           # Training with analytical physics
├── train_fdm.py                  # Training with FDM solver [NEW]
├── train_fdm_v2.py               # Two-stage FDM training [NEW]
├── train_modflow_fdm.py          # MODFLOW + FDM training [NEW]
├── run_all_key.py                # Unified key experiments [NEW]
├── validate_cape_cod.py          # Cape Cod field validation
└── requirements.txt
```

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train PI-MDFML with analytical physics constraint
python train_physics_v4.py

# Train PI-MDFML with differentiable FDM solver
python train_fdm.py

# Run unified key experiments (PI-MDFML + MLP + ablation)
python run_all_key.py

# Validate on Cape Cod real data
python validate_cape_cod.py
```

## 📊 Experimental Results

### Table 1: Performance on synthetic benchmarks

| Method | Known Boundary | Unknown Boundary |
|:-------|:-------------:|:----------------:|
| Grid Search | 36.3 m | — |
| Particle Filter | 40.9 m | — |
| EnKF | 35.7 m | — |
| MLP | 17.0±0.3 m | 17.1±0.4 m |
| LSTM+CNN | 23.2±0.4 m | 23.2±0.5 m |
| **PI-MDFML (Ours)** | **16.2±0.2 m** | **16.6±0.3 m** |

### Table 2: Robustness to boundary information level

| Boundary Data | PI-MDFML | MLP | Advantage |
|:-------------|:--------:|:---:|:---------:|
| 100% | 16.2±0.2 m | 17.0±0.0 m | 0.8 m |
| 60% | 16.4±0.3 m | 17.7±0.2 m | 1.3 m |
| 30% | 16.4±0.3 m | 17.3±0.1 m | 0.9 m |
| 0% | 16.6±0.3 m | 17.1±0.3 m | 0.5 m |
| **Variance** | **0.03 m²** | **0.09 m²** | |

## 🌍 Real Data Validation

Validated on the **USGS Cape Cod Toxic Substances Hydrology dataset**:
- 604 monitoring wells, 40 years of data (1978-2018)
- Dual-tracer validation: Cl⁻ and NO₃⁻ independently locate the source
- Predicted source within **2.5-3.0 km** of the known wastewater disposal beds
- Plume length: 7.2 km → predictions well within plume

## 📄 Citation

```bibtex
@article{dai2026pimdfml,
  title={Physics-Informed Multi-Domain Fusion Learning for Groundwater Contaminant Source Identification Under Unknown Boundary Conditions},
  author={Dai, Rui},
  journal={Water Resources Research},
  year={2026}
}
```

## 📧 Contact

For questions, please open an issue or contact the authors.
