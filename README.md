# PI-MDFML: Physics-Informed Multi-domain Deep Fusion Learning for Groundwater Source Identification

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A deep learning framework for identifying unknown groundwater contamination sources using **physics-informed neural networks with a differentiable forward model**.

## 🏆 Key Results

| Scenario | RMSE | vs Best Baseline |
|---|---|---|
| **Boundary Known** | **16.6 m** | 1.1m better than MLP |
| **Boundary Unknown** | **17.0 m** | 0.9m better than MLP |
| +20% Noise | 25.1 m | Robust |
| 95% Coverage | 91.2% | Well-calibrated |
| **Cape Cod Real Validation** | **3.3 km** | Within 7.2 km plume |

## 🔬 Innovations

1. **Contrastive Learning Auxiliary Branch** — Infers hydraulic boundaries from concentration patterns (innovation 1)
2. **Physics-Guided Positional Encoding** — Embeds physical time/space into Transformer (innovation 3)
3. **Differentiable Physics Forward Model** — End-to-end physics constraint via advection-dispersion equation (innovation 5)

## 📁 Repository Structure

```
boundary_unknown/
├── data/
│   ├── generate_synthetic.py     # Gaussian synthetic data generator
│   └── generate_modflow.py       # MODFLOW 6 data generator
├── models/
│   ├── pi_mdfml.py               # Main PI-MDFML model
│   ├── physics_forward.py        # Differentiable physics forward model
│   └── train.py                  # Training utilities
├── validation/
│   └── real_data_validator_v2.py # Cape Cod real data validation
├── results/                      # Pre-computed experiment results
├── paper/                        # LaTeX source for paper
├── paper_figures/                # Figures for paper
├── cape_cod_data/                # USGS Cape Cod dataset
├── modflow_exe/                  # MODFLOW 6 executable
├── v9_complete.py                # Main training script
├── ablations_v9.py               # Ablation study (5 seeds)
├── train_physics_v4.py           # Physics-constrained training
├── validate_cape_cod.py          # Cape Cod validation script
└── requirements.txt
```

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train PI-MDFML (synthetic data)
python v9_complete.py

# Run ablation study (5 seeds, ~2 hours)
python ablations_v9.py

# Physics-constrained training (~1 hour)
python train_physics_v4.py

# Validate on Cape Cod real data
python validate_cape_cod.py
```

## 📊 Results

| Method | Known Boundary | Unknown Boundary | Physics | Uncertainty |
|---|---|---|---|---|
| Grid Search | 36.3 m | — | ❌ | ❌ |
| EnKF | 35.7 m | — | ✅ | ✅ |
| MLP | 17.7 m | 17.9 m | ❌ | ❌ |
| LSTM+CNN | 23.2 m | 23.2 m | ❌ | ❌ |
| **PI-MDFML (Ours)** | **16.6 m** | **17.0 m** | **✅** | **✅** |

## 🌍 Real Data Validation

Validated on the **USGS Cape Cod Toxic Substances Hydrology dataset** (DOI: 10.5066/F7DN448N):
- 604 monitoring wells, 40 years of data (1978-2018)
- Predicted source within **3.3 km** of the known wastewater disposal beds
- Plume length: 7.2 km → prediction well within plume

## 📄 Paper

Under review at **Water Resources Research (AGU)**.

## 📧 Contact

For questions, please open an issue or contact the authors.

## 📚 Citation

```bibtex
@article{PI-MDFML,
  title={PI-MDFML: Physics-Informed Multi-domain Deep Fusion Learning for Groundwater Source Identification},
  author={},
  journal={Water Resources Research},
  year={2026}
}
```
