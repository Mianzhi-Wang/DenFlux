# DenFlux: A Process-Based Computational Framework for TDP Baseline Correction

[![PyPI Version](https://img.shields.io/pypi/v/denflux.svg)](https://pypi.org/project/denflux/)
[![GitHub Release](https://img.shields.io/github/v/release/Mianzhi-Wang/DenFlux?include_prereleases)](https://github.com/Mianzhi-Wang/DenFlux/releases)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**DenFlux** is an open-source Python framework designed to dynamically reconstruct the corrected zero-flow baseline for Granier thermal dissipation probes (TDP).

Conventional zero-flow assumption methods often do not account for nocturnal stem rehydration, potentially leading to systematic baseline shifts and the underestimation of sap flux density. By integrating ecophysiological theory with Random Forest (RF) machine learning, DenFlux corrects these shifts to ensure higher accuracy sap flow estimations.

> **Are you an R user?**
> We have an R package! Check out [**denfluxR**](https://github.com/Mianzhi-Wang/denfluxR) to run the DenFlux engine within your R workflow.

---

## 1. Installation

DenFlux is hosted on the official Python Package Index (PyPI). You can install it instantly via `pip`. This will also automatically install all required dependencies (e.g., `pandas`, `scikit-learn`).

```bash
pip install denflux
```

*Tip for upgrading:* To ensure you have the latest analytical algorithms and bug fixes, run `pip install denflux --upgrade`.

## 2. Quick Start (Python API)

DenFlux is built as a transparent, research-grade engine. It hides the complexity of machine learning hyperparameter tuning while keeping the ecological parameters fully accessible.

```python
import pandas as pd
from denflux.core import process

# 1. Load your raw dataset
df_raw = pd.read_csv('data/example_data.csv')

# 2. Run the core processing engine
df_processed = process(
    df=df_raw,
    time_col='Time',          # Specify your timestamp column
    dayfirst=True,            # Set to True if dates are DD/MM/YYYY
    Radiation='PAR',          # Solar radiation column for day/night split
    growstart=5,              # Start month of growing season
    growend=9,                # End month of growing season
    night_threshold=10,       # Radiation < 10 is considered night
    diagnostic_plots=False    # Set to True for troubleshooting & ML evaluation only
)

# 3. Export the shift-corrected sap flow data
df_processed.to_csv('data/corrected_sapflow.csv')
```

**Tip:** To see the full list of all 20+ configurable parameters (including Granier's calibration coefficients $\alpha/\beta$ and advanced RF hyperparameters), run `help(process)` in your Python console.

## 3. Required Data Format

To ensure the physical formulas and machine learning models correctly pair the sap flow sensors with their corresponding dendrometers, `denflux` expects specific column naming conventions:

| Variable category | Expected column name | Example unit | Description |
| :--- | :--- | :--- | :--- |
| **Timestamp** | `Time` | `YYYY/MM/DD hh:mm:ss` | The column containing timestamps. *Date format strings can be auto-detected or explicitly configured in the engine*. |
| **TDP Sensor Data** | `dT1`, `dT2`, `dT3`... | °C | The temperature ($\Delta T$) or voltage ($\Delta V$) difference from TDP sensors. **A numerical suffix is strictly required** to pair it with the corresponding dendrometer. *Specific units are flexible because they cancel out mathematically.* |
| **Dendrometer Data** | `den1`, `den2`, `den3`... | μm | Cleaned stem radial displacement readings. **The numerical suffix must strictly match** its corresponding TDP sensor (e.g., `den1` pairs with `dT1`). *Specific units are flexible because they cancel out mathematically.* |
| **VPD** | `VPD` | kPa | Vapor pressure deficit. If not provided, the engine will automatically calculate it using `Tair` and `RH`. |
| **Air Temperature** | `Tair` | °C | Mandatory *only if* VPD is not provided. |
| **Relative Humidity** | `RH` | % or decimal (0-1) | Mandatory *only if* VPD is not provided. |
| **Radiation** | `PAR` | μmol m⁻² s⁻¹ | Solar radiation used to dynamically determine day/night periods based on a user-defined threshold. *Column name can be configured in the engine*. |

*Note: You do not need to alter your raw data files. You can rename your columns using `pandas.DataFrame.rename()` immediately after loading your dataset in Python.*

## 4. Interactive Tutorial

For a deep dive into the methodology, including how to visualize the reconstructed baseline, evaluate model performance, and extract specific output variables (such as J, K, and the corrected Baseline), please see our highly detailed interactive tutorial on GitHub:

**[Open the DenFlux Tutorial (Jupyter Notebook)](https://github.com/Mianzhi-Wang/DenFlux/blob/main/DenFlux_Tutorial.ipynb)**

## Bonus: Standalone Desktop App (GUI)

Not a programmer? No problem.
We provide a standalone desktop executable (.exe) for Windows users. It includes the identical pipeline behind a graphical interface—complete with progress tracking, diagnostic warnings, and one-click CSV exporting.

* **Download:** Go to the [GitHub Releases](https://github.com/Mianzhi-Wang/DenFlux/releases) tab to download the latest `DenFlux_GUI.zip`.
* **Usage:** Simply unzip and run the executable. No Python installation or coding required.

## 5. The Science: Core Analytical Framework

The DenFlux pipeline processes data through three key phases to eliminate subjective baseline assumptions:

1. **Component Partitioning (OLS Regression):**
   Initial nocturnal sap flux (J_n0) is partitioned into transpiration (E, driven by VPD) and stem refilling (R, indicated by stem diameter changes), plus a constant intercept (c) representing the potential systematic sap flow shift. This multiple linear regression is applied night-by-night to extract valid physiological parameters.

2. **Machine Learning Imputation:**
   For statistically complex nights where linear assumptions are unmet, DenFlux deploys a **Random Forest Regressor** to estimate E and R based on learned environmental features.

3. **Corrected Baseline Reconstruction:**
   By evaluating the night-specific sap flow difference (c'), DenFlux analytically derives the corrected baseline mathematically linked to Granier's empirical coefficients ($\alpha$ and $\beta$). These calculated anchor points are then interpolated to generate a continuous baseline time series for the final sap flux (J) computation.

## 6. Citation

If you use DenFlux in your research, please cite our manuscript. A permanent DOI will be updated upon publication.

> **[Wang M], et al. (In Review).** *[Paper Title]*. Submitted to [Journal Name].

```bibtex
@article{denflux_under_review,
  title={[Paper Title]},
  author={[Author 1 and Author 2 and Author 3]},
  journal={Submitted to [Journal Name]},
  year={2026},
  note={Under Review}
}
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
