# Kinematic Alignment in the Local Group

Analysis code for "Barycenter kinematics in Local Group analogues". We test how adding the Local Group barycenter velocity (its speed $v_b$ from the CMB dipole and its alignment $\mu$ with the MW→M31 direction) changes the selection and properties ($v_r$, $v_t$, $M_{\rm LG}$) of LG-analogue halo pairs across 93 AbacusSummit cosmologies.

> Isaac Alexis López-Paredes, and Jaime Ernesto Forero-Romero. 2026. “Barycenter Kinematics in Local Group Analogues.” *The Open Journal of Astrophysics* 9 (December). https://doi.org/10.33232/001c.175890.

## Setup

```bash
pip install -r requirements.txt   # Python 3.12, pinned versions
```

Run the scripts from the repository root and the notebooks from `notebooks/`. The data (`data/`) and outputs (`results/`) are not tracked and are expected in the repository root. To keep them elsewhere, copy `.env.example` to `.env` and set `LGKIN_DIR` (requires `python-dotenv`).

## Data

The analysis starts from 93 halo-pair files, `pairs_AbacusSummit_base_cXXX_ph000_z0.100.hdf5` (one per cosmology, about 65 MB each, 6 GB in total). They are too large for this repository and are hosted in two repositories:

- [forero/KinematicAlignmentLG](https://github.com/forero/KinematicAlignmentLG/tree/main/data), folder `data/`: c000–c158 (72 files);
- [forero/KinAlignDataLG](https://github.com/forero/KinAlignDataLG): c160–c180 (21 files).

Put all 93 files in `data/` (or `$LGKIN_DIR/data/`). Each file holds, for halos A and B of every pair: `pos_*` (comoving position, $h^{-1}$ Mpc), `vel_*` (peculiar velocity, km/s), `mass_*` (particle count), `vmax_*` ($v_{\rm circ,max}$, km/s) and `halo_*_id`.

To regenerate them, run step 1 on the AbacusSummit halo catalogues. These are public: see the [AbacusSummit data access page](https://abacussummit.readthedocs.io/en/latest/data-access.html).

## Pipeline

```
AbacusSummit halo catalogues (NERSC)
   │ 1. src/find_pairs_abacus.py
   ▼
data/*.hdf5 ──► 3. analysis/all_cosmo.py ◄── 2. analysis/obvs_data_montecarlo.py
                   │
                   ▼  results/<run>/*.pkl
                4. analysis/random_forest.py
                   │
                   ▼
                5. analysis/all_cosmo_plots.py ──► figures/<run>/*.pdf
```

1. **`src/find_pairs_abacus.py`**: finds isolated mutual-nearest-neighbour halo pairs ($200 < v_{\rm circ,max} < 300$ km/s) at $z = 0.1$ in each cosmology. Runs on NERSC with `abacusutils`; run it from `src/`.
2. **`analysis/obvs_data_montecarlo.py`**: Monte Carlo estimate of the observed $v_b$, $\mu$ and their uncertainties → `results/montecarlo_results.csv`.
3. **`analysis/all_cosmo.py --suffix <run>`**: computes $v_b$, $\mu$, $v_r$, $v_t$, $M_{\rm LG}$ for each pair, builds the samples below, and compares each with Traditional using KS tests ($p < 0.05$).

   | Sample | Code label | Criteria |
   |---|---|---|
   | Traditional | `Trad` | $r < 1\,h^{-1}$ Mpc, $v_r < 0$, both masses in $0.5$–$5 \times 10^{12} M_\odot$ |
   | Realistic | `Real` | Traditional + $v_b > v_{b,\rm obs} - \sigma$ + $\mu < \mu_{\rm obs} + \sigma$ |
   | Centered | `Pract` | Traditional + $500 < v_b < 740$ km/s + $-0.96 < \mu < -0.80$ |

4. **`analysis/random_forest.py`**: random forest predicting, from the cosmological parameters, whether a sample differs significantly. The sample is set by `filt` in `main()`.
5. **`analysis/all_cosmo_plots.py --suffix <run>`**: paper figures → `figures/<run>/` (also copied to `paper/source/figures/`).

## Reproducing the paper

```bash
mkdir -p results   # or $LGKIN_DIR/results
cp analysis/montecarlo_results_paper.csv results/montecarlo_results.csv
python analysis/all_cosmo.py --suffix final_rev
python analysis/random_forest.py        # once with filt='Real', once with filt='Pract'
python analysis/all_cosmo_plots.py --suffix final_rev
```

Step 2 is not seeded, so the paper's constraints are copied instead of recomputed. Everything else is seeded (`random_state=42`, `default_rng(0)`), except the "Uniform" reference curve in the $\mu$ CDF, which varies imperceptibly.

## Notebooks

- `read_hdf5_pairs_abacus.ipynb`: quick look at a pairs file.
- `abacus_cosmo.ipynb`: builds the cosmology tables in `analysis/*.csv`.
- `base_cosmo.ipynb`: baseline cosmology tests ($\mu$ distribution, position shift, Hubble flow, bootstrap).
- `cosmo_analysis.ipynb`: results across cosmologies and random-forest reports.
