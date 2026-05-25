# 🧬 Langevin Dynamics Nanopore Sequencing Simulator

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python)](https://python.org)
[![Pygame](https://img.shields.io/badge/Pygame-2.x-00D4B8)](https://pygame.org)
[![Physics](https://img.shields.io/badge/Physics-Langevin%20Dynamics-FF5040)](docs/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A real-time, interactive simulation of **DNA translocation** through a solid-state nanopore, built on rigorous stochastic physics. Watch a 50-bead polymer chain thread through a nanopore under an applied voltage while the ionic current trace updates live.

---

## ▶️ Quick Start

```bash
# Install dependencies
pip install pygame numpy scipy matplotlib pandas

# Run the simulator
cd src
python nanopore_sim.py

# Analyse exported data
python nanopore_analysis.py
```

**Controls:**

| Key / Mouse         | Action                              |
|---------------------|-------------------------------------|
| `SPACE`             | Pause / Resume                      |
| `R`                 | Reset polymer (new translocation)   |
| `S`                 | Save current trace → `/data/*.csv`  |
| `Left-click drag`   | Tether a bead and guide it to pore  |
| Sliders             | Voltage · Temperature · Viscosity   |
| Toggles             | Thermal noise on/off · E-field on/off |

---

## 🔬 The Physics Behind the Code

### 1. Overdamped Langevin Equation

The simulation integrates the **overdamped Langevin equation** for each bead *i*:

```
γ(z) · ẋᵢ = F_spring + F_LJ + F_ext + ξᵢ(t)
```

Where:
- **γ(z)** — position-dependent friction (segmented pore model, see §4)
- **F_spring** — Hookean bond forces between adjacent beads
- **F_LJ** — Lennard-Jones excluded-volume repulsion between non-bonded beads
- **F_ext** — electric driving force, localised *only* inside the pore
- **ξᵢ(t)** — Gaussian white noise satisfying the **fluctuation-dissipation theorem**:

```
⟨ξᵢ(t)⟩ = 0
⟨ξᵢ(t) ξⱼ(t')⟩ = 2 γ kT δᵢⱼ δ(t−t')
```

### 2. Euler-Maruyama Integration (each timestep Δt)

```
xᵢ(t+Δt) = xᵢ(t) + [F_total / γ_eff] Δt + √(2 kT Δt / γ_eff) · ηᵢ
```

where **ηᵢ ~ N(0,1)** is a standard normal random variate.

### 3. Bead-Spring Potential

**Hookean spring** between bonded pairs:

```
U_spring = ½ k (r - r₀)²   →   F = -k(r − r₀) r̂
```

Parameters: `k = 2.5`, `r₀ = 18 px`

**Lennard-Jones** excluded-volume (non-bonded pairs):

```
U_LJ = 4ε [ (σ/r)¹² − (σ/r)⁶ ]   (cutoff at 2.5σ)
```

Parameters: `ε = 0.8`, `σ = 10 px`

### 4. Segmented Pore Friction γ(z)

Inside the pore, the effective viscosity increases due to hydrodynamic confinement. We model this as a **Gaussian profile** peaked at the pore centre:

```
γ_eff(z) = γ₀ · [ 1 + (γ_max − 1) · exp(−2 z²/L²) ]
```

where `z` is the axial distance from the pore midplane and `L` is the pore half-thickness. This replicates the *friction gradient* measured in MD simulations of SiN nanopores.

### 5. Ionic Current Sensing (Volume Exclusion)

The instantaneous conductance drop as beads occupy the pore:

```
G(t) = G₀ − ΔG · Σᵢ Vᵢ · 𝟙[bead i in pore]
```

With `ΔG ∝ V_bead / V_pore`, this faithfully represents the **steric exclusion** mechanism used in real resistive-pulse sensing.

### 6. Dwell-Time Statistics

For a 1-D drift-diffusion process, the first-passage time distribution follows:

```
P(t_d) = (L / √4πD) · t_d^(−3/2) · exp[−(L − μt_d)² / 4Dt_d]
```

This is the **inverse Gaussian (Wald) distribution**. In the high-voltage (drift-dominated) limit it collapses to an exponential, consistent with a **Poisson process**:

```
P(t_d) ≈ (1/τ̄) · exp(−t_d / τ̄)
```

See `docs/fokker_planck_derivation.pdf` for the full derivation via the Fokker-Planck equation.

### 7. Signal-to-Noise Ratio

Thermal noise on the current trace scales as:

```
σ_noise ∝ √(kT / γ)       (Johnson-Nyquist analogy)
SNR = ΔI / σ_noise ∝ ΔI / √(kT/γ)
```

**This is why cooling nanopore experiments improves base-call accuracy.** Toggle the noise button in the simulator to see this directly.

---

## 📁 Repository Structure

```
nanopore_sim/
├── src/
│   ├── nanopore_sim.py       # Main simulator (Pygame)
│   └── nanopore_analysis.py  # Post-processing & plots
├── docs/
│   └── fokker_planck_derivation.pdf   # Full Fokker-Planck → dwell time derivation
├── data/
│   └── current_trace_YYYYMMDD_HHMMSS.csv   # Auto-exported traces
└── README.md
```

### Data Format (`current_trace_*.csv`)

| Column             | Units        | Description                          |
|--------------------|--------------|--------------------------------------|
| `time_tau`         | τ (sim units)| Simulation time                      |
| `conductance_nS`   | nS (arb)     | Instantaneous pore conductance G(t)  |
| `beads_in_pore`    | integer      | Number of beads inside pore          |

---

## 🎛️ Interactive Parameters

| Parameter     | Range   | Physical Meaning                          |
|---------------|---------|-------------------------------------------|
| Voltage V     | 0 – 2.0 | Applied trans-membrane bias; drives DNA   |
| Temperature T | 0.1–4.0 | kT units; controls noise amplitude        |
| Viscosity γ   | 0.5–8.0 | Fluid friction; slower γ → faster capture |

---

## 📊 Analysis Outputs

Running `nanopore_analysis.py` generates:

1. **`analysis.png`** — 4-panel figure:
   - Full conductance trace with event markers
   - Dwell-time histogram + exponential fit
   - Blockade depth (ΔI/I₀) distribution
   - Dwell time vs. blockade depth scatter (event fingerprint plot)

2. **`snr_vs_temperature.png`** — SNR curve showing the cooling advantage

---

## 🚀 Extensions & Ideas

- **Base-level resolution**: modulate `ΔG` per bead to simulate different nucleotide identities
- **Salt concentration**: scale `G₀` and noise with ionic strength
- **2-D → 3-D**: upgrade to full 3-D Langevin with cylindrical pore geometry
- **Machine learning**: train a 1-D CNN on current traces to classify translocation events
- **GPU acceleration**: use CuPy to replace NumPy for large-N chains (N > 500)

---

## 📚 Key References

1. Muthukumar, M. (2011). *Polymer Translocation*. CRC Press.
2. Zwanzig, R. (2001). *Nonequilibrium Statistical Mechanics*. Oxford.
3. Branton, D. et al. (2008). The potential and challenges of nanopore sequencing. *Nature Biotechnology*, 26, 1146–1153.
4. Storm, A.J. et al. (2005). Fast DNA translocation through a solid-state nanopore. *Nano Letters*, 5(7), 1193–1197.
5. Luan, B. & Aksimentiev, A. (2008). Electro-osmotic screening of the DNA charge in a nanopore. *Physical Review E*, 78, 021912.

---

## License

MIT — free to use, modify, and distribute with attribution.