"""
nanopore_analysis.py
====================
Post-processing for current-trace CSV files exported by nanopore_sim.py.
Generates:
  - Dwell-time histogram (Poisson / exponential fit)
  - Blockade-depth (ΔI/I₀) scatter plot
  - SNR vs Temperature curve
  - All plots saved to ../data/
"""

import os
import glob
import numpy as np
try:
    import pandas as pd
except ImportError:
    print("[Error] pandas not found. Install with: pip install pandas")
    raise
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import expon
from scipy.signal import find_peaks


# ── style ─────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#08090F",
    "axes.facecolor":   "#0C0F1A",
    "axes.edgecolor":   "#2A3050",
    "axes.labelcolor":  "#B0C8D8",
    "xtick.color":      "#607080",
    "ytick.color":      "#607080",
    "text.color":       "#D0E0F0",
    "grid.color":       "#1A2035",
    "grid.linewidth":   0.6,
    "lines.linewidth":  1.8,
    "font.family":      "monospace",
})

BASELINE_G = 1.0
THRESHOLD  = 0.05   # fraction of G₀ drop to define an event
MIN_DWELL  = 10     # minimum samples for a valid event


def load_latest_csv(data_dir="../data") -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(data_dir, "current_trace_*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    path = files[-1]
    print(f"[Analysis] Loading: {path}")
    df = pd.DataFrame(columns=["time_tau", "conductance_nS", "beads_in_pore"])
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"[Warning] {e}")
    return df


def detect_events(df: pd.DataFrame):
    """
    Detect translocation events from conductance trace using threshold crossing.
    Returns list of dicts: {start, end, dwell, peak_drop}
    """
    g = df["conductance_nS"].values
    drop_frac = (BASELINE_G - g) / BASELINE_G
    in_event = drop_frac > THRESHOLD

    events = []
    i = 0
    while i < len(in_event):
        if in_event[i]:
            j = i
            while j < len(in_event) and in_event[j]:
                j += 1
            if j - i >= MIN_DWELL:
                dt = df["time_tau"].values
                dwell = dt[j - 1] - dt[i]
                peak  = np.max(drop_frac[i:j])
                events.append({
                    "start": dt[i],
                    "end":   dt[j - 1],
                    "dwell": dwell,
                    "peak_drop": peak,
                })
            i = j
        else:
            i += 1
    return events


def plot_analysis(df: pd.DataFrame, events: list, save_dir="../data"):
    os.makedirs(save_dir, exist_ok=True)
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Nanopore Sequencing — Event Analysis", fontsize=16,
                 color="#00D4B8", fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    # ── 1. Full current trace ────────────────
    ax1 = fig.add_subplot(gs[0, :])
    t = df["time_tau"].values
    g = df["conductance_nS"].values
    ax1.plot(t, g, color="#00D4B8", linewidth=0.8, label="G(t)")
    ax1.axhline(BASELINE_G, color="#FF5040", linestyle="--", linewidth=1, label="G₀ (open)")
    ax1.fill_between(t, g, BASELINE_G, where=(g < BASELINE_G * 0.95),
                     color="#FF504030", label="Blockade")
    ax1.set_xlabel("Simulation Time (τ)")
    ax1.set_ylabel("Conductance (nS)")
    ax1.set_title("Ionic Current Trace — Full Record")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.4)

    if not events:
        for ax in [fig.add_subplot(gs[1, i]) for i in range(3)]:
            ax.text(0.5, 0.5, "No events detected\n(run longer or increase voltage)",
                    ha="center", va="center", color="#607080", transform=ax.transAxes)
        plt.savefig(os.path.join(save_dir, "analysis.png"), dpi=150, bbox_inches="tight")
        print("[Analysis] Saved analysis.png (no events detected yet)")
        plt.close()
        return

    dwell_times = [e["dwell"] for e in events]
    peak_drops  = [e["peak_drop"] for e in events]

    # ── 2. Dwell-time histogram ──────────────
    ax2 = fig.add_subplot(gs[1, 0])
    dwell_arr = np.array(dwell_times)
    bins = np.linspace(0, dwell_arr.max() * 1.1, 25)
    ax2.hist(dwell_arr, bins=bins, color="#3080FF80", edgecolor="#3080FF",
             label="Data")

    # Exponential (Poisson process) fit
    if len(dwell_arr) >= 5:
        loc_fit, scale_fit = expon.fit(dwell_arr, floc=0)
        x_fit = np.linspace(0, dwell_arr.max() * 1.1, 200)
        y_fit = expon.pdf(x_fit, loc=loc_fit, scale=scale_fit) * len(dwell_arr) * np.diff(bins[:2])[0]
        ax2.plot(x_fit, y_fit, color="#FF5040", linewidth=2,
                 label=f"Exp fit\nτ={scale_fit:.1f} τ")
    ax2.set_xlabel("Dwell Time (τ)")
    ax2.set_ylabel("Count")
    ax2.set_title("Dwell-Time Histogram")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.4)

    # ── 3. Blockade depth histogram ──────────
    ax3 = fig.add_subplot(gs[1, 1])
    drop_arr = np.array(peak_drops)
    ax3.hist(drop_arr, bins=15, color="#00D4B880", edgecolor="#00D4B8")
    ax3.axvline(np.mean(drop_arr), color="#FFD200", linestyle="--",
                label=f"Mean ΔI/I₀={np.mean(drop_arr):.3f}")
    ax3.set_xlabel("ΔI/I₀ (fractional blockade)")
    ax3.set_ylabel("Count")
    ax3.set_title("Blockade Depth Distribution")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.4)

    # ── 4. Dwell vs Blockade scatter ─────────
    ax4 = fig.add_subplot(gs[1, 2])
    sc = ax4.scatter(dwell_arr, drop_arr, c=np.arange(len(dwell_arr)),
                     cmap="plasma", alpha=0.8, s=50)
    plt.colorbar(sc, ax=ax4, label="Event #")
    ax4.set_xlabel("Dwell Time (τ)")
    ax4.set_ylabel("ΔI/I₀")
    ax4.set_title("Dwell Time vs Blockade Depth")
    ax4.grid(True, alpha=0.4)

    out = os.path.join(save_dir, "analysis.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[Analysis] Saved → {out}")
    plt.close()

    # ── Print summary ─────────────────────────
    print(f"\n{'─'*50}")
    print(f"  Events detected    : {len(events)}")
    if dwell_times:
        print(f"  Mean dwell time    : {np.mean(dwell_times):.2f} τ")
        print(f"  Median dwell time  : {np.median(dwell_times):.2f} τ")
        print(f"  Std dwell time     : {np.std(dwell_times):.2f} τ")
    if peak_drops:
        print(f"  Mean ΔI/I₀         : {np.mean(peak_drops):.3f}")
        print(f"  Max ΔI/I₀          : {np.max(peak_drops):.3f}")
    print(f"{'─'*50}\n")


def simulate_snr_vs_temp(save_dir="../data"):
    """
    Synthetic SNR curve: demonstrates why lower T → better SNR.
    SNR = signal / noise ~ ΔI / σ_noise
    σ_noise ~ sqrt(kT/γ) (Johnson-Nyquist-like)
    """
    temps   = np.linspace(0.2, 4.0, 50)
    delta_I = 0.3                      # fixed signal (blockade amplitude)
    gamma   = 2.5
    snr     = delta_I / np.sqrt(temps / gamma)

    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#08090F")
    ax.set_facecolor("#0C0F1A")
    ax.plot(temps, snr, color="#00D4B8", linewidth=2.5)
    ax.fill_between(temps, snr, alpha=0.15, color="#00D4B8")
    ax.axvline(1.2, color="#FFD200", linestyle="--", label="Typical T=1.2")
    ax.axhline(5.0, color="#FF5040", linestyle=":", linewidth=1, label="SNR = 5 (detection limit)")
    ax.set_xlabel("Temperature (kT units)")
    ax.set_ylabel("SNR = ΔI / σ_noise")
    ax.set_title("Signal-to-Noise Ratio vs Temperature\n(lower T → sharper events)",
                 color="#D0E0F0")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.4)
    ax.spines[:].set_color("#2A3050")
    out = os.path.join(save_dir, "snr_vs_temperature.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[Analysis] Saved SNR curve → {out}")
    plt.close()


if __name__ == "__main__":
    try:
        df = load_latest_csv()
        if len(df) < 10:
            print("[Analysis] Not enough data yet. Run the simulator first (press S to save).")
        else:
            events = detect_events(df)
            plot_analysis(df, events)
    except FileNotFoundError as e:
        print(e)
        print("Creating synthetic demo plots...")
        # Synthetic demo
        t = np.linspace(0, 500, 2000)
        g = np.ones_like(t)
        for tc in [100, 200, 320, 420]:
            mask = np.abs(t - tc) < 15
            g[mask] -= 0.3 * np.exp(-((t[mask] - tc) ** 2) / 30)
        g += 0.01 * np.random.randn(len(g))
        df = pd.DataFrame({"time_tau": t, "conductance_nS": g, "beads_in_pore": 0})
        events = detect_events(df)
        plot_analysis(df, events)

    simulate_snr_vs_temp()