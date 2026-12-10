import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from scipy.signal import correlate, correlation_lags, detrend

# ==============================================================================
# CONFIGURATION — Hardcoded 10-column probe file & exact sampling step
# ==============================================================================
PROBE_FILE = "probe06-13 - master_plasma_summary.csv"  # Columns: Time_shot1, ne_shot1, Te_shot1, Vp_shot1, beta_shot1, Time_shot2, ne_shot2, Te_shot2, Vp_shot2, beta_shot2
SAMPLING_DT = 0.0095           # Exact native ADC sampling step (ms) -> fs = 105.26 kHz

DEFAULT_OFFSET_DAY1_MS = 6.5   # Default time offset added to Time_shot1 (ms)
DEFAULT_OFFSET_DAY2_MS = 13.5  # Default time offset added to Time_shot2 (ms)
DEFAULT_WIN_START_MS = 35.6    # Default analysis window start on shifted scale (ms)
DEFAULT_WIN_END_MS = 37.75     # Default analysis window end (avoids 37.8 ms Day 1 cliff)

PARAMETERS = ["ne", "Te", "Vp", "beta"]
# ==============================================================================


def read_clean_csv(filepath):
    df = pd.read_csv(filepath, sep=None, engine="python")
    df.columns = df.columns.str.strip()
    return df


def ensure_ms(t_arr):
    if np.nanmax(t_arr) < 1.0:
        return t_arr * 1e3
    return t_arr


def prompt_float(prompt_text, default_val):
    """Prompts user for a float in terminal, falling back to default_val on Enter."""
    raw = input(f"{prompt_text} [default = {default_val}]: ").strip()
    if raw == "":
        return float(default_val)
    return float(raw)


def zscore(arr):
    """Normalizes a 1D array to zero mean and unit standard deviation."""
    std = np.std(arr)
    if std < 1e-30:
        return arr - np.mean(arr)
    return (arr - np.mean(arr)) / std


def analyze_shifted_window(t1, data1, t2, data2, t_start, t_end, dt_ms=SAMPLING_DT):
    """Resamples both shifted days onto [t_start, t_end] at exact SAMPLING_DT and computes correlations."""
    t_grid = np.arange(t_start, t_end, dt_ms)
    if len(t_grid) < 20:
        raise ValueError(f"Window [{t_start}, {t_end}] ms is too narrow for dt={dt_ms} ms.")

    results = []
    resampled_pairs = {}

    for p in PARAMETERS:
        y1 = np.interp(t_grid, t1, data1[p], left=np.nan, right=np.nan)
        y2 = np.interp(t_grid, t2, data2[p], left=np.nan, right=np.nan)
        resampled_pairs[p] = (y1, y2)

        valid = np.isfinite(y1) & np.isfinite(y2)
        x, y = y1[valid], y2[valid]

        if len(x) < 20:
            raise ValueError(
                f"Fewer than 20 overlapping points for '{p}' in [{t_start}, {t_end}] ms. "
                "Check that both shifted traces cover this range."
            )

        # 1. Direct correlation (envelope + oscillations)
        r_raw, p_raw = pearsonr(x, y)
        rho_raw, _ = spearmanr(x, y)

        # 2. Detrended correlation (isolates fluctuations around linear trend)
        x_det = detrend(x, type="linear")
        y_det = detrend(y, type="linear")
        r_det, _ = pearsonr(x_det, y_det)

        # 3. Cross-correlation lag check (+/- 3 ms) on direct signals
        x_norm = zscore(x) / len(x)
        y_norm = zscore(y)
        cc = correlate(x_norm, y_norm, mode="full")
        lags = correlation_lags(len(x), len(y), mode="full") * dt_ms
        lag_mask = np.abs(lags) <= 3.0
        best_idx = np.argmax(np.abs(cc[lag_mask]))
        r_max = cc[lag_mask][best_idx]
        best_lag = lags[lag_mask][best_idx]

        results.append(
            {
                "Parameter": p,
                "N_samples": len(x),
                "Pearson_r": round(r_raw, 4),
                "p_value": float(f"{p_raw:.3e}"),
                "Spearman_rho": round(rho_raw, 4),
                "Detrended_r": round(r_det, 4),
                "Max_Lagged_r": round(r_max, 4),
                "Optimal_Lag_ms": round(best_lag, 4),
            }
        )

    return t_grid, resampled_pairs, pd.DataFrame(results)


def plot_comparison(t1, data1, t2, data2, t_start, t_end, summary_df, off1, off2):
    """Plots full shifted traces (left) and zoomed Z-score normalized overlays inside window (right)."""
    fig, axes = plt.subplots(
        4, 2, figsize=(13.5, 13.5), gridspec_kw={"width_ratios": [1.35, 1.15]}
    )
    labels_map = {
        "ne": "Electron Density ($n_e$)",
        "Te": "Electron Temperature ($T_e$, eV)",
        "Vp": "Plasma Potential ($V_p$, V)",
        "beta": "Plasma Beta ($\\beta$)",
    }

    t_grid = np.arange(t_start, t_end, SAMPLING_DT)

    for row, p in enumerate(PARAMETERS):
        ax_ts = axes[row, 0]
        ax_norm = axes[row, 1]

        # Left: Shifted time series with green shaded analysis window
        ax_ts.plot(t1, data1[p], color="#1f77b4", lw=1.1, label=f"Day 1 (+{off1} ms)")
        ax_ts.plot(t2, data2[p], color="#d62728", lw=1.1, alpha=0.85, label=f"Day 2 (+{off2} ms)")
        ax_ts.axvspan(t_start, t_end, color="#2ca02c", alpha=0.16, label="Analysis Window")
        ax_ts.set_xlim(max(0.0, t_start - 8.0), t_end + 6.0)
        ax_ts.set_ylabel(labels_map[p])
        ax_ts.grid(True, alpha=0.3)

        if row == 0:
            ax_ts.set_title(
                f"Shifted Probe Traces (Window: {t_start}–{t_end} ms, dt={SAMPLING_DT} ms)",
                fontweight="bold",
            )
            ax_ts.legend(loc="upper left", fontsize=8.5)
        if row == 3:
            ax_ts.set_xlabel("Interferometer-Aligned Time [ms]")

        # Right: Zoomed Z-score normalized time overlay inside [t_start, t_end]
        y1_w = np.interp(t_grid, t1, data1[p], left=np.nan, right=np.nan)
        y2_w = np.interp(t_grid, t2, data2[p], left=np.nan, right=np.nan)
        valid = np.isfinite(y1_w) & np.isfinite(y2_w)

        t_v = t_grid[valid]
        z1 = zscore(y1_w[valid])
        z2 = zscore(y2_w[valid])

        r_val = summary_df.loc[summary_df["Parameter"] == p, "Pearson_r"].values[0]
        r_det = summary_df.loc[summary_df["Parameter"] == p, "Detrended_r"].values[0]

        ax_norm.plot(t_v, z1, color="#1f77b4", lw=1.4, label="Day 1 (norm)")
        ax_norm.plot(t_v, z2, color="#d62728", lw=1.4, alpha=0.85, label="Day 2 (norm)")
        ax_norm.axhline(0.0, color="gray", lw=0.8, ls="--", alpha=0.6)
        ax_norm.set_xlim(t_start, t_end)
        ax_norm.set_ylabel(f"Normalized {p} [$\\sigma$]")
        ax_norm.set_title(f"{p}: r = {r_val:.3f} (detrended r = {r_det:.3f})", fontsize=9.5)
        ax_norm.grid(True, alpha=0.3)

        if row == 0:
            ax_norm.legend(loc="upper right", fontsize=8.5)
        if row == 3:
            ax_norm.set_xlabel("Window Time [ms]")

    plt.tight_layout()
    out_png = f"probe_corr_norm_{t_start:.2f}_{t_end:.2f}ms.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"[OK] Saved plot to '{out_png}'")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print(f"=== Interactive Two-Day Probe Correlation Analysis (SAMPLING_DT = {SAMPLING_DT} ms) ===")

    if not os.path.isfile(PROBE_FILE):
        raise FileNotFoundError(f"Hardcoded probe file not found: '{PROBE_FILE}'")

    df = read_clean_csv(PROBE_FILE)

    # Extract Day 1 (shot1) and Day 2 (shot2)
    cols1 = ["Time_shot1"] + [f"{p}_shot1" for p in PARAMETERS]
    cols2 = ["Time_shot2"] + [f"{p}_shot2" for p in PARAMETERS]

    sub1 = df[cols1].dropna()
    sub2 = df[cols2].dropna()

    t1_raw = ensure_ms(sub1["Time_shot1"].to_numpy(dtype=float))
    t2_raw = ensure_ms(sub2["Time_shot2"].to_numpy(dtype=float))

    data1 = {p: sub1[f"{p}_shot1"].to_numpy(dtype=float) for p in PARAMETERS}
    data2 = {p: sub2[f"{p}_shot2"].to_numpy(dtype=float) for p in PARAMETERS}

    print(f"Loaded '{PROBE_FILE}':")
    print(f"  Day 1 raw time range: {t1_raw[0]:.4f} to {t1_raw[-1]:.4f} ms ({len(t1_raw)} pts)")
    print(f"  Day 2 raw time range: {t2_raw[0]:.4f} to {t2_raw[-1]:.4f} ms ({len(t2_raw)} pts)\n")

    # 1. Propose time offsets for Day 1 and Day 2
    off1 = prompt_float("Enter time offset to ADD to Day 1 (ms)", DEFAULT_OFFSET_DAY1_MS)
    off2 = prompt_float("Enter time offset to ADD to Day 2 (ms)", DEFAULT_OFFSET_DAY2_MS)

    t1_shifted = t1_raw + off1
    t2_shifted = t2_raw + off2

    overlap_min = max(t1_shifted[0], t2_shifted[0])
    overlap_max = min(t1_shifted[-1], t2_shifted[-1])
    print("\nShifted time ranges:")
    print(f"  Day 1 shifted: {t1_shifted[0]:.4f} to {t1_shifted[-1]:.4f} ms")
    print(f"  Day 2 shifted: {t2_shifted[0]:.4f} to {t2_shifted[-1]:.4f} ms")
    print(f"  Valid overlapping range: {overlap_min:.4f} to {overlap_max:.4f} ms\n")

    # 2. Loop so you can test multiple windows without reloading the file
    while True:
        w_start = prompt_float("Enter analysis window START on shifted scale (ms)", DEFAULT_WIN_START_MS)
        w_end = prompt_float("Enter analysis window END on shifted scale (ms)", DEFAULT_WIN_END_MS)

        _, _, summary_df = analyze_shifted_window(
            t1_shifted, data1, t2_shifted, data2, w_start, w_end, dt_ms=SAMPLING_DT
        )

        print("\n" + "=" * 82)
        print(f"CORRELATION RESULTS [{w_start} – {w_end} ms] (Offsets: Day1=+{off1} ms, Day2=+{off2} ms)")
        print("=" * 82)
        print(summary_df.to_string(index=False))
        print("=" * 82 + "\n")

        out_csv = f"probe_corr_{w_start:.2f}_{w_end:.2f}ms.csv"
        summary_df.to_csv(out_csv, index=False)
        print(f"[OK] Saved correlation table to '{out_csv}'")

        plot_comparison(t1_shifted, data1, t2_shifted, data2, w_start, w_end, summary_df, off1, off2)

        again = input("\nTest another time window with these offsets? (y/n) [default = n]: ").strip().lower()
        if again != "y":
            break