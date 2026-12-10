import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
from scipy.signal import stft, butter, filtfilt

# ==============================================================================
# CONFIGURATION — Set filenames, column headers, filter, and zoom boxes
# ==============================================================================
PROBE_FILE = "probe06-13 - master_plasma_summary.csv"  # Columns: Time_shot1, ne_shot1, Te_shot1, Vp_shot1, beta_shot1, Time_shot2, ne_shot2, Te_shot2, Vp_shot2, beta_shot2
MWI_FILE_1 = "116-mwi_179A.csv"    # 2-column CSV: [time, <ne>]
MWI_FILE_2 = "136-mwi_165A.csv"    # 2-column CSV: [time, <ne>]

# Separate optical spectroscopy files (each containing Time, H_alfa, O_ii)
SPEC_FILE_1 = "116-H_a-O_ii_179A.csv"
SPEC_FILE_2 = "136-H_a-O_ii_165A.csv"

# Column headers inside SPEC_FILE_1 and SPEC_FILE_2 (update if needed)
SPEC_TIME_COL = "time_Ha_Oii"
HALPHA_COL = "Ha_6562"
OII_COL = "OII"

# --- Display & Zoom Window Settings [ms] ---
MWI_SHOT1_CFG = {
    "t_xlim": (13.0, 38.0),
    "zoom_win": (32.0, 35.0),
    "title": "U-2M 2mm Interferometer (It = 179 A)",
}
MWI_SHOT2_CFG = {
    "t_xlim": (13.0, 38.0),
    "zoom_win": (30.0, 33.0),
    "title": "U-2M 2mm Interferometer (It = 165 A)",
}

SPEC_SHOT1_CFG = {
    "t_xlim": (13.0, 38.0),
    "zoom_win": (32.0, 35.0),
    "shot_label": "It = 179 A",
}
SPEC_SHOT2_CFG = {
    "t_xlim": (13.0, 38.0),
    "zoom_win": (30.0, 33.0),
    "shot_label": "It = 165 A",
}

PROBE_SHOT1_CFG = {
    "t_xlim": (5.0, 32.0),
    "zoom_win": (29.0, 31.5),
    "title": "Triple Probe Shot 1 (It = 179 A)",
}
PROBE_SHOT2_CFG = {
    "t_xlim": (3.0, 28.0),
    "zoom_win": (22.0, 25.0),
    "title": "Triple Probe Shot 2 (It = 165 A)",
}

HIGHPASS_KHZ = 2.0   # High-pass cutoff (kHz) applied before STFT to remove the ~1.4 kHz bulk sawtooth
MAX_FREQ_KHZ = 20.0  # Upper frequency limit on spectrogram (auto-clamped to Nyquist if fs/2 < 30 kHz)
STFT_WIN_MS = 2.0    # Sliding square window width (ms)
# ==============================================================================


def read_clean_csv(filepath):
    df = pd.read_csv(filepath, sep=None, engine="python")
    df.columns = df.columns.str.strip()
    return df


def ensure_ms(t_arr):
    if np.nanmax(t_arr) < 1.0:
        return t_arr * 1e3
    return t_arr


def apply_highpass(y, fs, cutoff_khz):
    """Zero-phase Butterworth high-pass filter to isolate >2 kHz fluctuations."""
    nyq_hz = 0.5 * fs
    cutoff_hz = cutoff_khz * 1e3
    if cutoff_hz <= 0 or cutoff_hz >= nyq_hz:
        return y - np.mean(y)
    b, a = butter(4, cutoff_hz / nyq_hz, btype="highpass")
    return filtfilt(b, a, y)


def plot_u2m_three_panel(
    t_ms, y, t_xlim, zoom_win, title_str, ylabel_str, save_prefix
):
    """Generates 3-panel U-2M layout with >2 kHz high-pass filtered linear STFT spectrogram."""
    dt_ms = float(np.median(np.diff(t_ms)))
    dt_s = dt_ms * 1e-3
    fs = 1.0 / dt_s
    nyq_khz = fs / 2e3

    # Filter the full signal BEFORE slicing so filter edge transients don't enter the display window
    y_hp = apply_highpass(y, fs, HIGHPASS_KHZ)

    pad = STFT_WIN_MS
    mask_disp = (t_ms >= t_xlim[0] - pad) & (t_ms <= t_xlim[1] + pad)
    t_sub = t_ms[mask_disp]
    y_sub_hp = y_hp[mask_disp]

    nperseg = max(8, int(round((STFT_WIN_MS * 1e-3) * fs)))
    noverlap = int(nperseg * 0.85)

    print(
        f"[{save_prefix}] dt = {dt_ms:.5f} ms | fs = {fs/1e3:.2f} kHz | Nyquist = {nyq_khz:.2f} kHz | nperseg = {nperseg}"
    )

    f_hz, t_seg_s, Zxx = stft(
        y_sub_hp,
        fs=fs,
        window="boxcar",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="linear",
        boundary=None,
    )

    t_grid_ms = t_sub[0] + t_seg_s * 1e3
    f_khz = f_hz / 1e3

    f_top_khz = min(MAX_FREQ_KHZ, nyq_khz)
    f_mask = f_khz <= f_top_khz
    f_khz = f_khz[f_mask]
    mag = np.abs(Zxx[f_mask, :])

    # Explicitly zero bins strictly below the high-pass cutoff so filter roll-off doesn't smear
    mag[f_khz < HIGHPASS_KHZ, :] = 0.0

    in_view = (t_grid_ms >= t_xlim[0]) & (t_grid_ms <= t_xlim[1])
    vmax = np.percentile(mag[:, in_view], 99.0)
    vmin = np.percentile(mag[:, in_view], 35.0)

    # Save Veusz-ready 2D spectrogram CSV
    df_hm = pd.DataFrame(
        mag, index=np.round(f_khz, 4), columns=np.round(t_grid_ms, 4)
    )
    df_hm.index.name = "freq_kHz"
    df_hm.to_csv(f"{save_prefix}_hp{HIGHPASS_KHZ}kHz_spectrogram.csv")

    fig, (ax_zoom, ax_full, ax_spec) = plt.subplots(
        3,
        1,
        figsize=(8.5, 9.0),
        gridspec_kw={"height_ratios": [1.0, 1.1, 1.25], "hspace": 0.28},
    )

    # 1. Top Panel: Zoomed-in raw trace
    z0, z1 = zoom_win
    z_mask = (t_ms >= z0) & (t_ms <= z1)
    t_z, y_z = t_ms[z_mask], y[z_mask]

    ax_zoom.plot(t_z, y_z, color="#1f77b4", lw=1.1)
    ax_zoom.set_xlim(z0, z1)
    y_pad = 0.08 * (np.max(y_z) - np.min(y_z) + 1e-12)
    ax_zoom.set_ylim(np.min(y_z) - y_pad, np.max(y_z) + y_pad)
    ax_zoom.set_title(title_str, fontweight="bold", fontsize=11)
    ax_zoom.grid(True, alpha=0.35)

    # 2. Middle Panel: Full discharge trace with red rectangle
    f_view_mask = (t_ms >= t_xlim[0]) & (t_ms <= t_xlim[1])
    ax_full.plot(t_ms[f_view_mask], y[f_view_mask], color="#1f77b4", lw=1.1)
    ax_full.set_xlim(t_xlim[0], t_xlim[1])
    ax_full.set_ylabel(ylabel_str, fontsize=10)
    ax_full.grid(True, alpha=0.35)

    rect_y0 = np.min(y_z) - y_pad
    rect_h = (np.max(y_z) + y_pad) - rect_y0
    rect = Rectangle(
        (z0, rect_y0),
        z1 - z0,
        rect_h,
        linewidth=1.6,
        edgecolor="red",
        facecolor="none",
        zorder=5,
    )
    ax_full.add_patch(rect)

    for x_corner in [z0, z1]:
        con = ConnectionPatch(
            xyA=(x_corner, rect_y0 + rect_h),
            coordsA=ax_full.transData,
            xyB=(x_corner, np.min(y_z) - y_pad),
            coordsB=ax_zoom.transData,
            arrowstyle="-|>",
            color="red",
            lw=1.5,
            mutation_scale=12,
        )
        fig.add_artist(con)

    # 3. Bottom Panel: High-pass filtered linear-amplitude STFT spectrogram
    ax_spec.pcolormesh(
        t_grid_ms,
        f_khz,
        mag,
        shading="gouraud",
        cmap="jet",
        vmin=vmin,
        vmax=vmax,
    )
    ax_spec.set_xlim(t_xlim[0], t_xlim[1])
    ax_spec.set_ylim(0, f_top_khz)
    ax_spec.set_ylabel("frequency, kHz", fontsize=10)
    ax_spec.set_xlabel("time (ms)", fontsize=10)
    ax_spec.set_title(
        f"{save_prefix} spectrum (square window, HP > {HIGHPASS_KHZ} kHz)",
        fontweight="bold",
        fontsize=10,
    )
    ax_spec.grid(True, color="white", alpha=0.18, lw=0.6)

    plt.savefig(
        f"{save_prefix}_hp{HIGHPASS_KHZ}kHz_3panel.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()
    print(
        f"  -> Saved '{save_prefix}_hp{HIGHPASS_KHZ}kHz_3panel.png' and CSV\n"
    )


def run_two_col_file(filepath, cfg, tag, ylabel_str):
    if not os.path.isfile(filepath):
        print(f"[!] File not found (skipping): '{filepath}'")
        return
    df = read_clean_csv(filepath)
    sub = df.iloc[:, :2].dropna()
    t = ensure_ms(sub.iloc[:, 0].to_numpy(dtype=float))
    y = sub.iloc[:, 1].to_numpy(dtype=float)
    plot_u2m_three_panel(
        t, y, cfg["t_xlim"], cfg["zoom_win"], cfg["title"], ylabel_str, tag
    )


def run_spectroscopy_file(filepath, cfg_base, shot_tag):
    if not os.path.isfile(filepath):
        print(f"[!] File not found (skipping): '{filepath}'")
        return
    df = read_clean_csv(filepath)
    if SPEC_TIME_COL not in df.columns:
        print(
            f"[!] Time column '{SPEC_TIME_COL}' not found in '{filepath}' (available: {list(df.columns)})"
        )
        return

    for col, label, prefix in [
        (HALPHA_COL, "H-alpha", f"Halpha_{shot_tag}"),
        (OII_COL, "O II", f"OII_{shot_tag}"),
    ]:
        if col not in df.columns:
            print(
                f"[!] Column '{col}' not found in '{filepath}' (available: {list(df.columns)})"
            )
            continue
        sub = df[[SPEC_TIME_COL, col]].dropna()
        t = ensure_ms(sub[SPEC_TIME_COL].to_numpy(dtype=float))
        y = sub[col].to_numpy(dtype=float)
        plot_u2m_three_panel(
            t,
            y,
            cfg_base["t_xlim"],
            cfg_base["zoom_win"],
            f"U-2M {label} Emission ({cfg_base['shot_label']})",
            f"{label} (a.u.)",
            prefix,
        )


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # 1. MWI Shot 1 & Shot 2
    run_two_col_file(MWI_FILE_1, MWI_SHOT1_CFG, "MWI_179A", "<ne> (a.u.)")
    run_two_col_file(MWI_FILE_2, MWI_SHOT2_CFG, "MWI_165A", "<ne> (a.u.)")

    # 2. Optical Spectroscopy Shot 1 & Shot 2 (both H-alpha and O II)
    run_spectroscopy_file(SPEC_FILE_1, SPEC_SHOT1_CFG, "179A")
    run_spectroscopy_file(SPEC_FILE_2, SPEC_SHOT2_CFG, "165A")

    # 3. Probe Shot 1 & Shot 2 (ne, Te, Vp)
    if os.path.isfile(PROBE_FILE):
        df_p = read_clean_csv(PROBE_FILE)
        probe_runs = [
            (
                "Time_shot1",
                [
                    ("ne_shot1", "ne"),
                    ("Te_shot1", "Te (eV)"),
                    ("Vp_shot1", "Vp (V)"),
                ],
                PROBE_SHOT1_CFG,
                "Probe_179A",
            ),
            (
                "Time_shot2",
                [
                    ("ne_shot2", "ne"),
                    ("Te_shot2", "Te (eV)"),
                    ("Vp_shot2", "Vp (V)"),
                ],
                PROBE_SHOT2_CFG,
                "Probe_165A",
            ),
        ]
        for t_col, params, cfg, shot_tag in probe_runs:
            for col_name, y_lbl in params:
                sub = df_p[[t_col, col_name]].dropna()
                t = ensure_ms(sub[t_col].to_numpy(dtype=float))
                y = sub[col_name].to_numpy(dtype=float)
                plot_u2m_three_panel(
                    t,
                    y,
                    cfg["t_xlim"],
                    cfg["zoom_win"],
                    f"{cfg['title']} — {col_name}",
                    y_lbl,
                    f"{shot_tag}_{col_name}",
                )
    else:
        print(f"[!] Probe file not found: '{PROBE_FILE}'")