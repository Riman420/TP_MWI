# Separate script to build radial plasma parameter profiles (ne, Te, Vp, beta)
# from master_plasma_summary.csv over a user-specified time window [t_start, t_end] in ms,
# and save all CSV profiles and grouped Matplotlib plots into a newly created named folder.
import os
import re
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Configuration ---

INPUT_FILENAME = '13_master_plasma_summary.csv'

OUTPUT_FILES = {
    'ne': 'profile_ne.csv',
    'Te': 'profile_Te.csv',
    'Vp': 'profile_Vp.csv',
    'beta': 'profile_beta.csv'
}

PARAM_LABELS = {
    'ne': r'Electron Density $n_e$ ($10^{11}\ \mathrm{cm}^{-3}$)',
    'Te': r'Electron Temperature $T_e$ ($\mathrm{eV}$)',
    'Vp': r'Plasma Potential $V_p$ ($\mathrm{V}$)',
    'beta': r'Plasma Beta $\beta$ ($\%$)'
}

PLOTS_SUBDIR = 'plots'
HALF_WINDOW_POINTS = 5         # Averages 5 points before + center point + 5 points after (11 points total)
TIME_STEP_MS = 1.0             # Build profile every 1 ms
PLOT_MOMENTS_PER_FIG = 5       # Number of consecutive 1-ms profiles plotted on each figure
AVERAGE_DUPLICATE_RADII = True # If True, averages repeat shots at the same radius (e.g., r5_#1 and r5_#2)

# --- Helper Functions ---

def detect_time_scale_to_ms(time_series):
    """
    Infers whether the Time column is in seconds or milliseconds.
    Returns multiplier to convert Time values to milliseconds.
    """
    t_span = float(np.nanmax(time_series) - np.nanmin(time_series))
    if t_span <= 2.0:
        return 1000.0, "seconds (s)"
    return 1.0, "milliseconds (ms)"


def parse_parameter_columns(columns):
    """
    Parses columns named like 'ne_r0.5', 'Te_r5_#1', 'beta_r14'.
    Returns a nested dict: {param: [(radius_float, col_name), ...]} sorted by radius.
    """
    param_map = {'ne': [], 'Te': [], 'Vp': [], 'beta': []}
    pattern = re.compile(r'^(ne|Te|Vp|beta)_r\s*([+-]?\d+(?:\.\d+)?)(?:_#\d+)?$', re.IGNORECASE)

    for col in columns:
        match = pattern.match(col.strip())
        if match:
            raw_param = match.group(1)
            param_key = {'ne': 'ne', 'te': 'Te', 'vp': 'Vp', 'beta': 'beta'}[raw_param.lower()]
            r_val = float(match.group(2))
            if r_val == 0:
                r_val = 0.0
            param_map[param_key].append((r_val, col))

    for param_key in param_map:
        param_map[param_key].sort(key=lambda item: item[0])

    return param_map


def prompt_float(prompt_text):
    """Safely prompts user for a floating-point number."""
    while True:
        raw = input(prompt_text).strip()
        try:
            return float(raw)
        except ValueError:
            print("Invalid number. Please enter a numeric value (e.g., 5 or 40).")


def create_output_directory(base_dir):
    """
    Prompts the user for a new folder name, creates it inside `base_dir`
    (or uses it directly if an absolute path is entered), and returns the full path.
    """
    default_name = f"profiles_{datetime.now().strftime('%Y-%m-%d_%H-%M')}"
    raw_name = input(f"Enter a name for the new output folder (press Enter for '{default_name}'): ").strip()

    if not raw_name:
        folder_name = default_name
    else:
        # If user passed an absolute path, respect it; otherwise sanitize folder name
        if os.path.isabs(raw_name):
            target_dir = raw_name
            os.makedirs(target_dir, exist_ok=True)
            return target_dir
        folder_name = re.sub(r'[<>:"/\\|?*]', '_', raw_name).strip('. ')
        if not folder_name:
            folder_name = default_name

    target_dir = os.path.join(base_dir, folder_name)
    os.makedirs(target_dir, exist_ok=True)
    return target_dir


def save_grouped_profile_plots(profile_df, param, time_headers, plots_dir, moments_per_fig=5):
    """
    Splits time_headers into chunks of `moments_per_fig` (default 5) and saves
    one Matplotlib PNG plot per chunk for the given plasma parameter.
    """
    radii = profile_df['Radius'].to_numpy()
    markers = ['o', 's', '^', 'D', 'v', 'P', '*']
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, moments_per_fig))

    saved_count = 0
    for fig_idx, start_i in enumerate(range(0, len(time_headers), moments_per_fig), start=1):
        chunk_headers = time_headers[start_i : start_i + moments_per_fig]

        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

        for curve_idx, t_col in enumerate(chunk_headers):
            y_vals = profile_df[t_col].to_numpy()
            ax.plot(
                radii,
                y_vals,
                marker=markers[curve_idx % len(markers)],
                markersize=5,
                linewidth=1.6,
                color=colors[curve_idx % len(colors)],
                label=t_col
            )

        t_range_label = (
            f"{chunk_headers[0]} - {chunk_headers[-1]}"
            if len(chunk_headers) > 1
            else chunk_headers[0]
        )
        ax.set_title(f"{param} Radial Profiles ({t_range_label})", fontsize=12, fontweight='bold')
        ax.set_xlabel("Probe Position, r (cm)", fontsize=11)
        ax.set_ylabel(PARAM_LABELS.get(param, param), fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(title="Time", frameon=True, fontsize=9)

        fig.tight_layout()

        safe_range = f"{chunk_headers[0]}-{chunk_headers[-1]}" if len(chunk_headers) > 1 else chunk_headers[0]
        filename = f"{param}_{fig_idx:02d}_{safe_range}.png"
        fig.savefig(os.path.join(plots_dir, filename))
        plt.close(fig)
        saved_count += 1

    return saved_count


# --- Main Execution ---

if __name__ == "__main__":
    folder_path = input("Please enter the folder path containing master_plasma_summary.csv: ").strip()
    input_path = os.path.join(folder_path, INPUT_FILENAME) if os.path.isdir(folder_path) else folder_path

    if not os.path.exists(input_path):
        print(f"Error: Could not find '{input_path}'.")
        exit()

    base_dir = os.path.dirname(os.path.abspath(input_path))

    # 1. Ask user for the new output folder name and create it
    output_dir = create_output_directory(base_dir)
    plots_dir = os.path.join(output_dir, PLOTS_SUBDIR)
    os.makedirs(plots_dir, exist_ok=True)
    print(f"Output directory ready: '{output_dir}'")

    # 2. Load summary table
    df = pd.read_csv(input_path)
    if 'Time' not in df.columns:
        print("Error: 'Time' column not found in the input file.")
        exit()

    time_raw = pd.to_numeric(df['Time'], errors='coerce').to_numpy()
    scale_to_ms, detected_unit = detect_time_scale_to_ms(time_raw)
    time_ms = time_raw * scale_to_ms

    t_min_avail = float(np.nanmin(time_ms))
    t_max_avail = float(np.nanmax(time_ms))
    print(f"Loaded '{os.path.basename(input_path)}' ({len(df)} rows). Detected Time unit: {detected_unit}.")
    print(f"Available time range: {t_min_avail:.2f} ms to {t_max_avail:.2f} ms.")

    # 3. Ask user for time window in ms
    t_start = prompt_float("Enter start time in ms (e.g., 5): ")
    t_end = prompt_float("Enter end time in ms (e.g., 40): ")

    if t_end < t_start:
        print("Error: End time must be greater than or equal to start time.")
        exit()

    if t_start < t_min_avail or t_end > t_max_avail:
        print(
            f"Warning: Requested window [{t_start}, {t_end}] ms extends outside "
            f"available data [{t_min_avail:.2f}, {t_max_avail:.2f}] ms. "
            "Edge points will clamp to dataset boundaries."
        )

    # Generate target timestamps every 1 ms (inclusive of t_end)
    num_steps = int(np.floor((t_end - t_start) / TIME_STEP_MS + 1e-9)) + 1
    target_times_ms = t_start + np.arange(num_steps) * TIME_STEP_MS

    # 4. Map radial columns per parameter
    param_map = parse_parameter_columns(df.columns)
    n_samples = len(df)

    window_slices = []
    time_col_headers = []
    for t_target in target_times_ms:
        nearest_idx = int(np.nanargmin(np.abs(time_ms - t_target)))
        idx_start = max(0, nearest_idx - HALF_WINDOW_POINTS)
        idx_end = min(n_samples, nearest_idx + HALF_WINDOW_POINTS + 1)
        window_slices.append((idx_start, idx_end))
        time_col_headers.append(f"{t_target:g}ms")

    # 5. Build radial profile CSV and grouped Matplotlib plots inside the new folder
    for param, col_entries in param_map.items():
        if not col_entries:
            print(f"Warning: No columns found for parameter '{param}'. Skipping.")
            continue

        radii = [r for r, _ in col_entries]
        col_names = [c for _, c in col_entries]

        data_matrix = df[col_names].apply(pd.to_numeric, errors='coerce').to_numpy()

        profile_cols = {}
        for t_label, (i_start, i_end) in zip(time_col_headers, window_slices):
            profile_cols[t_label] = np.nanmean(data_matrix[i_start:i_end, :], axis=0)

        profile_df = pd.DataFrame(profile_cols)
        profile_df.insert(0, 'Radius', radii)

        if AVERAGE_DUPLICATE_RADII and profile_df['Radius'].duplicated().any():
            profile_df = profile_df.groupby('Radius', as_index=False).mean()

        out_path = os.path.join(output_dir, OUTPUT_FILES[param])
        profile_df.to_csv(out_path, index=False)

        num_plots = save_grouped_profile_plots(
            profile_df, param, time_col_headers, plots_dir, moments_per_fig=PLOT_MOMENTS_PER_FIG
        )

        print(
            f"Saved '{OUTPUT_FILES[param]}' ({len(profile_df)} radii x {len(time_col_headers)} moments) "
            f"and {num_plots} plot(s)."
        )

    print(f"\nAll files saved inside: '{output_dir}'")