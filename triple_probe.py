# Script for calculating and radially sorting time-space plasma parameters from 3 multi-shot CSV files
# Outputs a single shared Time column followed by (ne, Te, Vp, beta) for each sorted probe position.
import os
import re
import numpy as np
import pandas as pd

# --- Configuration ---

# Te = (V_plus - V_float)/ln2 = 1.44*(V_plus - V_float) ; [Te] = eV
# Vp = V_float + a*Te ; a = 2.5 ; [Vp] = V
# ne = I_sat/KeS * sqrt(Mi / 2k*Te) = Const * Is / sqrt(Te); Const = 1.143; [ne] = 10^11 cm^-3
# beta = ne*Te/(nu0*B^2) = ne * Te * koeff; koeff = 0.0402; [beta] = %

INPUT_FILES = {
    'V_plus': 'V+-06.csv',
    'V_float': 'Vf-06.csv',
    'I_sat': 'Is-06.csv'
}

OUTPUT_FILE = 'master_plasma_summary.csv'
BASELINE_SAMPLES = 20  # Number of initial samples used for zero-level baseline shift

# --- Core Functions ---

def load_csv_safely(file_path):
    """Loads an entire multi-shot CSV file once into memory."""
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return None
    try:
        return pd.read_csv(file_path)
    except Exception as e:
        print(f"Error: Failed to read {file_path}: {e}")
        return None


def extract_clean_series(df, col_idx):
    """Extracts a column by 0-based index, converts to numeric, and drops trailing NaNs."""
    if col_idx >= df.shape[1]:
        return None, None
    header = str(df.columns[col_idx]).strip()
    series = pd.to_numeric(df.iloc[:, col_idx], errors='coerce').dropna().reset_index(drop=True)
    return series, header


def parse_radius(header):
    """
    Extracts numeric probe radius from headers like 'r5', 'r4.5', 'r14'.
    Returns (float_radius, clean_label) or (float('inf'), header) if not matched.
    """
    clean_header = header.strip()
    match = re.match(r'^r\s*(\d+(?:\.\d+)?)', clean_header, re.IGNORECASE)
    if match:
        r_val = float(match.group(1))
        r_str = f"{r_val:g}"
        return r_val, f"r{r_str}"
    return float('inf'), clean_header


def process_position(df_vp, df_vf, df_is, pair_num, data_col_idx, expected_len):
    """Processes one radial position's data column across V+, Vf, and Is DataFrames."""
    v_plus, header_vp = extract_clean_series(df_vp, data_col_idx)
    v_float, header_vf = extract_clean_series(df_vf, data_col_idx)
    i_sat, header_is = extract_clean_series(df_is, data_col_idx)

    # 1. Validation Checks
    if any(s is None or s.empty for s in (v_plus, v_float, i_sat)):
        return None, None, f"Pair {pair_num} (col {data_col_idx}): Missing or empty column data."

    if len({header_vp, header_vf, header_is}) > 1:
        print(f"Warning: Header mismatch at col {data_col_idx}: V+='{header_vp}', Vf='{header_vf}', Is='{header_is}'")

    if not (len(v_plus) == len(v_float) == len(i_sat)):
        return None, None, (
            f"Probe '{header_vp}' (col {data_col_idx}): Sample length mismatch "
            f"(V+={len(v_plus)}, Vf={len(v_float)}, Is={len(i_sat)})."
        )

    if len(v_plus) != expected_len:
        print(
            f"Note: Probe '{header_vp}' has {len(v_plus)} samples vs {expected_len} in first X column "
            "(will trim to common minimum length)."
        )

    # 2. Baseline Offset Removal (mean of first BASELINE_SAMPLES points)
    v_plus = v_plus - v_plus.iloc[:BASELINE_SAMPLES].mean()
    v_float = v_float - v_float.iloc[:BASELINE_SAMPLES].mean()
    i_sat = i_sat - i_sat.iloc[:BASELINE_SAMPLES].mean()

    # 3. Plasma Parameter Calculations
    # Te [eV]
    Te = 1.44 * (v_plus - v_float)

    # Vp [V]
    Vp = v_float + 2.5 * Te

    # Te Stabilization for ne and beta
    Te_min = Te.min()
    compensation = (abs(Te_min) + 1) if Te_min <= 0 else 0
    Te_safe = Te + compensation

    # ne [10^11 cm^-3]
    ne = (i_sat * 1.143) / np.sqrt(Te_safe)
    ne = ne.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

    # beta [%]
    beta = ne * Te_safe * 0.0402

    # 4. Parse radius for sorting and build 4-column DataFrame (no duplicate Time column)
    r_val, r_label = parse_radius(header_vp)

    pos_df = pd.DataFrame({
        f'ne_{r_label}': ne,
        f'Te_{r_label}': Te,
        f'Vp_{r_label}': Vp,
        f'beta_{r_label}': beta
    })

    return r_val, pos_df, None


if __name__ == "__main__":
    folder_path = input("Please enter the folder name or absolute path (pwd): ").strip()

    if not os.path.exists(folder_path):
        print(f"Error: The folder '{folder_path}' could not be found.")
        exit()

    df_vp = load_csv_safely(os.path.join(folder_path, INPUT_FILES['V_plus']))
    df_vf = load_csv_safely(os.path.join(folder_path, INPUT_FILES['V_float']))
    df_is = load_csv_safely(os.path.join(folder_path, INPUT_FILES['I_sat']))

    if any(df is None for df in (df_vp, df_vf, df_is)):
        print("Aborting: One or more required input files (V+.csv, Vf.csv, Is.csv) could not be loaded.")
        exit()

    # Extract and zero-shift the single master Time column from the first X column (col 0)
    master_time, _ = extract_clean_series(df_vp, 0)
    if master_time is None or master_time.empty:
        print("Aborting: Could not read the first Time (X) column from V+.csv.")
        exit()

    master_time_shifted = master_time - master_time.iloc[0]

    col_counts = {df_vp.shape[1], df_vf.shape[1], df_is.shape[1]}
    if len(col_counts) > 1:
        print(f"Warning: Column count mismatch across files (V+={df_vp.shape[1]}, Vf={df_vf.shape[1]}, Is={df_is.shape[1]}).")

    min_cols = min(col_counts)
    num_positions = min_cols // 2
    print(f"Detected {num_positions} probe position(s) across {min_cols} columns.")

    processed_positions = []  # Stores tuples of (r_val, pos_df)
    errors = []

    for pair_idx in range(num_positions):
        d_col = pair_idx * 2 + 1  # Odd columns hold r5, r4.5, etc.; even X columns are skipped
        r_val, df_pos, err = process_position(
            df_vp, df_vf, df_is, pair_idx + 1, d_col, len(master_time_shifted)
        )
        if err:
            errors.append(err)
        else:
            processed_positions.append((r_val, df_pos))

    if errors:
        print("\nSkipped Positions / Errors:")
        for e in errors:
            print(f"- {e}")

    if processed_positions:
        # Sort by numeric probe position ascending (r0.5 -> r1 -> ... -> r14)
        processed_positions.sort(key=lambda item: item[0])
        sorted_dfs = [item[1] for item in processed_positions]

        # Trim master Time and all valid position DataFrames to the shortest common row length
        min_rows = min(len(master_time_shifted), *(len(df) for df in sorted_dfs))
        time_col_df = pd.DataFrame({'Time': master_time_shifted.iloc[:min_rows].reset_index(drop=True)})
        trimmed_positions = [df.iloc[:min_rows].reset_index(drop=True) for df in sorted_dfs]

        # Combine single Time column + all sorted (ne, Te, Vp, beta) blocks
        master_df = pd.concat([time_col_df, *trimmed_positions], axis=1)

        output_path = os.path.join(folder_path, OUTPUT_FILE)
        master_df.to_csv(output_path, index=False)

        sorted_labels = [df.columns[0].replace('ne_', '') for df in trimmed_positions]
        print(f"\nSorted radial order: {', '.join(sorted_labels)}")
        print(
            f"Success: Processed {len(trimmed_positions)}/{num_positions} positions -> "
            f"'{output_path}' ({len(master_df.columns)} columns, {len(master_df)} rows)."
        )
    else:
        print("\nNo valid probe positions were processed. Output file was not created.")
