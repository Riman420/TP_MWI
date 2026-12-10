# Script for calculating time-space plasma parameters from 3 multi-shot CSV files
import os
import numpy as np
import pandas as pd

# --- Configuration ---

# Te = (V_plus - V_float)/ln2 = 1.44*(V_plus - V_float) ; [Te] = eV
# Vp = V_float + a*Te ; a = 2.5 ; [Vp] = V
# ne = I_sat/KeS * sqrt(Mi / 2k*Te) = Const * Is / sqrt(Te); Const = 1.143; [ne] = 10^11 cm^-3
# beta = ne*Te/(nu0*B^2) = ne * Te * koeff; koeff = 0.0402; [beta] = %

INPUT_FILES = {
    'V_plus': 'V+.csv',
    'V_float': 'Vf.csv',
    'I_sat': 'Is.csv'
}

OUTPUT_FILE = 'master_plasma_summary.csv'

# Column pairs for each shot: (time_col_index, data_col_index)
SHOT_COLUMNS = [
    (0, 1),  # Shot 1: col 0 = Time, col 1 = Data
    (2, 3)   # Shot 2: col 2 = Time, col 3 = Data
]

# --- Core Functions ---

def load_column(file_path, col_index):
    """
    Loads a specific column by 0-based index from a CSV file,
    returning a cleaned numeric pandas Series and its original header.
    """
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return None, None

    try:
        # Read all columns, select by index, convert to numeric, and drop NaNs
        df = pd.read_csv(file_path, usecols=[col_index])
        original_header = str(df.columns[0])
        data_series = pd.to_numeric(df.iloc[:, 0], errors='coerce').dropna().reset_index(drop=True)
        return data_series, original_header

    except (IndexError, ValueError):
        print(f"Error: Column index {col_index} could not be read from {file_path}.")
        return None, None
    except Exception as e:
        print(f"Error: Unexpected error reading {file_path} (col {col_index}): {e}")
        return None, None


def process_shot(folder_path, shot_num, time_col_idx, data_col_idx):
    """Loads one shot's columns across the 3 files and computes Te, Vp, ne, and beta."""
    print(f"\n--- Processing Shot {shot_num} (Time col {time_col_idx}, Data col {data_col_idx}) ---")

    v_plus_path = os.path.join(folder_path, INPUT_FILES['V_plus'])
    v_float_path = os.path.join(folder_path, INPUT_FILES['V_float'])
    i_sat_path = os.path.join(folder_path, INPUT_FILES['I_sat'])

    # 1. Load Time (from V+.csv) and the three signal columns
    time_data, _ = load_column(v_plus_path, time_col_idx)
    v_plus, header_vp = load_column(v_plus_path, data_col_idx)
    v_float, _ = load_column(v_float_path, data_col_idx)
    i_sat, _ = load_column(i_sat_path, data_col_idx)

    # 2. Validation Checks (must happen before math/slicing)
    if any(series is None for series in (time_data, v_plus, v_float, i_sat)):
        return None, f"Shot {shot_num}: One or more columns failed to load."

    if not (len(time_data) == len(v_plus) == len(v_float) == len(i_sat)):
        return None, (
            f"Shot {shot_num}: Sample length mismatch "
            f"(Time={len(time_data)}, V+={len(v_plus)}, Vf={len(v_float)}, Is={len(i_sat)})."
        )

    # 3. Baseline Offset Removal (mean of first 20 samples)
    v_plus = v_plus - v_plus.iloc[:20].mean()
    v_float = v_float - v_float.iloc[:20].mean()
    i_sat = i_sat - i_sat.iloc[:20].mean()

    # 4. Time Shift (start at 0.0)
    time_shifted = time_data - time_data.iloc[0]

    # 5. Plasma Parameter Calculations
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

    # 6. Assemble 5-column DataFrame for this shot
    # Uses shot number suffix (or swap in header_vp if you prefer original CSV header tags)
    shot_df = pd.DataFrame({
        f'Time_shot{shot_num}': time_shifted,
        f'ne_shot{shot_num}': ne,
        f'Te_shot{shot_num}': Te,
        f'Vp_shot{shot_num}': Vp,
        f'beta_shot{shot_num}': beta
    })

    return shot_df, None


if __name__ == "__main__":
    folder_path = input("Please enter the folder name or absolute path (pwd): ").strip()

    if not os.path.exists(folder_path):
        print(f"Error: The folder '{folder_path}' could not be found.")
        exit()

    shot_dataframes = []
    errors = []

    for idx, (t_col, d_col) in enumerate(SHOT_COLUMNS, start=1):
        df_shot, err = process_shot(folder_path, idx, t_col, d_col)
        if err:
            errors.append(err)
        else:
            shot_dataframes.append(df_shot)

    if errors:
        print("\nErrors encountered:")
        for e in errors:
            print(f"- {e}")

    if shot_dataframes:
        # Trim to the shortest shot length so side-by-side concatenation has no trailing NaNs
        min_rows = min(len(df) for df in shot_dataframes)
        trimmed_shots = [df.iloc[:min_rows].reset_index(drop=True) for df in shot_dataframes]

        # Combine into a single 10-column DataFrame
        master_df = pd.concat(trimmed_shots, axis=1)

        output_path = os.path.join(folder_path, OUTPUT_FILE)
        master_df.to_csv(output_path, index=False)
        print(f"\nSuccessfully created '{output_path}' with {len(master_df.columns)} columns and {len(master_df)} rows.")
    else:
        print("\nNo valid shots were processed. Output file was not created.")