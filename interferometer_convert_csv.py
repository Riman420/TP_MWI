import pandas as pd
import os

def convert_adc_files():
    print("=" * 70)
    print("      MULTI-HEADER ADC & SPECTROSCOPY CONVERTER")
    print("=" * 70)
    
    path = input("\nEnter path to file or folder: ").strip().strip('"').strip("'")
    if not os.path.exists(path):
        print(f"[-] Error: Path '{path}' not found.")
        return

    files_to_process = [path] if os.path.isfile(path) else [
        os.path.join(path, f) for f in os.listdir(path) 
        if os.path.isfile(os.path.join(path, f)) and not f.endswith('_converted.csv')
    ]

    for file_path in files_to_process:
        base_name = os.path.basename(file_path)
        output_path = os.path.splitext(file_path)[0] + "_converted.csv"
        
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = [line.strip() for line in f if line.strip()]

            # Find the LAST header line containing 'time' before actual numbers start
            real_header_idx = None
            for idx, line in enumerate(lines):
                # Check for physical header line (e.g., 'time,Int1,Int2' or 'time\tHa 6562\tOII')
                if line.lower().startswith('time') and not line.lower().startswith('time,channel_1'):
                    real_header_idx = idx

            if real_header_idx is not None:
                header_line = lines[real_header_idx]
                
                # Split header line by comma or tab
                if ',' in header_line:
                    raw_cols = [c.strip() for c in header_line.split(',')]
                elif '\t' in header_line:
                    raw_cols = [c.strip() for c in header_line.split('\t')]
                else:
                    raw_cols = [c.strip() for c in header_line.split()]

                # Filter out empty column names resulting from trailing commas
                clean_cols = [c.replace(' ', '_') for c in raw_cols if c != '']

                # Extract numeric data lines after the real header
                data_rows = []
                for data_line in lines[real_header_idx + 1:]:
                    # Split line by comma, tab, or spaces
                    if ',' in data_line:
                        parts = [p.strip() for p in data_line.split(',')]
                    else:
                        parts = data_line.split()
                    
                    # Convert non-empty numeric elements to float
                    row_vals = []
                    for val in parts:
                        if val != '':
                            try:
                                row_vals.append(float(val))
                            except ValueError:
                                pass
                    
                    if row_vals:
                        # Truncate row values to match number of valid columns
                        data_rows.append(row_vals[:len(clean_cols)])

                df = pd.DataFrame(data_rows, columns=clean_cols[:len(data_rows[0])])

            else:
                # Raw numeric file without metadata block
                data_rows = []
                for line in lines:
                    parts = line.replace(',', ' ').split()
                    data_rows.append([float(x) for x in parts if x != ''])
                
                df = pd.DataFrame(data_rows)
                if df.shape[1] == 2:
                    df.columns = ['time', 'Density']
                else:
                    df.columns = ['time'] + [f'Ch_{i}' for i in range(1, df.shape[1])]

            # Drop any remaining completely empty columns/rows and save
            df = df.dropna(how='all', axis=1).dropna(how='all', axis=0)
            df.to_csv(output_path, index=False)
            
            print(f" [✓] {base_name} --> {os.path.basename(output_path)}")
            print(f"     Extracted Columns: {list(df.columns)}")
            print(f"     Total Data Rows: {len(df)}\n")

        except Exception as e:
            print(f" [!] Failed to convert {base_name}: {e}\n")

if __name__ == "__main__":
    convert_adc_files()