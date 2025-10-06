import os
import glob
import pandas as pd

def main():
    # Directory containing the cumulative files
    data_dir = 'fighter_data'
    # Pattern to match all cumulative files
    pattern = os.path.join(data_dir, '*_cumulative.csv')
    files = glob.glob(pattern)

    if not files:
        print("No cumulative files found in 'fighter_data' directory.")
        return

    all_data = []
    for fpath in files:
        # Extract fighter name from file name
        fighter_name = os.path.basename(fpath).replace('_cumulative.csv', '').replace('_', ' ')
        df = pd.read_csv(fpath)
        # Add fighter column
        df['fighter'] = fighter_name
        # Reorder columns so fighter is first
        cols = ['fighter'] + [c for c in df.columns if c != 'fighter']
        df = df[cols]
        all_data.append(df)

    # Concatenate all data
    combined = pd.concat(all_data, ignore_index=True)

    # Save to a single cumulative.csv file
    combined.to_csv('cumulative.csv', index=False)
    print("Combined cumulative file created: cumulative.csv")

if __name__ == '__main__':
    main()