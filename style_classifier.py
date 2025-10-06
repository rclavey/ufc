import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model

def main():
    # Load the models and scaler
    scaler_path = 'models/scaler.pkl'
    kmeans_path = 'models/kmeans.pkl'
    encoder_path = 'models/encoder.h5'
    columns_path = 'models/columns.pkl'

    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)

    with open(kmeans_path, 'rb') as f:
        kmeans = pickle.load(f)

    with open(columns_path, 'rb') as f:
        train_columns = pickle.load(f)

    encoder = load_model(encoder_path)

    df = pd.read_csv('cumulative.csv')

    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])

    df = df.sort_values(by=['fighter','date'])
    df_last = df.groupby('fighter').tail(1)

    non_feature_columns = ['fighter','date','opponent','winner','win_type','fighter_stance','opponent_stance']
    numeric_df = df_last.drop(columns=[c for c in non_feature_columns if c in df_last.columns], errors='ignore')

    if 'height_difference' in numeric_df.columns and numeric_df['height_difference'].dtype == 'O':
        numeric_df['height_difference'] = pd.to_numeric(numeric_df['height_difference'], errors='coerce')

    numeric_df = numeric_df.select_dtypes(include=[np.number]).dropna(axis=1, how='any')
    numeric_df = numeric_df.dropna(axis=0)

    # Ensure the same columns as in training
    numeric_df = numeric_df.reindex(columns=train_columns, fill_value=0)

    X = numeric_df.values

    X_scaled = scaler.transform(X)
    X_embedded = encoder.predict(X_scaled)
    labels = kmeans.predict(X_embedded)

    style_map = {i: f"Style_{i+1}" for i in range(kmeans.n_clusters)}
    df_last['style'] = [style_map[l] for l in labels]

    # df_styles contains fighter and their assigned style
    df_styles = df_last[['fighter','style']]

    # Merge the style onto the main df by fighter
    df_merged = pd.merge(df, df_styles, on='fighter', how='left')

    # Now get opponent styles as well
    # We can use the same df_styles and merge it on the 'opponent' column to get opponent_style
    opponent_styles = df_styles.rename(columns={'fighter':'opponent','style':'opponent_style'})
    df_merged = pd.merge(df_merged, opponent_styles, on='opponent', how='left')

    # Insert style right after fighter
    cols = list(df_merged.columns)
    cols.remove('style')
    fighter_index = cols.index('fighter')
    cols.insert(fighter_index+1, 'style')

    # Insert opponent_style right after opponent
    cols.remove('opponent_style')
    opponent_index = cols.index('opponent')
    cols.insert(opponent_index+1, 'opponent_style')

    df_final = df_merged[cols]

    # Sort by style, then by fighter's name alphabetically, then by date
    df_final = df_final.sort_values(by=['style', 'fighter', 'date'], ascending=[True, True, True])

    df_final.to_csv('cumulative_style.csv', index=False)
    print("Style classification applied and saved to cumulative_style.csv with sorting and opponent style.")

if __name__ == '__main__':
    main()