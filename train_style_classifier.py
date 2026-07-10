import os
import pickle

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

def main():
    # ---------------------------
    # Step 1: Data Loading
    # ---------------------------
    df = pd.read_csv('cumulative.csv')

    elo_cols = ['fighter_elo_before', 'fighter_elo_after', 'opponent_elo_before', 'opponent_elo_after']
    for c in elo_cols:
        if c in df.columns:
            df = df.drop(columns=c)

    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])

    df = df.sort_values(by=['fighter','date'])
    df_last = df.groupby('fighter').tail(1)

    fight_counts = df.groupby('fighter').size().reset_index(name='fight_count')
    eligible_fighters = fight_counts[fight_counts['fight_count'] > 5]['fighter']
    df_last = df_last[df_last['fighter'].isin(eligible_fighters)]

    non_feature_columns = ['fighter','date','opponent','winner','win_type','fighter_stance','opponent_stance']
    numeric_df = df_last.drop(columns=[c for c in non_feature_columns if c in df_last.columns], errors='ignore')

    # Use ONLY fighter-own rates for: strikes landed/sec, takedowns/sec, submissions/sec.
    # This drops all other features (including opponent_*), simplifying the classifier signal.
    allowed_features = [
        'significant_strikes_landed_per_sec',
        'takedown_landed_per_sec',
        'submission_attempt_per_sec',
    ]
    keep_cols = [c for c in allowed_features if c in numeric_df.columns]
    if not keep_cols:
        raise ValueError("None of the required features found: " + ", ".join(allowed_features))
    numeric_df = numeric_df[keep_cols].copy()

    if 'height_difference' in numeric_df.columns and numeric_df['height_difference'].dtype == 'O':
        numeric_df['height_difference'] = pd.to_numeric(numeric_df['height_difference'], errors='coerce')

    numeric_df = numeric_df.select_dtypes(include=[np.number]).dropna(axis=1, how='any')
    numeric_df = numeric_df.dropna(axis=0)

    # Save the column order for later use (these are the fighter-only features)
    train_columns = numeric_df.columns.tolist()

    X = numeric_df.values

    # ---------------------------
    # Step 2: Scaling
    # ---------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ---------------------------
    # Step 3: Autoencoder
    # ---------------------------
    input_dim = X_scaled.shape[1]
    encoding_dim = 8

    input_layer = Input(shape=(input_dim,))
    encoded = Dense(32, activation='relu')(input_layer)
    encoded = Dense(encoding_dim, activation='relu')(encoded)

    decoded = Dense(32, activation='relu')(encoded)
    decoded = Dense(input_dim, activation='linear')(decoded)

    autoencoder = Model(input_layer, decoded)
    encoder = Model(input_layer, encoded)

    autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

    autoencoder.fit(X_scaled, X_scaled,
                    epochs=500,
                    batch_size=32,
                    shuffle=True,
                    verbose=1)

    X_embedded = encoder.predict(X_scaled)

    # ---------------------------
    # Step 3b: Fixed cluster count = 3 (Wrestler / Striker / Grappler)
    # ---------------------------
    best_k = 3
    best_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(X_embedded)

    if not os.path.exists('models'):
        os.makedirs('models')

    encoder.save('models/encoder.h5')

    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    with open('models/kmeans.pkl', 'wb') as f:
        pickle.dump(best_kmeans, f)

    # Save the columns
    with open('models/columns.pkl', 'wb') as f:
        pickle.dump(train_columns, f)

    msg = f"Training completed. Using fixed clusters: k={best_k}. Models saved."
    print(msg)

if __name__ == '__main__':
    main()
