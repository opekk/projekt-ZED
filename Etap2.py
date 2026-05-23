import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Używamy Keras z TensorFlow
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

MAIN_SEED = 42
ARTIFACTS_DIR = 'artifacts'
RANKINGS_PATH = os.path.join(ARTIFACTS_DIR, 'feature_rankings.json')
LABELED_DIR = os.path.join(ARTIFACTS_DIR, 'labeled_datasets')
FEATURE_SET_KEYS = ['top_29', 'top_15', 'top_10']
P_THRESHOLDS = [500, 1000, 1500]


def build_autoencoder(input_dim):
    """
    Buduje model autoenkodera zgodnie z architekturą opisaną w dokumentacji.
    """
    # --- Enkoder ---
    input_layer = Input(shape=(input_dim,), name="input")
    encoded = Dense(100, activation='relu', name="encoded_1")(input_layer)
    encoded = Dense(50, activation='relu', name="encoded_2")(encoded)
    
    # --- Dekoder ---
    decoded = Dense(100, activation='tanh', name="decoded_1")(encoded)
    decoded = Dense(input_dim, activation='relu', name="output")(decoded)
    
    # Kompilacja modelu
    autoencoder = Model(inputs=input_layer, outputs=decoded)
    autoencoder.compile(optimizer=Adam(learning_rate=0.0001), loss='mean_squared_error')
    
    return autoencoder


def validate_feature_rankings(feature_rankings, df):
    missing_keys = [key for key in FEATURE_SET_KEYS if key not in feature_rankings]
    if missing_keys:
        raise KeyError(
            f"Brak wymaganych rankingow w {RANKINGS_PATH}: {missing_keys}"
        )

    for key in FEATURE_SET_KEYS:
        features = feature_rankings[key]
        if not isinstance(features, list) or not features:
            raise ValueError(f"Ranking {key} musi byc niepusta lista cech.")

        missing_columns = [feature for feature in features if feature not in df.columns]
        if missing_columns:
            raise KeyError(
                f"Ranking {key} zawiera cechy nieobecne w creditcard.csv: "
                f"{missing_columns}"
            )


def make_top_p_labels(scores, p):
    if p <= 0 or p > len(scores):
        raise ValueError(f"P musi byc w zakresie 1..{len(scores)}, otrzymano: {p}")

    labels = pd.Series(0, index=scores.index, dtype=int)
    top_indices = scores.nlargest(p).index
    labels.loc[top_indices] = 1
    return labels


def main():
    """
    Główna funkcja realizująca Etap 2:
    1. Wczytuje dane i rankingi cech.
    2. Dla każdego zestawu cech (top-29, top-15, top-10):
        a. Przygotowuje i skaluje dane.
        b. Trenuje model autoenkodera.
        c. Oblicza błąd rekonstrukcji dla wszystkich danych.
        d. Generuje etykiety dla progów P={500, 1000, 1500}.
        e. Zapisuje 9 wynikowych zbiorów danych.
    """
    print("--- ETAP 2: Generowanie etykiet za pomocą Autoenkodera ---")
    tf.keras.utils.set_random_seed(MAIN_SEED)

    # 1. Wczytywanie danych
    print("Wczytywanie danych...")
    df = pd.read_csv('creditcard.csv')
    
    # Wczytanie rankingów cech z Etapu 1
    with open(RANKINGS_PATH, 'r') as f:
        feature_rankings = json.load(f)
    validate_feature_rankings(feature_rankings, df)
        
    # Przygotowanie katalogu na wyniki
    os.makedirs(LABELED_DIR, exist_ok=True)
    print(f"Wyniki będą zapisywane w podkatalogach: {LABELED_DIR}/<feature_set>/")

    # 2. Pętla po zestawach cech (whitelist - feature_rankings.json zawiera też metadane np. chosen_N)
    for feature_set_name in FEATURE_SET_KEYS:
        features = feature_rankings[feature_set_name]
        print(f"\n--- Przetwarzanie zestawu cech: {feature_set_name} ({len(features)} cech) ---")

        # Podkatalog dla bieżącego zestawu cech (np. top_29 -> top29)
        feature_set_dir = os.path.join(LABELED_DIR, feature_set_name.replace('_', ''))
        os.makedirs(feature_set_dir, exist_ok=True)

        # Przygotowanie danych dla bieżącego zestawu cech
        X = df[features]
        
        # Skalowanie danych - kluczowy krok dla sieci neuronowych
        # Cechy V1-V28 są już wyskalowane, ale 'Amount' nie.
        # StandardScaler dopasowujemy do całego zbioru, co jest akceptowalne w podejściu unsupervised.
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Podział danych na zbiór treningowy i walidacyjny (zgodnie z dokumentacją)
        # Używamy tylko danych bez oszustw do treningu, aby model nauczył się "normalności"
        # W naszym podejściu unsupervised nie mamy etykiet, więc trenujemy na wszystkich danych.
        # Podział na train/val jest potrzebny do monitorowania treningu.
        X_train, X_val = train_test_split(X_scaled, test_size=0.2, random_state=MAIN_SEED)
        
        print(f"Kształt danych treningowych: {X_train.shape}")
        print(f"Kształt danych walidacyjnych: {X_val.shape}")

        # 3. Budowa i trening autoenkodera
        input_dim = X_scaled.shape[1]
        autoencoder = build_autoencoder(input_dim)
        
        # Definicja EarlyStopping (zgodnie z dokumentacją)
        early_stopping = EarlyStopping(
            monitor='val_loss', 
            patience=25, 
            restore_best_weights=True,
            verbose=1
        )
        
        print("Rozpoczynanie treningu autoenkodera...")
        autoencoder.fit(
            X_train, X_train,
            epochs=250,
            batch_size=256,
            shuffle=True,
            validation_data=(X_val, X_val),
            callbacks=[early_stopping],
            verbose=1
        )
        
        # 4. Obliczenie błędu rekonstrukcji
        print("Obliczanie błędu rekonstrukcji dla całego zbioru danych...")
        X_reconstructed = autoencoder.predict(X_scaled, batch_size=256, verbose=0)
        mse = np.mean(np.power(X_scaled - X_reconstructed, 2), axis=1)
        
        reconstruction_errors = pd.Series(
            mse,
            index=df.index,
            name='reconstruction_error',
        )
        
        # 5. Generowanie etykiet i zapis wyników
        for p in P_THRESHOLDS:
            print(f"Generowanie etykiet dla P={p}...")
            
            # Oznaczamy dokladnie P rekordow z najwyzszym bledem rekonstrukcji.
            generated_labels = make_top_p_labels(reconstruction_errors, p)
            
            # Przygotowanie finalnego DataFrame do zapisu
            df_labeled = df.copy()
            df_labeled['generated_class'] = generated_labels
            
            # Sprawdzenie, czy liczba wygenerowanych fraudów jest poprawna
            num_generated_frauds = df_labeled['generated_class'].sum()
            print(f"   Liczba wygenerowanych fraudów: {num_generated_frauds} (oczekiwano ok. {p})")
            
            # Zapis do pliku
            output_filename = f"labeled_data_p{p}.csv"
            output_path = os.path.join(feature_set_dir, output_filename)
            df_labeled.to_csv(output_path, index=False)
            print(f"   Zapisano do pliku: {output_path}")

    print("\n--- Etap 2 zakończony pomyślnie! ---")
    n_outputs = len(FEATURE_SET_KEYS) * len(P_THRESHOLDS)
    print(f"Wygenerowano i zapisano {n_outputs} zbiorów danych w katalogu '{LABELED_DIR}'.")


if __name__ == "__main__":
    main()
