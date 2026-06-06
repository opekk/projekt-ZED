import os
import json
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

# Flaga konfiguracyjna - True = smoke test, False = pełna ewaluacja
SMOKE_TEST = False

ARTIFACTS_DIR = 'artifacts'
FEATURE_SELECTION_DIR = os.path.join(ARTIFACTS_DIR, 'feature_selection')
LABELED_DIR = os.path.join(ARTIFACTS_DIR, 'labeled_datasets')
EVALUATION_DIR = os.path.join(ARTIFACTS_DIR, 'evaluation')
RANKINGS_PATH = os.path.join(FEATURE_SELECTION_DIR, 'feature_rankings.json')

FEATURE_SETS_FULL = ['top29', 'top15', 'top10']
P_VALUES_FULL = [500, 1000, 1500]

FEATURE_SETS_SMOKE = ['top15']
P_VALUES_SMOKE = [1500]

N_REPEATS_FULL = 10
N_REPEATS_SMOKE = 1
N_SPLITS = 5


def build_models():
    """Dwa modele nadzorowane uzywane w uproszczonej ewaluacji."""
    return {
        'RF': RandomForestClassifier(n_estimators=100, max_depth=4, n_jobs=-1, random_state=42),
        'LR': LogisticRegression(max_iter=1000, random_state=42),
    }


def feature_set_to_key(feature_set_name):
    """top15 -> top_15 (klucz w feature_rankings.json)"""
    return feature_set_name.replace('top', 'top_')


def evaluate_fold(X_train, X_test, y_gen_train, y_true_test):
    """Ewaluuje RF/LR oraz IF baseline na jednym foldzie. Zwraca dict model -> AUPRC."""
    if np.unique(y_gen_train).size < 2:
        raise ValueError(
            "Fold treningowy zawiera tylko jedna klase generated_class; "
            "modele nadzorowane nie moga byc poprawnie wytrenowane."
        )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = {}

    # Modele nadzorowane ucza sie na generated_class, a oceniane sa na ground truth.
    for name, model in build_models().items():
        model.fit(X_train_s, y_gen_train)
        proba = model.predict_proba(X_test_s)[:, 1]
        results[name] = average_precision_score(y_true_test, proba)

    # Isolation Forest - nienadzorowany baseline (nie widzi y_gen_train)
    iso = IsolationForest(n_estimators=100, contamination='auto',
                          random_state=42, n_jobs=-1)
    iso.fit(X_train_s)
    scores = -iso.score_samples(X_test_s)  # negacja: wyższe = bardziej anomalia
    results['IF'] = average_precision_score(y_true_test, scores)

    return results


def evaluate_dataset(feature_set, p, features, n_repeats):
    """Ewaluacja jednego z 9 zbiorów. Zwraca listę wierszy do zapisu."""
    csv_path = os.path.join(LABELED_DIR, feature_set, f'labeled_data_p{p}.csv')
    print(f"\n=== {feature_set} / p={p} ===")
    print(f"Wczytywanie: {csv_path}")
    df = pd.read_csv(csv_path)

    required_columns = set(features) | {'Class', 'generated_class'}
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise KeyError(f"Brak kolumn w {csv_path}: {missing_columns}")

    X = df[features].values
    y_generated = df['generated_class'].values
    y_true = df['Class'].values
    n_generated = int(y_generated.sum())
    if n_generated != p:
        print(f"  UWAGA: generated_class ma {n_generated} pozytywnych etykiet, oczekiwano {p}.")

    rows = []
    for repeat in range(n_repeats):
        seed = 42 + repeat
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)

        # Stratyfikacja na y_true (ground truth) - zgodnie z paperem, str. 14:
        # "the ground truth labels are used for the splits"
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y_true)):
            t0 = time.time()
            fold_results = evaluate_fold(
                X[train_idx], X[test_idx],
                y_generated[train_idx], y_true[test_idx],
            )
            elapsed = time.time() - t0

            n_train_pos = int(y_generated[train_idx].sum())
            n_test_true_pos = int(y_true[test_idx].sum())

            for model_name, auprc in fold_results.items():
                rows.append({
                    'feature_set': feature_set,
                    'P': p,
                    'model': model_name,
                    'repeat': repeat,
                    'fold': fold,
                    'auprc': auprc,
                    'n_train_positives': n_train_pos,
                    'n_test_true_positives': n_test_true_pos,
                })

            scores_str = '  '.join(f'{m}={v:.4f}' for m, v in fold_results.items())
            print(f"  repeat={repeat} fold={fold} "
                  f"(train_pos={n_train_pos}, test_true_pos={n_test_true_pos}, "
                  f"{elapsed:.1f}s)  {scores_str}")

    return rows


def main():
    mode = "SMOKE TEST" if SMOKE_TEST else "PEŁNA EWALUACJA"
    print(f"--- ETAP 3: {mode} ---")

    feature_sets = FEATURE_SETS_SMOKE if SMOKE_TEST else FEATURE_SETS_FULL
    p_values = P_VALUES_SMOKE if SMOKE_TEST else P_VALUES_FULL
    n_repeats = N_REPEATS_SMOKE if SMOKE_TEST else N_REPEATS_FULL

    n_models = len(build_models()) + 1  # +1 dla IF baseline
    expected_runs = len(feature_sets) * len(p_values) * n_models * n_repeats * N_SPLITS
    print(f"Planowane uruchomienia: {len(feature_sets)} dataset × "
          f"{len(p_values)} P × {n_models} modeli × {n_repeats} powtórzeń × "
          f"{N_SPLITS} foldów = {expected_runs}")

    with open(RANKINGS_PATH, 'r') as f:
        feature_rankings = json.load(f)

    missing_keys = [
        feature_set_to_key(fs)
        for fs in feature_sets
        if feature_set_to_key(fs) not in feature_rankings
    ]
    if missing_keys:
        raise KeyError(f"Brak wymaganych rankingow w {RANKINGS_PATH}: {missing_keys}")

    all_rows = []
    t_start = time.time()

    for fs in feature_sets:
        features = feature_rankings[feature_set_to_key(fs)]
        for p in p_values:
            all_rows.extend(evaluate_dataset(fs, p, features, n_repeats))

    total_elapsed = time.time() - t_start
    print(f"\n--- Zakończono w {total_elapsed:.1f}s ---")

    os.makedirs(EVALUATION_DIR, exist_ok=True)
    out_name = 'etap3_results_smoke.csv' if SMOKE_TEST else 'etap3_results.csv'
    out_path = os.path.join(EVALUATION_DIR, out_name)
    results_df = pd.DataFrame(all_rows)
    if results_df.empty:
        raise RuntimeError("Brak wynikow do zapisu; sprawdz pliki wejsciowe Etapu 2.")

    results_df.to_csv(out_path, index=False)
    print(f"Wyniki zapisane do: {out_path}  ({len(results_df)} wierszy)")

    print("\n--- Średnie AUPRC (feature_set × P × model) ---")
    summary = results_df.groupby(['feature_set', 'P', 'model'])['auprc'].agg(['mean', 'std'])
    print(summary.round(4))


if __name__ == '__main__':
    main()
