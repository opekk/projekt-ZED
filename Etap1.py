import os
import json
import time
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import shap
from scipy.stats import f_oneway, spearmanr, tukey_hsd

# KernelExplainer variant — porównanie z paperem (Kennedy et al. 2025).
# Paper używa KernelExplainer (model-agnostyczne); TreeExplainer dał 8/15 overlap z paperem.
# Cel tego runa: zmierzyć overlap@15 vs paper-top-15 dla KernelExplainer
# i zapisać wynik do osobnego JSON-a, żeby porównać z TreeExplainer-em.
N_GRID = [1000, 2000, 5000, 10000]
BACKGROUND_SIZE = 100
MAIN_SEED = 42
SPEARMAN_THRESHOLD = 0.98
OVERLAP15_THRESHOLD = 15
ANOVA_ALPHA = 0.05
ARTIFACTS_DIR = os.path.join('artifacts', 'feature_selection')
FEATURE_RANKINGS_PATH = os.path.join(ARTIFACTS_DIR, 'feature_rankings.json')
FEATURE_RANKINGS_KERNEL_PATH = os.path.join(ARTIFACTS_DIR, 'feature_rankings_kernel.json')

# Top-15 z paperu (str. 9, Kennedy et al. 2025)
PAPER_TOP15 = ['V13', 'V26', 'Amount', 'V22', 'V2', 'V24', 'V18', 'V19',
               'V12', 'V3', 'V25', 'V27', 'V10', 'V16', 'V4']


def overlap_at_k(ranking_a, ranking_b, k):
    return len(set(ranking_a[:k]) & set(ranking_b[:k]))


def shap_ranking(explainer, X_sample, features):
    shap_values = explainer.shap_values(X_sample, nsamples='auto')
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = np.asarray(shap_values, dtype=float)
    if shap_values.ndim != 2 or shap_values.shape[1] != len(features):
        raise ValueError(
            f"Nieoczekiwany ksztalt SHAP values: {shap_values.shape}; "
            f"oczekiwano (n_samples, {len(features)})."
        )
    abs_shap_values = np.abs(shap_values)
    mean_abs = abs_shap_values.mean(axis=0)
    importance = pd.Series(mean_abs, index=features)
    ranking = importance.sort_values(ascending=False).index.tolist()
    return ranking, importance, abs_shap_values


def phase_a_sweep(explainer, X_full, features):
    """Sweep N_GRID przez nested prefixy największego sample'a."""
    print("\n--- FAZA A: stability sweep (KernelExplainer) ---")
    print(f"N_GRID: {N_GRID}")

    max_n = max(N_GRID)
    X_sample_max = X_full.sample(n=max_n, random_state=MAIN_SEED).copy()

    rankings = {}
    importances = {}
    abs_shap_by_n = {}
    for n in N_GRID:
        t0 = time.time()
        X_sample = X_sample_max.iloc[:n]
        ranking, importance, abs_shap_values = shap_ranking(explainer, X_sample, features)
        elapsed = time.time() - t0
        rankings[n] = ranking
        importances[n] = importance
        abs_shap_by_n[n] = abs_shap_values
        ov15_paper = overlap_at_k(ranking, PAPER_TOP15, 15)
        ov10_paper = overlap_at_k(ranking, PAPER_TOP15[:10], 10)
        print(f"  N={n:>6}  top-5: {ranking[:5]}  "
              f"ov@15(paper)={ov15_paper}/15  ov@10(paper)={ov10_paper}/10  "
              f"({elapsed:.0f}s)")

    return rankings, importances, abs_shap_by_n


def compute_stability(rankings, importances, features):
    """Stabilność każdego N względem kolejnego N w siatce."""
    rows = []
    for i in range(len(N_GRID) - 1):
        n_curr, n_next = N_GRID[i], N_GRID[i + 1]
        sp, _ = spearmanr(
            importances[n_curr][features].values,
            importances[n_next][features].values,
        )
        ov10 = overlap_at_k(rankings[n_curr], rankings[n_next], 10)
        ov15 = overlap_at_k(rankings[n_curr], rankings[n_next], 15)
        rows.append({
            'N': n_curr,
            'N_next': n_next,
            'spearman_vs_next': sp,
            'overlap10_vs_next': ov10,
            'overlap15_vs_next': ov15,
        })
        print(f"  N={n_curr:>6} vs {n_next:>6}: "
              f"spearman={sp:.4f}  ov@10={ov10}/10  ov@15={ov15}/15")
    return rows


def choose_n(stability_rows):
    """Najmniejsze N z ov@15==15 i spearman>=0.98 względem kolejnego N."""
    for row in stability_rows:
        if (row['overlap15_vs_next'] >= OVERLAP15_THRESHOLD
                and row['spearman_vs_next'] >= SPEARMAN_THRESHOLD):
            return row['N']
    return None


def run_anova_hsd(abs_shap_values, features, ranking, alpha=ANOVA_ALPHA):
    """
    Walidacja finalnego rankingu: ANOVA sprawdza, czy srednie |SHAP| roznia sie
    miedzy cechami; Tukey HSD wskazuje, ktore pary cech roznia sie istotnie.
    """
    if abs_shap_values.ndim != 2 or abs_shap_values.shape[1] != len(features):
        raise ValueError(
            f"Nieoczekiwany ksztalt macierzy |SHAP|: {abs_shap_values.shape}; "
            f"oczekiwano (n_samples, {len(features)})."
        )

    feature_means = pd.Series(abs_shap_values.mean(axis=0), index=features)
    feature_ranks = {
        feature: rank
        for rank, feature in enumerate(ranking, start=1)
    }
    groups = [abs_shap_values[:, i] for i in range(len(features))]
    f_stat, p_value = f_oneway(*groups)
    anova_reject = bool(p_value < alpha)

    hsd_result = tukey_hsd(*groups)
    ci = hsd_result.confidence_interval(confidence_level=1 - alpha)
    top15 = set(ranking[:15])
    rows = []

    for i, feature_i in enumerate(features):
        for j in range(i + 1, len(features)):
            feature_j = features[j]
            p_pair = float(hsd_result.pvalue[i, j])
            reject = bool(p_pair < alpha)
            mean_diff = float(hsd_result.statistic[i, j])
            rows.append({
                'feature_a': feature_i,
                'feature_b': feature_j,
                'rank_a': feature_ranks[feature_i],
                'rank_b': feature_ranks[feature_j],
                'mean_abs_shap_a': float(feature_means[feature_i]),
                'mean_abs_shap_b': float(feature_means[feature_j]),
                'mean_diff_a_minus_b': mean_diff,
                'abs_mean_diff': abs(mean_diff),
                'p_value': p_pair,
                'ci_low': float(ci.low[i, j]),
                'ci_high': float(ci.high[i, j]),
                'reject_h0': reject,
                'top15_vs_outside_top15': (
                    (feature_i in top15) != (feature_j in top15)
                ),
            })

    hsd_df = pd.DataFrame(rows).sort_values(
        ['p_value', 'abs_mean_diff'],
        ascending=[True, False],
    )
    summary = {
        'alpha': alpha,
        'n_observations_per_feature': int(abs_shap_values.shape[0]),
        'n_features': len(features),
        'anova_f_statistic': float(f_stat),
        'anova_p_value': float(p_value),
        'anova_reject_h0_equal_means': anova_reject,
        'hsd_pairwise_tests': int(len(hsd_df)),
        'hsd_significant_pairs': int(hsd_df['reject_h0'].sum()),
        'hsd_top15_vs_outside_pairs': int(hsd_df['top15_vs_outside_top15'].sum()),
        'hsd_significant_top15_vs_outside_pairs': int(
            hsd_df[
                hsd_df['top15_vs_outside_top15']
                & hsd_df['reject_h0']
            ].shape[0]
        ),
    }
    return summary, hsd_df


def main():
    print("--- ETAP 1: SHAP feature selection (KernelExplainer, paper-faithful) ---")
    print("Wczytywanie creditcard.csv...")
    df = pd.read_csv('creditcard.csv')
    features = [c for c in df.columns if c not in ['Time', 'Class']]
    X = df[features]
    print(f"Dane: {X.shape}")

    print("\nTrening Isolation Forest na pełnym zbiorze...")
    iso = IsolationForest(
        n_estimators=100, contamination='auto',
        random_state=42, n_jobs=-1,
    )
    iso.fit(X)

    print(f"\nTworzenie background sample dla KernelExplainer ({BACKGROUND_SIZE} instancji)...")
    X_background = shap.sample(X, BACKGROUND_SIZE, random_state=42)

    print("Inicjalizacja KernelExplainer (iso.decision_function)...")
    explainer = shap.KernelExplainer(iso.decision_function, X_background)

    rankings, importances, abs_shap_by_n = phase_a_sweep(explainer, X, features)

    print("\n--- Stability table (pairwise N vs N_next) ---")
    stability_rows = compute_stability(rankings, importances, features)

    n_chosen = choose_n(stability_rows)
    if n_chosen is None:
        print(f"\nUWAGA: brak N spełniającego kryterium stabilności. "
              f"Wybieram największe N: {N_GRID[-1]}.")
        n_chosen = N_GRID[-1]
    else:
        print(f"\n*** Wybrane N = {n_chosen} ***")

    main_ranking = rankings[n_chosen]
    ov15_paper = overlap_at_k(main_ranking, PAPER_TOP15, 15)
    ov10_paper = overlap_at_k(main_ranking, PAPER_TOP15[:10], 10)

    print(f"\n--- Porównanie z paperem (chosen N={n_chosen}) ---")
    print(f"  overlap@15 vs paper: {ov15_paper}/15")
    print(f"  overlap@10 vs paper: {ov10_paper}/10")
    print(f"  Paper top-15: {PAPER_TOP15}")
    print(f"  Nasz  top-15: {main_ranking[:15]}")

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    print(f"\n--- ANOVA + Tukey HSD dla |SHAP| (chosen N={n_chosen}) ---")
    anova_summary, hsd_df = run_anova_hsd(
        abs_shap_by_n[n_chosen],
        features,
        main_ranking,
    )
    print(f"  ANOVA F={anova_summary['anova_f_statistic']:.6g}, "
          f"p={anova_summary['anova_p_value']:.6g}, "
          f"reject H0={anova_summary['anova_reject_h0_equal_means']}")
    print(f"  Tukey HSD: significant pairs="
          f"{anova_summary['hsd_significant_pairs']}/"
          f"{anova_summary['hsd_pairwise_tests']}")
    print(f"  Tukey HSD top-15 vs outside top-15: significant pairs="
          f"{anova_summary['hsd_significant_top15_vs_outside_pairs']}/"
          f"{anova_summary['hsd_top15_vs_outside_pairs']}")

    rankings_payload = {
        "top_29": main_ranking,
        "top_15": main_ranking[:15],
        "top_10": main_ranking[:10],
    }
    kernel_rankings_payload = {
        "explainer": "KernelExplainer",
        "chosen_N": n_chosen,
        "overlap15_vs_paper": ov15_paper,
        "overlap10_vs_paper": ov10_paper,
        "paper_top_15": PAPER_TOP15,
        **rankings_payload,
    }

    with open(FEATURE_RANKINGS_PATH, 'w') as f:
        json.dump(rankings_payload, f, indent=4)

    with open(FEATURE_RANKINGS_KERNEL_PATH, 'w') as f:
        json.dump(kernel_rankings_payload, f, indent=4)

    stability_df = pd.DataFrame(stability_rows)
    stability_df.to_csv(os.path.join(ARTIFACTS_DIR, 'shap_stability.csv'), index=False)
    stability_df.to_csv(os.path.join(ARTIFACTS_DIR, 'shap_stability_kernel.csv'), index=False)

    imp_chosen = importances[n_chosen].sort_values(ascending=False)
    importance_df = pd.DataFrame({
        'feature': imp_chosen.index,
        'mean_abs_shap': imp_chosen.values,
    })
    importance_df.to_csv(os.path.join(ARTIFACTS_DIR, 'shap_importance.csv'), index=False)
    importance_df.to_csv(os.path.join(ARTIFACTS_DIR, 'shap_importance_kernel.csv'), index=False)

    with open(os.path.join(ARTIFACTS_DIR, 'chosen_N.txt'), 'w') as f:
        f.write(f"{n_chosen}\n")

    with open(os.path.join(ARTIFACTS_DIR, 'feature_importance_anova_kernel.json'), 'w') as f:
        json.dump(anova_summary, f, indent=4)

    hsd_df.to_csv(
        os.path.join(ARTIFACTS_DIR, 'feature_importance_tukey_hsd_kernel.csv'),
        index=False,
    )

    # Per-N tabela overlap-u z paperem (pełna ścieżka: jak rośnie z N)
    overlap_rows = []
    for n in N_GRID:
        ranking = rankings[n]
        overlap_rows.append({
            'N': n,
            'overlap15_vs_paper': overlap_at_k(ranking, PAPER_TOP15, 15),
            'overlap10_vs_paper': overlap_at_k(ranking, PAPER_TOP15[:10], 10),
            'top15': ','.join(ranking[:15]),
        })
    pd.DataFrame(overlap_rows).to_csv(
        os.path.join(ARTIFACTS_DIR, 'kernel_vs_paper_overlap.csv'),
        index=False,
    )

    print(f"\nZapisano:")
    print(f"  - {FEATURE_RANKINGS_PATH}")
    print(f"  - {FEATURE_RANKINGS_KERNEL_PATH}")
    print(f"  - {os.path.join(ARTIFACTS_DIR, 'chosen_N.txt')}")
    print(f"  - {os.path.join(ARTIFACTS_DIR, 'shap_stability.csv')}")
    print(f"  - {os.path.join(ARTIFACTS_DIR, 'shap_stability_kernel.csv')}")
    print(f"  - {os.path.join(ARTIFACTS_DIR, 'shap_importance.csv')}")
    print(f"  - {os.path.join(ARTIFACTS_DIR, 'shap_importance_kernel.csv')}")
    print(f"  - {os.path.join(ARTIFACTS_DIR, 'feature_importance_anova_kernel.json')}")
    print(f"  - {os.path.join(ARTIFACTS_DIR, 'feature_importance_tukey_hsd_kernel.csv')}")
    print(f"  - {os.path.join(ARTIFACTS_DIR, 'kernel_vs_paper_overlap.csv')}")


if __name__ == "__main__":
    main()
