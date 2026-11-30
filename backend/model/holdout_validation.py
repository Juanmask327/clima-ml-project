"""
============================================================
PREDICCIÓN CLIMÁTICA ML · Validación con HOLDOUT temporal
============================================================
Evalúa el modelo en un periodo FINAL reservado que nunca se usa
para entrenar ni optimizar — el estándar más riguroso para reportar
en la tesis.

Metodología:
    1. El dataset horario (381 filas, ordenado por tiempo) se divide:
         TRAIN  = primeras horas  (80 %)
         HOLDOUT = últimas horas   (20 %, los días finales de dic-2024)
    2. Sobre TRAIN únicamente:
         - Optuna (50 trials, TimeSeriesSplit) → hiperparámetros
         - Selección de arquitectura (XGB vs stacking) por CV
         - Entrenamiento final
    3. Una ÚNICA evaluación sobre HOLDOUT, comparada contra el
       baseline de persistencia (t+1h = t).

Esto responde a: "¿cuál sería el error real del modelo ante horas
que nunca vio, incluida la elección de hiperparámetros?"

Uso (desde la raíz del proyecto):
    python backend/model/holdout_validation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# UTF-8 en consola de Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).parent))
from train_model import (  # noqa: E402
    REAL_FEATURES_EXT,
    DATA_PATH,
    es_dataset_real,
    evaluate_model,
    feature_engineering_real,
    optimize_xgboost,
    build_pipeline_xgb,
    build_pipeline_stacking,
)

HOLDOUT_FRAC = 0.20          # últimas horas reservadas
OUT_JSON = Path(__file__).parent / 'holdout_results.json'


def main():
    print("=" * 55)
    print("  VALIDACIÓN CON HOLDOUT TEMPORAL")
    print("=" * 55)

    # ── 1. Datos ─────────────────────────────────────────────
    df = pd.read_csv(DATA_PATH)
    if not es_dataset_real(df):
        print("  ✗ El dataset no es del esquema real. Ejecuta antes")
        print("    data/prepare_real_dataset.py")
        return
    df = feature_engineering_real(df)

    X = df[REAL_FEATURES_EXT].values
    y = df['temp_next'].values
    tiempos = pd.to_datetime(df['time'])

    # ── 2. División temporal ─────────────────────────────────
    n_holdout = int(len(df) * HOLDOUT_FRAC)
    n_train = len(df) - n_holdout
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_ho, y_ho = X[n_train:], y[n_train:]

    print(f"\n  Dataset: {len(df)} horas")
    print(f"  TRAIN  : {n_train} horas  ({tiempos.iloc[0]:%Y-%m-%d} → {tiempos.iloc[n_train-1]:%Y-%m-%d})")
    print(f"  HOLDOUT: {n_holdout} horas  ({tiempos.iloc[n_train]:%Y-%m-%d} → {tiempos.iloc[-1]:%Y-%m-%d})")
    print(f"  (el holdout NUNCA se usa para Optuna ni para elegir arquitectura)")

    # ── 3. Optimización SOLO con TRAIN ───────────────────────
    print("\n[1/4] Optuna (50 trials, TimeSeriesSplit, solo TRAIN)...")
    xgb_params = optimize_xgboost(X_tr, y_tr, n_trials=50)

    print("\n[2/4] Selección de arquitectura por CV (solo TRAIN)...")
    candidatos = [('xgb', build_pipeline_xgb(xgb_params)),
                  ('stacking', build_pipeline_stacking(xgb_params))]
    resultados = {}
    for nombre, pipe in candidatos:
        try:
            m = evaluate_model(pipe, X_tr, y_tr)
            resultados[nombre] = (m, pipe)
            print(f"    {nombre:<9} RMSE CV {m['rmse_mean']:.4f} ± {m['rmse_std']:.4f}")
        except Exception as e:
            print(f"    {nombre:<9} NO EVALUABLE: {type(e).__name__}")

    arch, (cv_metrics, pipeline) = min(
        resultados.items(), key=lambda kv: kv[1][0]['rmse_mean'])
    print(f"    ✓ Arquitectura elegida: {arch.upper()}")

    print("\n[3/4] Entrenamiento final con TRAIN completo...")
    pipeline.fit(X_tr, y_tr)

    # ── 4. Evaluación ÚNICA sobre HOLDOUT ────────────────────
    print("\n[4/4] Evaluación sobre HOLDOUT (una sola vez)...")
    y_hat = pipeline.predict(X_ho)

    ho = {
        'rmse': float(np.sqrt(mean_squared_error(y_ho, y_hat))),
        'mae':  float(mean_absolute_error(y_ho, y_hat)),
        'r2':   float(r2_score(y_ho, y_hat)),
    }
    persist = {
        'rmse': float(np.sqrt(mean_squared_error(y_ho, X_ho[:, 0]))),
        'mae':  float(mean_absolute_error(y_ho, X_ho[:, 0])),
        'r2':   float(r2_score(y_ho, X_ho[:, 0])),
    }

    print("\n  ┌────────────────────────────────────────────────┐")
    print(f"  │  MODELO ({arch.upper()}) — HOLDOUT ({n_holdout} horas finales)  │")
    print(f"  │  RMSE : {ho['rmse']:.4f} °C                          │")
    print(f"  │  MAE  : {ho['mae']:.4f} °C                          │")
    print(f"  │  R²   : {ho['r2']:.4f}                             │")
    print("  ├────────────────────────────────────────────────┤")
    print(f"  │  PERSISTENCIA (t+1h = t) sobre el mismo holdout │")
    print(f"  │  RMSE : {persist['rmse']:.4f} °C                          │")
    print(f"  │  MAE  : {persist['mae']:.4f} °C                          │")
    print(f"  │  R²   : {persist['r2']:.4f}                             │")
    print("  └────────────────────────────────────────────────┘")

    veredicto = ("SUPERA" if ho['rmse'] < persist['rmse'] else
                 "NO SUPERA") + " al baseline de persistencia"
    print(f"\n  El modelo {veredicto} (Δ RMSE = {persist['rmse'] - ho['rmse']:+.4f} °C)")

    # ── 5. Persistencia del informe ──────────────────────────
    informe = {
        'metodologia': {
            'dataset': str(DATA_PATH),
            'n_total': int(len(df)),
            'n_train': int(n_train),
            'n_holdout': int(n_holdout),
            'holdout_frac': HOLDOUT_FRAC,
            'train_rango':  [str(tiempos.iloc[0]), str(tiempos.iloc[n_train - 1])],
            'holdout_rango': [str(tiempos.iloc[n_train]), str(tiempos.iloc[-1])],
            'nota': ('Optuna y la selección de arquitectura usaron SOLO el split '
                     'de train; el holdout se evaluó una única vez'),
        },
        'arquitectura': arch,
        'xgb_params': xgb_params,
        'cv_train': {k: float(v) for k, v in cv_metrics.items()},
        'holdout_modelo': ho,
        'holdout_persistencia': persist,
    }
    OUT_JSON.write_text(json.dumps(informe, indent=2, ensure_ascii=False),
                        encoding='utf-8')
    print(f"\n  ✓ Informe guardado → {OUT_JSON}")


if __name__ == '__main__':
    main()
