"""
============================================================
PREDICCIÓN CLIMÁTICA ML · Explicabilidad con SHAP
============================================================
Analiza POR QUÉ el modelo predice lo que predice: contribución de
cada feature a la predicción de la temperatura de la siguiente hora.

Genera (docs/figuras/):
    07_shap_resumen.png        · beeswarm global
    08_shap_importancia.png    · importancia media (bar)
    09_shap_dependencia.png    · dependencia de la feature top

Uso (desde la raíz del proyecto):
    python backend/model/shap_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

MODEL_DIR = Path(__file__).parent
DATA_DIR  = MODEL_DIR.parent / 'data'
FIG_DIR   = MODEL_DIR.parent.parent / 'docs' / 'figuras'

FEATURE_LABELS = {
    'temp_actual': 'Temperatura actual',
    'humedad': 'Humedad relativa',
    'presion': 'Presión atmosférica',
    'hour_sin': 'Ciclo diario (sin)',
    'hour_cos': 'Ciclo diario (cos)',
    'hum_effect': 'Efecto humedad',
    'heat_index': 'Índice de calor',
}


def main():
    print("=" * 55)
    print("  SHAP · Explicabilidad del modelo")
    print("=" * 55)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Artefacto y datos ─────────────────────────────────
    art = joblib.load(MODEL_DIR / 'clima_model.joblib')
    pipeline = art['pipeline']
    features = art['features']
    mode = art.get('mode', 'sintetico')
    if mode != 'real':
        print("  ⚠ El artefacto no es del modo real. Re-entrena primero.")
        return

    df = pd.read_csv(DATA_DIR / 'weather_data.csv', parse_dates=['time'])

    # Reproducir el feature engineering del entrenamiento
    sys.path.insert(0, str(MODEL_DIR))
    from train_model import feature_engineering_real
    df_fe = feature_engineering_real(df)
    X = df_fe[features].values

    print(f"  Modelo: {art.get('arch', '?')} · {len(X)} muestras · {len(features)} features")

    # ── 2. Extraer el modelo (xgb) y los datos escalados ──────
    scaler = pipeline.named_steps['scaler']
    model  = pipeline.named_steps.get('model') or pipeline.named_steps.get('ensemble')
    X_scaled = scaler.transform(X)

    # ── 3. Valores SHAP ──────────────────────────────────────
    print("\n[1/3] Calculando valores SHAP (TreeExplainer)...")
    xgb_model = model.named_steps['model'] if hasattr(model, 'named_steps') else model
    if hasattr(model, 'estimators_'):
        # stacking: se explica solo el XGBoost (base learner principal)
        print("  ⚠ El artefacto es stacking; se explica su base learner XGBoost.")
        xgb_model = model.estimators_[0]

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_scaled)

    # Para mostrar: etiquetas legibles y valores ORIGINALES (sin escalar)
    labels = [FEATURE_LABELS.get(f, f) for f in features]
    valores_originales = X_scaled.copy()
    # el beeswarm muestra los valores tal cual entran al modelo;
    # para legibilidad se sustituye por los originales de cada feature
    exp = shap.Explanation(
        values=shap_values,
        base_values=explainer.expected_value,
        data=X,                          # valores originales (legibles)
        feature_names=labels,
    )

    # ── 4. Figuras ───────────────────────────────────────────
    print("[2/3] Generando figuras...")

    # Beeswarm global
    plt.figure()
    shap.plots.beeswarm(exp, max_display=len(features), show=False)
    plt.title('¿Cómo empuja cada feature la predicción de temp_next?', fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG_DIR / '07_shap_resumen.png', dpi=150, bbox_inches='tight')
    plt.close('all')

    # Importancia media (|SHAP|)
    plt.figure()
    shap.plots.bar(exp, max_display=len(features), show=False)
    plt.title('Importancia media de cada feature (|SHAP|)', fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG_DIR / '08_shap_importancia.png', dpi=150, bbox_inches='tight')
    plt.close('all')

    # Dependencia de la feature más importante
    top_idx = int(np.argsort(np.abs(shap_values).mean(axis=0))[-1])
    plt.figure()
    shap.plots.scatter(exp[:, top_idx], color=exp, show=False)
    plt.title(f'Dependencia: {labels[top_idx]}', fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG_DIR / '09_shap_dependencia.png', dpi=150, bbox_inches='tight')
    plt.close('all')

    # ── 5. Lectura de resultados ─────────────────────────────
    print("[3/3] Interpretación:")
    orden = np.argsort(-np.abs(shap_values).mean(axis=0))
    for i in orden:
        print(f"    {labels[i]:<22} |SHAP| medio = {np.abs(shap_values[:, i]).mean():.3f}")

    print(f"\n  ✓ 3 figuras guardadas en {FIG_DIR}")


if __name__ == '__main__':
    main()
