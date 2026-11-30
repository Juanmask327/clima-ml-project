"""
============================================================
PREDICCIÓN CLIMÁTICA ML · Análisis Exploratorio (EDA)
============================================================
Genera las figuras del capítulo de datos de la tesis a partir del
dataset horario real (weather_data.csv) y de los registros crudos
(weather_data_real.csv).

Salida: docs/figuras/*.png + estadísticas por consola.

Uso (desde la raíz del proyecto):
    python backend/data/eda_datos_reales.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')                     # sin display
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DATA_DIR = Path(__file__).parent
HOURLY   = DATA_DIR / 'weather_data.csv'
RAW      = DATA_DIR / 'weather_data_real.csv'
FIG_DIR  = DATA_DIR.parent.parent / 'docs' / 'figuras'

sns.set_theme(style='whitegrid', context='talk')
COLORS = {'rasberry_1': '#185FA5', 'rasberry_3': '#0F6E56', 'rasberry_4': '#BA7517'}


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 55)
    print("  EDA · Datos reales de estaciones BME280")
    print("=" * 55)

    df = pd.read_csv(HOURLY, parse_dates=['time'])
    raw = pd.read_csv(RAW, parse_dates=['time'])

    # ── Estadísticas por consola ─────────────────────────────
    print(f"\n  Dataset horario: {len(df):,} horas · {df['estacion'].nunique()} estaciones")
    print(f"  Registros crudos: {len(raw):,}")
    print("\n  Estadísticas horarias:")
    print(df[['temp_actual', 'humedad', 'presion', 'temp_next']].describe()
          .round(2).to_string())

    # ═══════════════════════════════════════════════════════
    # Fig 1 · Cobertura de muestreo por estación (timeline)
    # ═══════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(14, 4.5))
    for i, (est, g) in enumerate(sorted(raw.groupby('estacion'))):
        dias = pd.to_datetime(g['time']).dt.normalize()
        dias_contados = dias.value_counts().sort_index()
        fechas = dias_contados.index
        intensidad = dias_contados.values / dias_contados.values.max()
        ax.scatter(fechas, np.full(len(fechas), i), s=40 + intensidad * 260,
                   c=COLORS.get(est, 'gray'), alpha=0.85, label=f"{est} (días: {len(fechas)})")
    ax.set_yticks(range(3))
    ax.set_yticklabels(sorted(raw['estacion'].unique()))
    ax.set_xlabel('Fecha')
    ax.set_title('Cobertura de muestreo: días con datos y volumen de registros')
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.legend(loc='upper right', fontsize='small')
    fig.tight_layout()
    fig.savefig(FIG_DIR / '01_cobertura_muestreo.png', dpi=150)
    plt.close(fig)

    # ═══════════════════════════════════════════════════════
    # Fig 2 · Series temporales horarias
    # ═══════════════════════════════════════════════════════
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    for ax, est in zip(axes, sorted(df['estacion'].unique())):
        g = df[df['estacion'] == est].sort_values('time')
        ax.plot(g['time'], g['temp_actual'], color=COLORS.get(est, 'gray'),
                lw=1.2, label='temp_actual')
        ax.plot(g['time'], g['temp_next'], color='gray', alpha=0.0)  # eje común
        ax.set_ylabel('Temp (°C)')
        ax.set_title(f'{est} — temperatura horaria media ({len(g)} h)')
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.suptitle('Series temporales de temperatura por estación', y=1.0, fontsize=18)
    fig.tight_layout()
    fig.savefig(FIG_DIR / '02_series_temporales.png', dpi=150)
    plt.close(fig)

    # ═══════════════════════════════════════════════════════
    # Fig 3 · Distribuciones
    # ═══════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, col, unidad in zip(
            axes, ['temp_actual', 'humedad', 'presion'], ['°C', '%', 'hPa']):
        for est, g in df.groupby('estacion'):
            sns.kdeplot(g[col], ax=ax, label=est, fill=True, alpha=0.25,
                        color=COLORS.get(est, 'gray'))
        ax.set_xlabel(f'{col} ({unidad})')
        ax.set_ylabel('densidad')
        ax.legend(fontsize='small')
    fig.suptitle('Distribuciones de las variables del sensor BME280 (horarias)', y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / '03_distribuciones.png', dpi=150)
    plt.close(fig)

    # ═══════════════════════════════════════════════════════
    # Fig 4 · Ciclo diario promedio
    # ═══════════════════════════════════════════════════════
    df['hora'] = df['time'].dt.hour
    ciclo = df.groupby('hora').agg(temp=('temp_actual', 'mean'),
                                    temp_std=('temp_actual', 'std'),
                                    hum=('humedad', 'mean'))
    fig, ax1 = plt.subplots(figsize=(12, 5.5))
    ax1.plot(ciclo.index, ciclo['temp'], color='#D85A30', lw=2.5,
             marker='o', ms=6, label='Temperatura media')
    ax1.fill_between(ciclo.index, ciclo['temp'] - ciclo['temp_std'],
                     ciclo['temp'] + ciclo['temp_std'],
                     color='#D85A30', alpha=0.15, label='± 1 desv. estándar')
    ax1.set_xlabel('Hora del día (local)')
    ax1.set_ylabel('Temperatura (°C)', color='#D85A30')
    ax1.set_xticks(range(0, 24, 2))

    ax2 = ax1.twinx()
    ax2.plot(ciclo.index, ciclo['hum'], color='#185FA5', lw=2,
             ls='--', marker='s', ms=5, label='Humedad media')
    ax2.set_ylabel('Humedad (%)', color='#185FA5')
    fig.suptitle('Ciclo diario promedio (todas las estaciones): termoperiodo y humedad inversa', y=1.02)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc='upper left', fontsize='small')
    fig.tight_layout()
    fig.savefig(FIG_DIR / '04_ciclo_diario.png', dpi=150)
    plt.close(fig)

    # ═══════════════════════════════════════════════════════
    # Fig 5 · Correlaciones
    # ═══════════════════════════════════════════════════════
    hora = df['time'].dt.hour + df['time'].dt.minute / 60
    corr_df = pd.DataFrame({
        'temp_actual': df['temp_actual'],
        'humedad': df['humedad'],
        'presion': df['presion'],
        'hour_sin': np.sin(2 * np.pi * hora / 24),
        'hour_cos': np.cos(2 * np.pi * hora / 24),
        'temp_next': df['temp_next'],
    })
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(corr_df.corr(), annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, vmin=-1, vmax=1, square=True,
                cbar_kws={'label': 'correlación de Pearson'}, ax=ax)
    ax.set_title('Correlaciones: features del modelo y objetivo (temp_next)')
    fig.tight_layout()
    fig.savefig(FIG_DIR / '05_correlaciones.png', dpi=150)
    plt.close(fig)

    # ═══════════════════════════════════════════════════════
    # Fig 6 · Estructura de persistencia (t → t+1h)
    # ═══════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.scatter(df['temp_actual'], df['temp_next'], s=18, alpha=0.5,
               c=df['time'].dt.hour, cmap='twilight', edgecolors='none')
    lim = [df['temp_actual'].min() - 1, df['temp_actual'].max() + 1]
    ax.plot(lim, lim, 'k--', lw=1.2, label='identidad (t+1h = t)')
    ax.set_xlabel('Temperatura actual (°C)')
    ax.set_ylabel('Temperatura siguiente hora (°C)')
    ax.set_title(f"temp_next vs temp_actual (r = {df['temp_actual'].corr(df['temp_next']):.3f})\n"
                 "Color = hora del día")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / '06_persistencia.png', dpi=150)
    plt.close(fig)

    # ── Correlación clave ───────────────────────────────────
    r = df['temp_actual'].corr(df['temp_next'])
    print(f"\n  Correlación temp_actual → temp_next: r = {r:.4f}")
    print(f"  (alta = la persistencia es un baseline fuerte; el modelo")
    print(f"   debe aportar el ciclo horario y humedad/presión para superarla)")

    print(f"\n  ✓ 6 figuras guardadas en {FIG_DIR}")
    for f in sorted(FIG_DIR.glob('*.png')):
        print(f"    {f.name}")


if __name__ == '__main__':
    main()
