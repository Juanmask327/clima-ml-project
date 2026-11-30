# 📘 Documentación técnica · Predicción Climática por Micro-zonas

> **Proyecto de tesis doctoral** — Ingeniería de Software
> Autor: César Augusto Guerrero Mateus
> Repositorio: https://github.com/Juanmask327/clima-ml-project
> Última actualización: 30/11/2026

---

## 1. Resumen ejecutivo

Sistema de **predicción de temperatura a una hora vista (t+1h)** por micro-zona
climática urbana, construido íntegramente sobre **datos reales** capturados por
estaciones Raspberry Pi con sensor BME280 (temperatura, humedad, presión) en
Bogotá D.C. (~2.600 m s.n.m.).

| Indicador | Valor |
|---|---|
| Registros crudos procesados | 432,823 (3 estaciones) |
| Dataset de entrenamiento | 381 horas agregadas |
| Modelo | XGBoost (elegido por CV) |
| R² (CV temporal) | 0.826 ± 0.105 |
| RMSE (CV temporal) | 2.147 ± 0.987 °C |
| **RMSE holdout (76 h no vistas)** | **1.892 °C vs 2.232 del naive (+15 %)** |
| Tests automatizados | 30/30 |
| Despliegue | Docker + túnel público + configs cloud |

El prototipo incluye: pipeline de ingesta reproducible, entrenamiento con
selección automática de arquitectura, API REST, aplicación web con mapa
geoespacial, análisis de explicabilidad (SHAP) y validación con holdout
temporal.

---

## 2. Contexto y problema

Los pronósticos meteorológicos regionales operan a escalas de decenas de
kilómetros. Sin embargo, la temperatura dentro de una ciudad varía
sustancialmente entre micro-zonas (islas de calor, corredores de viento,
cobertura vegetal): dos puntos a 3 km pueden diferir varios grados.

**Problema:** predecir la temperatura de la siguiente hora en una micro-zona
urbana concreta, usando solo mediciones locales de bajo coste (sensor BME280:
~USD 10), sin depender de servicios externos.

**Requisitos del dominio:**
- Horizonte de 1 hora (suficiente para decisiones operativas: riego, eventos,
  obra, demanda energética).
- Hardware reproducible y barato (Raspberry Pi + BME280).
- Honestidad metodológica: validación temporal sin fuga de información.

---

## 3. Objetivos

1. **Objetivo general.** Desarrollar un prototipo de sistema de predicción
   climática por micro-zona con datos reales de estaciones de bajo coste.

2. **Objetivos específicos.**
   - Integrar y depurar datos crudos de 3 estaciones BME280 (dumps MySQL).
   - Entrenar y validar un modelo ML con metodología de series temporales.
   - Comparar arquitecturas y baselines de forma rigurosa.
   - Exponer el modelo como API REST + aplicación web con mapa geoespacial.
   - Explicar las predicciones (SHAP) y documentar limitaciones con
     aplicabilidad real.

---

## 4. Arquitectura del sistema

```
[ Estaciones Raspberry Pi + BME280 ]     temp/hum/pres cada 5 s
        │
        ▼
[ data/parse_stations.py ]               4 dumps (SQL/CSV) → 432,823 regs
        │                                deduplicación automática
        ▼
[ data/prepare_real_dataset.py ]         agregación horaria + target t+1h
        │                                → 381 horas válidas
        ▼
[ model/train_model.py ]                 Optuna (50 trials, TimeSeriesSplit)
        │                                selección de arquitectura por CV
        ▼
[ clima_model.joblib ]                   pipeline + métricas + metadatos
        │
        ▼
[ api/main.py · FastAPI ]                /predict /forecast /model/info
        │                                /health /api/info
        ▼
[ Aplicación web ]                       5 pestañas: predicción interactiva,
        │                                pronóstico 7 días, métricas, mapa
        │                                geoespacial (Bogotá), explicación
        ▼
[ Despliegue ]                           Docker + túnel Cloudflare +
                                         configs Render/Fly/Railway
```

**Stack:** Python 3.14 (local) / 3.12 (Docker) · FastAPI · XGBoost ·
scikit-learn · Optuna · pandas · pytest · Chart.js · Docker · GitHub Actions.

---

## 5. Datos

### 5.1 Fuente

Estaciones Raspberry Pi con sensor **BME280** que registran cada 5 segundos:
`estacion, time, temperatura, presion, humedad`. Los dumps crudos
(phpMyAdmin) se conservan versionados en `backend/data/` como evidencia.

### 5.2 Cobertura real

| Estación | Registros | Horas válidas | Periodo |
|----------|-----------|---------------|---------|
| rasberry_1 | 191,106 | 76 | 2023-05-31 → 2024-12-26 |
| rasberry_3 | 113,831 | 124 | 2023-05-31 → 2024-12-30 |
| rasberry_4 | 127,892 | 181 | 2024-12-17 → 2024-12-31 |

> **Limitación documentada:** las estaciones no operaron de forma continua;
> los datos se concentran en 17 días de muestreo intenso entre mayo 2023 y
> diciembre 2024. Presión media ~750 hPa (altura de Bogotá).

### 5.3 Transformaciones

1. **Parser** (`parse_stations.py`): unifica SQL + CSV, valida y
   **deduplica** exports solapados (se detectaron 6 registros repetidos reales).
2. **Agregación horaria** (`prepare_real_dataset.py`): media por hora y
   estación; el target `temp_next` solo se construye cuando la hora siguiente
   es contigua (sin saltos) — garantiza que el problema sea realmente t+1h.
3. **Limpieza**: descartes fuera de rango físico (humedad 0–100 %,
   presión 600–850 hPa para altura, temp −10…50 °C).

---

## 6. Modelo

### 6.1 Features (7)

| Feature | Tipo |
|---|---|
| `temp_actual`, `humedad`, `presion` | medidas del sensor |
| `hour_sin`, `hour_cos` | ciclo diario codificado (sin discontinuidad 23→0) |
| `hum_effect`, `heat_index` | derivadas de humedad |

El sensor **no mide** viento, nubosidad ni UV — el esquema sintético
original que los incluía se conserva como legacy para pruebas.

### 6.2 Entrenamiento

1. **Optuna** (50 trials, TPE con semilla fija) optimizando RMSE con
   **TimeSeriesSplit** (5 folds, sin mezclar tiempo — K-Fold habría
   introducido fuga temporal).
2. **Selección automática de arquitectura** con la misma CV: se comparan
   XGBoost solo vs Stacking (XGB+RF+Ridge) vs baseline de persistencia.
   Gana la de menor RMSE.

### 6.3 Resultados

**Comparativa sobre todos los datos (CV temporal):**

| Arquitectura | RMSE | R² |
|--------------|------|-----|
| **XGBoost (elegido para despliegue)** | **2.147** | **0.826** |
| Stacking (XGB + RF + Ridge) | 2.622 | 0.715 |
| Persistencia (t+1h = t) | 2.154 | — |

**Validación con HOLDOUT** (`holdout_validation.py`): las últimas 76 horas
(29–31 dic 2024) se reservaron y **nunca** se usaron para entrenar, ni para
Optuna, ni para elegir arquitectura:

| Sobre HOLDOUT | RMSE | MAE | R² |
|---------------|------|-----|-----|
| Modelo (stacking, elegido en TRAIN) | **1.892** | **0.960** | **0.836** |
| Persistencia | 2.232 | 1.005 | 0.772 |

> **El modelo supera al naive por 0.34 °C (15 %) en datos nunca vistos.**
> Informe reproducible: `backend/model/holdout_results.json`.

### 6.4 Importancias y explicabilidad

Importancia por gain (XGBoost): `heat_index` 40.1 % · `temp_actual` 33.6 % ·
`humedad` 11.0 % · `hum_effect` 4.9 % · `presion` 4.3 % · ciclo diario 6.2 %.

**SHAP** (TreeExplainer, figuras `07-09` en `docs/figuras/`): la presión
aporta más a las predicciones individuales (3.ª por |SHAP|) que lo que
 sugiere su importancia por gain — coherente con el umbral de respuesta
detectado en ~751 hPa (limitación de árboles con pocos datos, documentada).

### 6.5 Sensibilidad del modelo

- **Hora del día:** respuesta suave y físicamente coherente (~20.1 °C de
  madrugada → pico ~21.9 °C a las 14:00 → descenso). El ciclo diario se
  aprendió correctamente.
- **Presión:** salto de umbral en ~751 hPa — los árboles la usan como
  indicador de régimen, no como driver continuo. Más datos lo suavizarán.

---

## 7. API REST

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/` | Aplicación web (5 pestañas) |
| GET | `/mapa/` | Mapa geoespacial de micro-zonas |
| GET | `/health` | Estado del servicio y del modelo |
| GET | `/api/info` | Metadatos de la API |
| POST | `/predict` | Predicción t+1h |
| POST | `/forecast` | Pronóstico 7 días (reproducible) |
| GET | `/model/info` | Métricas, arquitectura, importancias, HP |
| GET | `/docs` | Swagger interactivo |

**Esquema de entrada** (`/predict`):

```json
{ "temp": 19.0, "hum": 68.0, "pres": 752.0, "hora": 14 }
```

`temp`, `hum`, `pres` son las variables que mide el BME280; `hora` (0–23) es
opcional y usa la hora local del navegador (las estaciones registran en hora
local). El esquema sintético anterior (`wind`, `cloud`, `uv`) sigue aceptado
como opcional para compatibilidad. Rango de presión: 600–1100 hPa (acepta la
altura de Bogotá).

**Respuesta:** `pred_temp` (del modelo), `rain_prob`/`sensacion`/`confidence`
(heurísticas documentadas, no salida del modelo), `rmse` (real de CV),
`hora_usada` (transparencia del ciclo diario).

---

## 8. Aplicación web

| Pestaña | Contenido |
|---------|-----------|
| Predicción | 3 sliders BME280 + hora automática; predicción t+1h en vivo |
| Pronóstico 7 días | tarjetas + gráfico Chart.js, reproducible |
| Métricas del modelo | R²/RMSE/MAE reales, importancias, HP de Optuna, baseline |
| Mapa de zonas | Bogotá D.C. con 4 micro-zonas y predicciones en vivo |
| El prototipo | qué es, cómo funciona, aplicabilidad y limitaciones |

**Extras del header:**
- Badge de estado clicable → **panel de diagnóstico** de la API
  (servidor, arquitectura, horas, métricas, latencia).
- **Tema claro/oscuro** con memoria (localStorage); el mapa lo recibe
  por URL (`?tema=dark`).
- **Interfaz bilingüe ES/EN** (~120 claves en `i18n.js`) con memoria;
  el mapa se sincroniza (`?lang=en`).

**Nota metodológica del mapa:** el modelo se entrenó con la red de 3
estaciones; la diferenciación por zona requiere una estación en cada zona
(trabajo futuro). Mientras tanto, las 4 zonas se evalúan con las condiciones
típicas medidas por la red — no se inventan métricas por zona.

---

## 9. Despliegue

- **Local:** `uvicorn api.main:app` (desde `backend/`).
- **Docker:** imagen con modelo embebido + healthcheck; `docker run -p
  8099:8000 clima-ml`.
- **Público (temporal):** `.\start_deploy.ps1` — contenedor + túnel
  Cloudflare. **⚠️ La URL cambia en cada sesión y solo vive mientras
  el PC esté encendido.**
- **Cloud (URL fija 24/7 — recomendado para la defensa):** `render.yaml`
  (botón de un clic en el readme), `fly.toml`, `Procfile`, `Dockerfile`,
  `runtime.txt`. Requiere login del autor en la plataforma elegida.
- **CI/CD:** GitHub Actions — tests en cada push + imagen publicada en GHCR.

> **Persistencia:** lo permanente hoy es el repositorio GitHub (código,
> modelo y datos versionados). La URL pública fija se consigue con el
> despliegue en Render (~10 min con cuenta gratuita).

---

## 10. Testing

**30/30 tests** (`pytest backend/tests/`):

- `test_api.py` (16): endpoints, esquema real y legacy, presión de altura,
  parámetro hora, validaciones 422, reproducibilidad del forecast, assets
  estáticos, y un test que **falla si alguien vuelve a hardcodear
  `localhost`** en el frontend.
- `test_data_loading.py` (14): alias de columnas, conversiones de unidades
  (kPa→hPa, °F→°C con offset), target por shift, descarte de outliers,
  preservación del orden temporal.

Los tests detectaron 4 bugs reales durante el desarrollo (offset de
Fahrenheit, orden shift/limpieza, dtype, conteos) — verificados en el
registro `ESTADO_Y_SEGUIMIENTO.md`.

---

## 11. Limitaciones

1. **Cobertura de muestreo**: 17 días en 19 meses acotan las métricas; el
   margen sobre el baseline es real pero estrecho en CV (amplio en holdout).
2. **Red de 3 estaciones** sin correspondencia 1:1 con las 4 zonas del
   estudio: la diferenciación por zona es trabajo futuro.
3. **Heurísticas auxiliares** (`rain_prob`, `sensacion`, `confidence`) no
   son salida del modelo — documentadas como tales en API e interfaz.
4. **Umbral de presión** (~751 hPa): artefacto de split de árbol con pocos
   datos.
5. **Pronóstico 7 días**: variación determinista ilustrativa, no salida del
   modelo (que predice t+1h).

---

## 12. Trabajo futuro

- Red de estaciones con muestreo continuo (una por micro-zona).
- Ingesta en vivo (MQTT → base de datos) y re-entrenamiento periódico
  automático (el pipeline ya es de 3 comandos).
- Modelo LSTM para comparar contra XGBoost con más datos.
- Validación operativa extendida (Holdout rolling).

---

## 13. Guía de reproducción

```bash
# Entorno
python -m venv .venv && .venv\Scripts\activate
pip install -r Requirements-dev.txt

# Pipeline completo de datos
python backend/data/parse_stations.py
python backend/data/prepare_real_dataset.py

# Entrenamiento (~15 min)
python backend/model/train_model.py

# Validación holdout (~15 min)
python backend/model/holdout_validation.py

# Análisis de tesis
python backend/data/eda_datos_reales.py       # figuras 01-06
python backend/model/shap_analysis.py        # figuras 07-09

# Servir
cd backend && uvicorn api.main:app --port 8000
# → http://localhost:8000/

# Tests
cd backend && pytest tests/ -v
```

---

## 14. Estructura del repositorio

```
clima_ml_project/
├── DOCUMENTACION.md           ← este documento (técnico)
├── ESTADO_Y_SEGUIMIENTO.md    ← registro de trabajo (bugs, sesiones)
├── readme.md                  ← guía operativa + despliegue
├── backend/
│   ├── api/main.py            ← FastAPI (8 rutas)
│   ├── model/{train_model,holdout_validation,shap_analysis}.py
│   ├── model/clima_model.joblib
│   ├── data/{parse_stations,prepare_real_dataset,eda_datos_reales}.py
│   ├── data/estacion*.{sql,csv}   ← dumps crudos (evidencia)
│   └── tests/ (30 tests)
├── frontend/                  ← app (index + js + css) y mapa (/mapa)
├── docs/figuras/              ← 9 figuras de tesis (EDA + SHAP)
├── notebooks/EDA_datos_reales.ipynb
└── configs de despliegue (Dockerfile, render.yaml, fly.toml, Procfile)
```
