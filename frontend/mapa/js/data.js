/**
 * data.js — Micro-zonas de estudio (Bogotá D.C.) + condiciones típicas
 * medidas por la red real de estaciones BME280.
 *
 * HONESTIDAD CIENTÍFICA:
 *  - Las coordenadas de las zonas son reales (área de estudio de la tesis).
 *  - Las "condiciones típicas" provienen de la media del dataset real
 *    (381 horas, 3 estaciones). La red actual no distingue zonas: se
 *    necesita una estación por zona (trabajo futuro).
 *  - NO hay métricas por zona: el modelo tiene UN solo juego de
 *    métricas, servidas en vivo por /model/info.
 *  - Las predicciones se calculan en vivo contra la API real
 *    (modelo XGBoost entrenado con los datos de las estaciones).
 */

// Media del dataset real horario (381 horas, 3 estaciones BME280)
const RED_TIPICA = { temp: 19.33, humedad: 68.78, presion: 751.67 };

const ZONAS = {
  1: {
    id: 1,
    nombre: 'Z1 · Chapinero / Chicó',
    localidad: 'Chapinero',
    lat: 4.737534532507731,
    lon: -74.05154536779524,
    color: '#185FA5',
    bgLight: '#E6F1FB',
    textColor: '#0C447C',
    // Condición típica de la red (ver nota de honestidad arriba)
    vars: { ...RED_TIPICA },
  },
  2: {
    id: 2,
    nombre: 'Z2 · Usaquén / Norte',
    localidad: 'Usaquén',
    lat: 4.758703906990759,
    lon: -74.04296677037878,
    color: '#1D9E75',
    bgLight: '#E1F5EE',
    textColor: '#085041',
    vars: { ...RED_TIPICA },
  },
  3: {
    id: 3,
    nombre: 'Z3 · Santa Fe / Centro',
    localidad: 'Santa Fe',
    lat: 4.669896373290683,
    lon: -74.01944994947648,
    color: '#D85A30',
    bgLight: '#FAECE7',
    textColor: '#712B13',
    vars: { ...RED_TIPICA },
  },
  4: {
    id: 4,
    nombre: 'Z4 · Fontibón / Occidente',
    localidad: 'Fontibón',
    lat: 4.716041112144863,
    lon: -74.10891408353933,
    color: '#BA7517',
    bgLight: '#FAEEDA',
    textColor: '#633806',
    vars: { ...RED_TIPICA },
  },
};

// Nombres legibles de las features del modelo real (para barras)
const FEATURE_LABELS = {
  heat_index: 'Índice de calor',
  temp_actual: 'Temperatura actual',
  humedad: 'Humedad relativa',
  hum_effect: 'Efecto humedad',
  presion: 'Presión atmosférica',
  hour_cos: 'Ciclo diario (cos)',
  hour_sin: 'Ciclo diario (sin)',
};

// Respaldo (offline) con las métricas reales del último entrenamiento
const MODELO_FALLBACK = {
  arch: 'xgb',
  r2_score: 0.8262, rmse: 2.1466, mae: 1.3949, n_samples: 381,
  persist_rmse: 2.1537,
  feature_importances: {
    heat_index: 40.1, temp_actual: 33.6, humedad: 11.0,
    hum_effect: 4.9, presion: 4.3, hour_cos: 4.3, hour_sin: 1.9,
  },
  hyperparameters: {
    n_estimators: 459, max_depth: 4, learning_rate: 0.0137,
    subsample: 0.7967, colsample_bytree: 0.6913,
    reg_alpha: 0.4653, reg_lambda: 1.4729,
  },
};
