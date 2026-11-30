/**
 * ============================================================
 * PREDICCIÓN CLIMÁTICA ML · i18n (ES/EN)
 * ============================================================
 * Traducciones de la interfaz + preferencia persistente.
 *
 * Uso:
 *   t('clave')                       → texto en el idioma activo
 *   applyI18n()                      → aplica todos los [data-i18n]
 *   initI18n()                       → lee localStorage/navegador
 *   toggleLang()                     → botón ES/EN (onclick)
 *
 * El idioma del MAPA (iframe) se pasa por URL (?lang=en) igual
 * que el tema (?tema=dark).
 */

'use strict';

const TRADS = {
  // ════════════════════════════════════════════════════════
  //  ESPAÑOL (base)
  // ════════════════════════════════════════════════════════
  es: {
    // ── Header ────────────────────────────────────────────
    'titulo':            'Predicción Climática por Micro-zona',
    'subtitulo':         'Modelo de Machine Learning · Stacking Ensemble (XGBoost + RF + Ridge)',
    'badge_modelo':      'Entrenado con datos reales de estaciones BME280',
    'api_checking':      '● Comprobando API…',
    'api_ok':            '● Modelo ML en vivo (API conectada)',
    'api_degraded':      '● API sin modelo cargado',
    'api_off':           '○ Modo local simulado (API desconectada)',

    // ── Panel de diagnóstico ───────────────────────────────
    'ap_titulo':         'Diagnóstico de la API',
    'ap_cerrar':         'Cerrar',
    'ap_servidor':       'Servidor',
    'ap_estado':         'Estado',
    'ap_modelo':         'Modelo',
    'ap_entrenado':      'Entrenado con',
    'ap_muestras':      'Muestras',
    'ap_metricas':       'R² / RMSE',
    'ap_latencia':       'Latencia',
    'ap_revisar':        'Volver a comprobar',
    'ap_enlinea':        '✓ En línea',
    'ap_sinmodelo':      '⚠ Sin modelo',
    'ap_sConexion':      '✗ Sin conexión',
    'ap_sinResp':        'sin respuesta',
    'ap_datos_reales':   'Datos reales de estaciones BME280',
    'ap_datos_sint':     'Datos sintéticos',
    'ap_horas':          'horas',

    // ── Tabs ───────────────────────────────────────────────
    'tab_predict':       'Predicción',
    'tab_forecast':      'Pronóstico 7 días',
    'tab_model':         'Métricas del modelo',
    'tab_mapa':          'Mapa de zonas',
    'tab_prototipo':     'El prototipo',

    // ── Predicción ─────────────────────────────────────────
    'st_variables':     'Variables de entrada (features)',
    'lbl_temp':          'Temperatura actual (°C)',
    'lbl_hum':           'Humedad relativa (%)',
    'lbl_pres':          'Presión atm. (hPa)',
    'info_bme':          'Modelo entrenado con <strong>datos reales</strong> de estaciones BME280 (temperatura, humedad y presión atmosférica). La hora del día también se usa como variable: la predicción es para la <strong>siguiente hora</strong>.',
    'st_importancia':    'Importancia de las características (real · XGBoost + RF)',
    'btn_predecir':      'Ejecutar predicción (modelo real)',
    'lbl_confianza':     'Confianza del modelo',
    'lbl_rmse_est':      'RMSE estimado:',
    'ri_lluvia':         'Prob. lluvia',
    'ri_sensacion':      'Sensación térmica',
    'ri_hora':           'Hora usada (modelo)',
    'res_prediccion_h':  'hora',
    'src_api':           'Predicción del modelo ML entrenado con datos reales de estaciones',
    'src_local':         'Simulación local — inicia la API para usar el modelo real',
    'res_predTemp':      '{v}°C predicho',
    'res_rmse':          '±{v}°C',

    // ── Pronóstico ─────────────────────────────────────────
    'st_forecast':       'Pronóstico 7 días · micro-zona',
    'st_tendencia':      'Temperatura (°C) — tendencia predicha',
    'lg_max':            'Temp. máx.',
    'lg_min':            'Temp. mín.',
    'chart_max':         'Temp máx (°C)',
    'chart_min':         'Temp mín (°C)',

    // ── Métricas del modelo ────────────────────────────────
    'st_arquitectura':   'Arquitectura del modelo',
    'arch_nombre':       'XGBoost (Gradient Boosting)',
    'arch_desc':         'XGBoost captura relaciones no lineales entre las variables del sensor (temperatura, humedad, presión) y el ciclo horario del día. La arquitectura se eligió por validación cruzada temporal comparando contra un stacking ensemble (XGB + RF + Ridge) y el baseline naive de persistencia: con 381 horas de datos reales, XGBoost solo obtuvo el menor RMSE.',
    'st_metricas_cv':    'Métricas de evaluación (validación cruzada temporal 5-fold)',
    'ms_fuente':         'Métricas reales de validación cruzada (TimeSeriesSplit 5 folds)',
    'ms_fuente_off':     'Valores de referencia (API desconectada)',
    'mc_r2':             'R² Score',
    'mc_rmse':           'RMSE',
    'mc_mae':            'MAE',
    'mc_muestras':       'Horas de entrenamiento',
    'mc_features':       'Features usadas',
    'mc_persist':        'Baseline persistencia',
    'st_hiper':          'Hiperparámetros óptimos (XGBoost · Optuna 50 trials)',
    'hp_fuente':         'Valores óptimos encontrados por Optuna (50 trials)',
    'hp_nest':           'n_estimators',
    'info_modelo':       'Arquitectura elegida automáticamente por validación cruzada temporal: XGBoost solo superó tanto al baseline de persistencia como al stacking (XGB + RF + Ridge), que sobreajusta con 381 horas de datos. Datos normalizados con StandardScaler, hiperparámetros por Bayesian Search (Optuna), datos reales de estaciones BME280.',

    // ── Mapa ───────────────────────────────────────────────
    'st_mapa':           'Mapa geoespacial · micro-zonas de Bogotá D.C.',
    'info_mapa':         'Área de estudio de la tesis (4 micro-zonas). Las predicciones se calculan <strong>en vivo</strong> con el modelo entrenado sobre las condiciones típicas medidas por la red de estaciones BME280. También se puede abrir directo en',
    'info_mapa_link':    '/mapa/',

    // ── El prototipo ────────────────────────────────────────
    'st_que_es':         '¿Qué es este prototipo?',
    'proto_que_es':      'Un sistema de <strong>predicción de temperatura a una hora vista</strong> por micro-zona climática. Funciona con <strong>datos reales</strong> medidos por estaciones Raspberry Pi con sensor BME280 (temperatura, humedad y presión), aprende los patrones locales — sobre todo el ciclo diario — y sirve la predicción como API y aplicación web.',
    'proto_tesis':       'Es el prototipo funcional de un trabajo de tesis doctoral: todo el pipeline (ingesta → modelo → API → interfaz) es reproducible y está versionado en GitHub.',
    'st_como':           'Cómo funciona',
    'paso1_t':           '1 · Estaciones',
    'paso1_d':           'Raspberry Pi + BME280 registran cada 5 s: temperatura, humedad y presión.',
    'paso2_t':           '2 · Datos',
    'paso2_d':           '432.829 registros se agregan a 381 horas limpias y se define el objetivo: la temperatura de la siguiente hora.',
    'paso3_t':           '3 · Modelo',
    'paso3_d':           'XGBoost optimizado (Optuna) con 7 features: las 3 medidas + ciclo horario + derivadas de humedad.',
    'paso4_t':           '4 · Servicio',
    'paso4_d':           'API REST (FastAPI) + esta interfaz. El pronóstico y las métricas se sirven en vivo.',
    'info_rigor':        '<strong>Rigor metodológico:</strong> validación con series temporales (sin fuga de información), comparación honesta contra el baseline de persistencia y contra un stacking ensemble, y prueba final en 76 horas nunca vistas: RMSE 1,89 °C frente a 2,23 °C del baseline (<strong>15 % mejor</strong>).',
    'st_aplic':          'Aplicabilidad en el mundo real',
    'uso_agri_t':        'Agricultura',
    'uso_agri_d':        'Alerta temprana de <strong>heladas</strong> a una hora vista para activar riego protectivo o cubiertas en cultivos sensibles. La humedad y la caída nocturna de temperatura son señales que el modelo ya usa.',
    'uso_ciudad_t':      'Ciudades inteligentes',
    'uso_ciudad_d':      'Mapas de <strong>micro-climas urbanos</strong>: cada estación cubre su entorno inmediato (islas de calor, corredores de viento) — la escala exacta que los pronósticos regionales no resuelven.',
    'uso_salud_t':       'Salud pública',
    'uso_salud_d':       'Aviso anticipado de <strong>olas de calor locales</strong> para proteger a poblaciones vulnerables (adultos mayores, trabajo exterior) con antelación suficiente para actuar.',
    'uso_energia_t':     'Energía',
    'uso_energia_d':     'La temperatura horaria anticipa la <strong>demanda de climatización</strong> por zona — útil para edificios con gestión energética y para redes de distribución locales.',
    'uso_eventos_t':     'Eventos y obra civil',
    'uso_eventos_d':     'Decisiones operativas al aire libre: <strong>montajes, deportes, construcción</strong>. Una hora de margen basta para reprogramar tareas sensibles a la lluvia o al viento.',
    'uso_iot_t':         'IoT e ingesta continua',
    'uso_iot_d':         'El pipeline acepta <strong>nuevos datos por comando único</strong> (actualizar_datos.ps1). Con ingesta continua (MQTT/InfluxDB) el mismo esquema escala a operación 24/7.',
    'st_limit':          'Limitaciones actuales y camino a producción',
    'proto_limit1':      '<strong>Lo que limita al prototipo hoy</strong> — la cobertura de muestreo (17 días en 19 meses, 3 estaciones en altura) acota las métricas; el margen sobre el baseline es real pero estrecho; las probabilidades de lluvia son heurísticas, no salida del modelo.',
    'proto_limit2':      'Para operación real se necesita: red de estaciones con muestreo continuo, ingesta en vivo (MQTT → base de datos), re-entrenamiento periódico automático y validación operativa extendida. La arquitectura de este prototipo —pipeline reproducible, validación temporal honesta, selección de modelo por CV— está diseñada exactamente para ese escalado.',

    // ── Condiciones climáticas ──────────────────────────────
    'c_lluvia':          'Lluvia probable',
    'c_parcial':         'Parcialmente nublado con posible lluvia',
    'c_calor':           'Caluroso y seco',
    'c_frio':            'Frío · posible helada',
    'c_despejado':       'Despejado y soleado',

    // ── Etiquetas de features (importancias) ───────────────
    'f_temp_actual':     'Temperatura actual',
    'f_humedad':         'Humedad relativa',
    'f_presion':         'Presión atmosférica',
    'f_viento':          'Velocidad del viento',
    'f_nubosidad':       'Nubosidad',
    'f_indice_uv':       'Índice UV',
    'f_pressure_delta':  'Δ Presión',
    'f_hum_effect':      'Efecto humedad',
    'f_cloud_effect':    'Efecto nubosidad',
    'f_wind_chill':      'Wind chill',
    'f_heat_index':       'Índice de calor',
    'f_hour_sin':         'Ciclo diario (sin)',
    'f_hour_cos':         'Ciclo diario (cos)',

    // ── Días (fallback local del pronóstico) ───────────────
    'd_hoy': 'Hoy', 'd_lun': 'Lun', 'd_mar': 'Mar', 'd_mie': 'Mié',
    'd_jue': 'Jue', 'd_vie': 'Vie', 'd_sab': 'Sáb', 'd_dom': 'Dom',

    // ── Botones de tema/idioma ─────────────────────────────
    'btn_tema_osc':      'Cambiar a tema oscuro',
    'btn_tema_cla':      'Cambiar a tema claro',
    'btn_idioma':        'Switch to English',
  },

  // ════════════════════════════════════════════════════════
  //  ENGLISH
  // ════════════════════════════════════════════════════════
  en: {
    'titulo':            'Micro-zone Climate Prediction',
    'subtitulo':         'Machine Learning model · Stacking Ensemble (XGBoost + RF + Ridge)',
    'badge_modelo':      'Trained with real data from BME280 stations',
    'api_checking':      '● Checking API…',
    'api_ok':            '● Live ML model (API connected)',
    'api_degraded':      '● API without loaded model',
    'api_off':           '○ Local simulated mode (API offline)',

    'ap_titulo':         'API diagnostics',
    'ap_cerrar':         'Close',
    'ap_servidor':       'Server',
    'ap_estado':         'Status',
    'ap_modelo':         'Model',
    'ap_entrenado':      'Trained with',
    'ap_muestras':      'Samples',
    'ap_metricas':       'R² / RMSE',
    'ap_latencia':       'Latency',
    'ap_revisar':        'Check again',
    'ap_enlinea':        '✓ Online',
    'ap_sinmodelo':      '⚠ No model',
    'ap_sConexion':      '✗ No connection',
    'ap_sinResp':        'no response',
    'ap_datos_reales':   'Real BME280 station data',
    'ap_datos_sint':     'Synthetic data',
    'ap_horas':          'hours',

    'tab_predict':       'Prediction',
    'tab_forecast':      '7-day forecast',
    'tab_model':         'Model metrics',
    'tab_mapa':          'Zone map',
    'tab_prototipo':     'The prototype',

    'st_variables':      'Input variables (features)',
    'lbl_temp':          'Current temperature (°C)',
    'lbl_hum':           'Relative humidity (%)',
    'lbl_pres':          'Atmospheric pressure (hPa)',
    'info_bme':          'Model trained with real data from BME280 stations (temperature, humidity and atmospheric pressure). The time of day is also used as a variable: the prediction is for the next hour.',
    'st_importancia':    'Feature importance (real · XGBoost + RF)',
    'btn_predecir':      'Run prediction (real model)',
    'lbl_confianza':     'Model confidence',
    'lbl_rmse_est':      'Estimated RMSE:',
    'ri_lluvia':         'Rain probability',
    'ri_sensacion':      'Feels like',
    'ri_hora':           'Hour used (model)',
    'res_prediccion_h':  'h',
    'src_api':           'Prediction from the ML model trained with real station data',
    'src_local':         'Local simulation — start the API to use the real model',
    'res_predTemp':      '{v}°C predicted',
    'res_rmse':          '±{v}°C',

    'st_forecast':       '7-day forecast · micro-zone',
    'st_tendencia':      'Temperature (°C) — predicted trend',
    'lg_max':            'High temp',
    'lg_min':            'Low temp',
    'chart_max':         'Max temp (°C)',
    'chart_min':         'Min temp (°C)',

    'st_arquitectura':   'Model architecture',
    'arch_nombre':       'XGBoost (Gradient Boosting)',
    'arch_desc':         'XGBoost captures non-linear relationships between the sensor variables (temperature, humidity, pressure) and the daily cycle. The architecture was chosen by temporal cross-validation against a stacking ensemble (XGB + RF + Ridge) and the naive persistence baseline: with 381 hours of real data, XGBoost alone achieved the lowest RMSE.',
    'st_metricas_cv':    'Evaluation metrics (5-fold temporal cross-validation)',
    'ms_fuente':         'Real cross-validation metrics (TimeSeriesSplit 5 folds)',
    'ms_fuente_off':     'Reference values (API offline)',
    'mc_r2':             'R² Score',
    'mc_rmse':           'RMSE',
    'mc_mae':            'MAE',
    'mc_muestras':       'Training hours',
    'mc_features':       'Features used',
    'mc_persist':        'Persistence baseline',
    'st_hiper':          'Optimal hyperparameters (XGBoost · Optuna 50 trials)',
    'hp_fuente':         'Optimal values found by Optuna (50 trials)',
    'hp_nest':           'n_estimators',
    'info_modelo':       'Architecture automatically selected by temporal cross-validation: XGBoost alone beat both the persistence baseline and the stacking ensemble (XGB + RF + Ridge), which overfits with 381 hours of data. Data standardized with StandardScaler, hyperparameters via Bayesian search (Optuna), real BME280 station data.',

    'st_mapa':           'Geospatial map · Bogotá D.C. micro-zones',
    'info_mapa':         'Thesis study area (4 micro-zones). Predictions are computed live with the model trained on typical conditions measured by the BME280 station network. It can also be opened directly at',
    'info_mapa_link':    '/mapa/',

    'st_que_es':         'What is this prototype?',
    'proto_que_es':      'A next-hour temperature prediction system for climate micro-zones. It works with real data measured by Raspberry Pi stations with BME280 sensors (temperature, humidity and pressure), learns local patterns — mainly the daily cycle — and serves the prediction as an API and web app.',
    'proto_tesis':       'It is the functional prototype of a doctoral thesis: the entire pipeline (ingestion → model → API → interface) is reproducible and versioned on GitHub.',
    'st_como':           'How it works',
    'paso1_t':           '1 · Stations',
    'paso1_d':           'Raspberry Pi + BME280 record every 5 s: temperature, humidity and pressure.',
    'paso2_t':           '2 · Data',
    'paso2_d':           '432,829 records are aggregated into 381 clean hours; the target is the next hour\'s temperature.',
    'paso3_t':           '3 · Model',
    'paso3_d':           'XGBoost optimized (Optuna) with 7 features: the 3 measured + daily cycle + humidity derivatives.',
    'paso4_t':           '4 · Service',
    'paso4_d':           'REST API (FastAPI) + this interface. Forecast and metrics are served live.',
    'info_rigor':        'Methodological rigor: time-series validation (no data leakage), honest comparison against the persistence baseline and a stacking ensemble, plus a final test on 76 never-seen hours: RMSE 1.89 °C vs 2.23 °C from the baseline (15 % better).',
    'st_aplic':          'Real-world applicability',
    'uso_agri_t':        'Agriculture',
    'uso_agri_d':        'One-hour <strong>frost early warning</strong> to trigger protective irrigation or covers on sensitive crops. Humidity and the nighttime temperature drop are signals the model already uses.',
    'uso_ciudad_t':      'Smart cities',
    'uso_ciudad_d':      'Urban <strong>micro-climate maps</strong>: each station covers its immediate surroundings (heat islands, wind corridors) — the exact scale that regional forecasts cannot resolve.',
    'uso_salud_t':       'Public health',
    'uso_salud_d':       'Advance warning of <strong>local heat waves</strong> to protect vulnerable populations (elderly, outdoor workers) with enough lead time to act.',
    'uso_energia_t':     'Energy',
    'uso_energia_d':     'Hourly temperature anticipates <strong>cooling demand</strong> per zone — useful for energy-managed buildings and local distribution grids.',
    'uso_eventos_t':     'Events & civil works',
    'uso_eventos_d':     'Outdoor operational decisions: <strong>staging, sports, construction</strong>. One hour of lead time is enough to reschedule rain- or wind-sensitive tasks.',
    'uso_iot_t':         'IoT & continuous ingestion',
    'uso_iot_d':         'The pipeline takes <strong>new data with a single command</strong> (actualizar_datos.ps1). With continuous ingestion (MQTT/InfluxDB) the same design scales to 24/7 operation.',
    'st_limit':          'Current limitations and path to production',
    'proto_limit1':      '<strong>What limits the prototype today</strong> — sampling coverage (17 days over 19 months, 3 high-altitude stations) bounds the metrics; the margin over the baseline is real but narrow; rain probabilities are heuristics, not model output.',
    'proto_limit2':      'For real operation it needs: a continuous station network, live ingestion (MQTT → database), automatic periodic retraining and extended operational validation. This prototype\'s architecture — reproducible pipeline, honest temporal validation, CV-based model selection — is designed exactly for that scale-up.',

    'c_lluvia':          'Rain likely',
    'c_parcial':         'Partly cloudy, possible rain',
    'c_calor':           'Hot and dry',
    'c_frio':            'Cold · possible frost',
    'c_despejado':       'Clear and sunny',

    'f_temp_actual':     'Current temperature',
    'f_humedad':         'Relative humidity',
    'f_presion':         'Atmospheric pressure',
    'f_viento':          'Wind speed',
    'f_nubosidad':       'Cloudiness',
    'f_indice_uv':       'UV index',
    'f_pressure_delta':  'Δ Pressure',
    'f_hum_effect':      'Humidity effect',
    'f_cloud_effect':    'Cloudiness effect',
    'f_wind_chill':      'Wind chill',
    'f_heat_index':      'Heat index',
    'f_hour_sin':        'Daily cycle (sin)',
    'f_hour_cos':        'Daily cycle (cos)',

    'd_hoy': 'Today', 'd_lun': 'Mon', 'd_mar': 'Tue', 'd_mie': 'Wed',
    'd_jue': 'Thu', 'd_vie': 'Fri', 'd_sab': 'Sat', 'd_dom': 'Sun',

    'btn_tema_osc':      'Switch to dark theme',
    'btn_tema_cla':      'Switch to light theme',
    'btn_idioma':        'Cambiar a español',
  },
};

// ─── Estado del idioma ─────────────────────────────────────
let LANG = 'es';

/**
 * Texto traducido. Admite parámetros: t('res_predTemp', {v: 21.7})
 */
function t(clave, params) {
  let txt = (TRADS[LANG] && TRADS[LANG][clave]) ||
            (TRADS.es && TRADS.es[clave]) || clave;
  if (params) {
    Object.entries(params).forEach(([k, v]) => {
      txt = txt.replaceAll(`{${k}}`, v);
    });
  }
  return txt;
}

/** Aplica el idioma activo a todos los [data-i18n] del DOM. */
function applyI18n() {
  // Texto plano (mayoría de claves)
  document.querySelectorAll('[data-i18n]').forEach(el => {
    if (el.hasAttribute('data-i18n-html')) return;   // los trata el bucle de abajo
    el.textContent = t(el.dataset.i18n);
  });
  // Texto con formato (permite <strong> embebido en el diccionario)
  document.querySelectorAll('[data-i18n][data-i18n-html]').forEach(el => {
    el.innerHTML = t(el.dataset.i18n);
  });
  // Title traducible
  document.querySelectorAll('[data-i18n-title]').forEach(el => {
    el.title = t(el.dataset.i18nTitle);
  });
  // El botón de idioma muestra el idioma AL QUE se cambiará
  const btn = document.getElementById('lang-toggle');
  if (btn) {
    btn.textContent = LANG === 'es' ? 'EN' : 'ES';
    btn.title = t('btn_idioma');
  }
  // Botón de tema (title cambia con el idioma)
  const themeBtn = document.getElementById('theme-toggle');
  if (themeBtn && document.documentElement.dataset.theme) {
    themeBtn.title = document.documentElement.dataset.theme === 'dark'
      ? t('btn_tema_cla') : t('btn_tema_osc');
  }
}

/** Cambia ES <-> EN, persiste y re-renderiza lo dinámico. */
function toggleLang() {
  aplicarIdioma(LANG === 'es' ? 'en' : 'es');
}

function aplicarIdioma(lang, sincronizarMapa = true) {
  LANG = lang;
  localStorage.setItem('lang', lang);
  document.documentElement.lang = lang;
  applyI18n();
  // Textos dinámicos que dependen del idioma: se re-renderizan
  if (typeof refrescarTextosDinamicos === 'function') refrescarTextosDinamicos();
  // El mapa (iframe) recibe el idioma por URL igual que el tema
  if (sincronizarMapa && typeof sincronizarMapaConPreferencias === 'function') {
    sincronizarMapaConPreferencias();
  }
}

/** Inicial: localStorage → idioma del navegador → español. */
function initI18n() {
  const guardado = localStorage.getItem('lang');
  const nav = (navigator.language || 'es').toLowerCase().startsWith('es') ? 'es' : 'en';
  LANG = guardado || nav;
  document.documentElement.lang = LANG;
  applyI18n();
}
