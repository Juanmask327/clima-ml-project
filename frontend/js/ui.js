/**
 * ============================================================
 * PREDICCIÓN CLIMÁTICA ML · MICRO-ZONA
 * Módulo: Interfaz de Usuario (UI Controller)
 * ============================================================
 * Maneja todos los eventos del DOM, actualización de elementos
 * y construcción de gráficos. Se apoya en model.js para la
 * lógica de predicción.
 * ============================================================
 */

'use strict';

// ─── Estado global ──────────────────────────────────────────
let forecastChartInst = null;
let modelInfoLoaded   = false;   // /model/info ya cargado
let apiAvailable      = null;    // null=desconocido, true/false

// ============================================================
//  TEMA CLARO / OSCURO (botón del header)
// ============================================================
// Preferencia en localStorage; si no hay, se usa la del sistema.
// El atributo data-theme en <html> activa las variables oscuras.

function initTheme() {
  const guardada = localStorage.getItem('theme');
  const oscura   = window.matchMedia('(prefers-color-scheme: dark)').matches;
  aplicarTema(guardada || (oscura ? 'dark' : 'light'), false);
}

function aplicarTema(tema, sincronizarMapa = true) {
  document.documentElement.dataset.theme = tema;
  localStorage.setItem('theme', tema);
  const btn = document.getElementById('theme-toggle');
  if (btn) {
    btn.textContent = tema === 'dark' ? '☀️' : '🌙';
    btn.title = tema === 'dark' ? t('btn_tema_cla') : t('btn_tema_osc');
  }
  if (sincronizarMapa) sincronizarMapaConPreferencias();
}

/** Reconstruye la URL del iframe del mapa con tema e idioma activos. */
function sincronizarMapaConPreferencias() {
  const frame = document.getElementById('mapa-frame');
  if (!frame || !frame.src) return;   // solo si ya se cargó alguna vez
  const params = new URLSearchParams();
  if (document.documentElement.dataset.theme === 'dark') params.set('tema', 'dark');
  if (typeof LANG !== 'undefined' && LANG === 'en') params.set('lang', 'en');
  frame.src = '/mapa/' + (params.toString() ? '?' + params : '');
}

function toggleTheme() {
  const actual = document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
  aplicarTema(actual === 'dark' ? 'light' : 'dark');
}

// ============================================================
//  INICIALIZACIÓN
// ============================================================

document.addEventListener('DOMContentLoaded', async () => {
  initTheme();                              // tema antes de pintar nada
  if (typeof initI18n === 'function') initI18n();   // idioma (localStorage → navegador)
  // Primero se comprueba la API: si no, predict() cae al modo
  // local simulado y la UI lo indica en el badge.
  await probeApi();
  await predict();       // Predicción inicial al cargar la página
  // Métricas reales desde el arranque: llena la cuadrícula de
  // importancias de la pestaña Predicción y las tarjetas de Métricas.
  loadModelInfo().catch(err => console.error('[ModelInfo]', err));
});

/**
 * Comprueba si la API está levantada y actualiza el badge.
 */
async function probeApi() {
  try {
    const res = await apiFetch('/health');
    const d = await res.json();
    apiAvailable = !!d.model_loaded;
    setApiStatus(apiAvailable ? 'api-ok' : 'api-degraded');
  } catch (err) {
    apiAvailable = false;
    setApiStatus('api-off');
    console.warn('[API] No se pudo contactar la API:', err.message);
  }
}

/** Actualiza el badge de estado de la API en el header. */
function setApiStatus(state) {
  const el = document.getElementById('api-status');
  if (!el) return;
  el.className = 'api-status ' + state;
  el.textContent = {
    'api-ok':        t('api_ok'),
    'api-degraded':  t('api_degraded'),
    'api-off':       t('api_off')
  }[state] || '';
}

// ============================================================
//  PANEL DE DIAGNÓSTICO DE LA API (badge clicable)
// ============================================================

/**
 * Abre/cierra el panel de diagnóstico del header.
 * @param {boolean|Event} [forzar] - true abre, false cierra,
 *        sin argumento alterna.
 */
function toggleApiPanel(forzar) {
  const panel = document.getElementById('api-panel');
  if (!panel) return;
  const abrir = typeof forzar === 'boolean' ? forzar
              : panel.style.display === 'none';
  panel.style.display = abrir ? '' : 'none';
  if (abrir) loadApiDiagnostics();
}

/**
 * Carga el diagnóstico en vivo: /health + /model/info con medición
 * de latencia. Si la API no responde, lo indica claramente.
 */
async function loadApiDiagnostics() {
  const set = (id, v) => setEl(id, String(v));
  set('ap-server', window.location.origin);
  setEl('ap-estado', '…');

  const t0 = performance.now();
  let health = null, info = null;
  try {
    health = await apiFetch('/health').then(r => r.json());
  } catch (err) {
    health = null;
  }
  const latencia = Math.round(performance.now() - t0);

  if (!health) {
    setEl('ap-estado', t('ap_sConexion'));
    set('ap-modelo', '—'); set('ap-modo', '—');
    set('ap-muestras', '—'); set('ap-metricas', '—');
    set('ap-latencia', t('ap_sinResp'));
    return;
  }

  try {
    info = await apiFetch('/model/info').then(r => r.json());
  } catch { info = null; }

  const cargado = health.model_loaded;
  setEl('ap-estado', cargado ? t('ap_enlinea') : t('ap_sinmodelo'));

  if (info) {
    const esReal = info.mode === 'real';
    set('ap-modelo', info.arch === 'xgb' ? 'XGBoost' : 'Stacking');
    set('ap-modo', esReal ? t('ap_datos_reales') : t('ap_datos_sint'));
    set('ap-muestras', `${info.n_samples.toLocaleString('es')} ${t('ap_horas')}`);
    set('ap-metricas', `R² ${info.r2_score.toFixed(3)} · RMSE ${info.rmse.toFixed(2)}°C`);
  } else {
    set('ap-modelo', '—'); set('ap-modo', '—');
    set('ap-muestras', '—'); set('ap-metricas', '—');
  }
  set('ap-latencia', `${latencia} ms`);
}

// Cierra el panel al hacer clic fuera de él
document.addEventListener('click', (ev) => {
  const panel = document.getElementById('api-panel');
  if (!panel || panel.style.display === 'none') return;
  const wrap = document.querySelector('.api-status-wrap');
  if (wrap && !wrap.contains(ev.target)) {
    panel.style.display = 'none';
  }
});

// ============================================================
//  CONTROL DE TABS
// ============================================================

/**
 * Cambia la pestaña visible.
 * @param {string} tab  - ID de la pestaña ('predict' | 'forecast' | 'model')
 * @param {HTMLElement} btn - Botón que disparó el evento
 */
function switchTab(tab, btn) {
  ['predict', 'forecast', 'model', 'mapa', 'prototipo'].forEach(t => {
    const el = document.getElementById('tab-' + t);
    if (el) el.style.display = t === tab ? '' : 'none';
  });
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  // Las cargas son asíncronas: se capturan los errores para que
  // un fallo no quede como "unhandled promise rejection".
  if (tab === 'forecast') {
    buildForecast().catch(err => console.error('[Forecast]', err));
  }
  if (tab === 'model') {
    loadModelInfo().catch(err => console.error('[ModelInfo]', err));
  }
  if (tab === 'mapa') {
    // Carga diferida del mapa: el iframe solo se llena al abrir
    // la pestaña por primera vez (evita peso en la carga inicial).
    // Se le pasa el tema activo por URL (el mapa tiene su propio CSS).
    const frame = document.getElementById('mapa-frame');
    if (frame && !frame.src) {
      const oscuro = document.documentElement.dataset.theme === 'dark';
      frame.src = '/mapa/' + (oscuro ? '?tema=dark' : '');
    }
  }
}

// ============================================================
//  LECTURA DE INPUTS
// ============================================================

/**
 * Lee los valores actuales de todos los sliders.
 * @returns {Object} Variables meteorológicas
 */
function getInputs() {
  const sliders = document.querySelectorAll('input[type=range]');
  const vals = Array.from(sliders).map(s => +s.value);
  // Se leen por id (data-var) para no depender del orden en el HTML.
  const byId = {};
  sliders.forEach(s => { if (s.dataset && s.dataset.var) byId[s.dataset.var] = +s.value; });
  const pick = (name, idx, def) => {
    const v = byId[name] != null ? byId[name] : (vals[idx] != null ? vals[idx] : def);
    return Number.isFinite(v) ? v : def;
  };
  return {
    temp:  pick('temp',  0, 19),
    hum:   pick('hum',   1, 65),
    pres:  pick('pres',  2, 750),
    // Hora local del navegador: las estaciones registran en hora local
    hora:  new Date().getHours()
  };
}

/**
 * Actualiza el label de un slider en tiempo real.
 * @param {string} id   - ID del elemento span
 * @param {string} val  - Valor actual del slider
 * @param {string} unit - Unidad de medida
 */
function upd(id, val, unit) {
  document.getElementById(id).textContent = val + (unit || '');
}

// ============================================================
//  PREDICCIÓN PRINCIPAL
// ============================================================

/**
 * Ejecuta la predicción y actualiza el panel de resultados.
 * Usa la API real (fetchPrediction) cuando está disponible y
 * cae a gbModel() (simulación local) si el backend no responde.
 */
async function predict() {
  const inp = getInputs();
  let r, source;

  try {
    r = await fetchPrediction(inp);   // ← modelo ML real
    source = 'api';
    if (!apiAvailable) { apiAvailable = true; setApiStatus('api-ok'); }
  } catch (err) {
    console.warn('[API] /predict falló, se usa simulación local:', err.message);
    apiAvailable = false;
    setApiStatus('api-off');
    r = { ...gbModel(inp), source: 'local' };   // ← respaldo
    source = 'local';
  }

  // Mostrar panel de resultados
  const panel = document.getElementById('result-panel');
  panel.style.display = 'block';

  // ── Actualizar elementos del DOM ────────────────────────
  setEl('res-icon',     r.icon);
  setEl('res-temp',     t('res_predTemp', {v: r.predTemp}));
  setEl('res-desc',     r.desc);
  setEl('res-conf',     `${r.conf}%`);
  setEl('r-lluvia',     `${r.rainProb}%`);
  setEl('r-sensacion',  `${r.sensacion}°C`);
  setEl('r-hora',       `${String(r.horaUsada).padStart(2, '0')}:00`);
  setEl('res-rmse',     t('res_rmse', {v: r.rmse}));
  setEl('res-source',   source === 'api' ? t('src_api') : t('src_local'));

  // ── Barra de confianza animada ───────────────────────────
  const fill = document.getElementById('conf-fill');
  fill.style.width = '0%';
  setTimeout(() => { fill.style.width = `${r.conf}%`; }, 50);
}

// ============================================================
//  PRONÓSTICO 7 DÍAS
// ============================================================

/**
 * Construye la fila de tarjetas de pronóstico y el gráfico.
 * Usa /forecast (API, días reales) o generateForecast() como
 * respaldo local si el backend no está disponible.
 */
async function buildForecast() {
  const inp = getInputs();
  let forecast;

  try {
    forecast = await fetchForecast(inp);   // ← API real
    if (!apiAvailable) { apiAvailable = true; setApiStatus('api-ok'); }
  } catch (err) {
    console.warn('[API] /forecast falló, se usa pronóstico local:', err.message);
    apiAvailable = false;
    setApiStatus('api-off');
    forecast = generateForecast(inp);
  }

  const container = document.getElementById('forecast-row');
  container.innerHTML = '';

  const tempsHi = [], tempsLo = [];

  forecast.forEach(({ day, icon, hi, lo, rainProb }) => {
    tempsHi.push(hi);
    tempsLo.push(lo);
    const d = document.createElement('div');
    d.className = 'forecast-day';
    const rainBadge = rainProb != null
      ? `<div class="fd-rain">💧${Math.round(rainProb)}%</div>` : '';
    d.innerHTML = `
      <div class="fd-day">${day}</div>
      <div class="fd-icon">${icon}</div>
      <div class="fd-hi">${hi}°</div>
      <div class="fd-lo">${lo}°</div>
      ${rainBadge}
    `;
    container.appendChild(d);
  });

  // El canvas se mide al crear el gráfico: si la pestaña está oculta
  // (display:none) su tamaño es 0×0 y el gráfico no se ve. Se espera
  // a que el canvas tenga dimensiones reales antes de dibujarlo.
  const labels = forecast.map(f => f.day);
  whenCanvasReady(() => renderForecastChart(labels, tempsHi, tempsLo));
}

/**
 * Ejecuta el callback cuando el canvas del gráfico tiene tamaño real
 * (es decir, cuando su pestaña ya es visible y tiene layout).
 * @param {Function} fn - Función a ejecutar
 */
function whenCanvasReady(fn, attempts = 0) {
  const canvas = document.getElementById('forecastChart');
  if (!canvas) return;
  if (canvas.clientWidth > 0 && canvas.clientHeight > 0) {
    fn();
    return;
  }
  if (attempts > 40) return;          // ~2 s de reintentos
  requestAnimationFrame(() => whenCanvasReady(fn, attempts + 1));
}

// ============================================================
//  GRÁFICO DE TENDENCIA (Chart.js)
// ============================================================

/**
 * Renderiza el gráfico de líneas de temperatura con Chart.js.
 * @param {string[]} labels  - Etiquetas de días
 * @param {number[]} tempsHi - Temperaturas máximas
 * @param {number[]} tempsLo - Temperaturas mínimas
 */
function renderForecastChart(labels, tempsHi, tempsLo) {
  const canvas = document.getElementById('forecastChart');
  if (!canvas || typeof Chart === 'undefined') return;

  const ctx = canvas.getContext('2d');
  if (forecastChartInst) forecastChartInst.destroy();

  forecastChartInst = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Temp máx (°C)',
          data: tempsHi,
          borderColor: '#185FA5',
          backgroundColor: 'rgba(24,95,165,0.08)',
          tension: 0.4,
          fill: true,
          pointRadius: 4,
          pointBackgroundColor: '#185FA5'
        },
        {
          label: 'Temp mín (°C)',
          data: tempsLo,
          borderColor: '#0F6E56',
          backgroundColor: 'rgba(15,110,86,0.08)',
          tension: 0.4,
          fill: true,
          borderDash: [4, 3],
          pointRadius: 4,
          pointBackgroundColor: '#0F6E56'
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: {
          ticks: { color: '#888', font: { size: 11 } },
          grid: { color: 'rgba(128,128,128,0.15)' }
        },
        x: {
          ticks: { color: '#888', font: { size: 11 } },
          grid: { display: false }
        }
      }
    }
  });
}

// ============================================================
//  MÉTRICAS DEL MODELO (desde /model/info)
// ============================================================

// Respaldo local si la API no responde (valores reales del último entrenamiento)
const FALLBACK_MODEL_INFO = {
  r2_score: 0.8262, rmse: 2.1466, mae: 1.3949, n_samples: 381,
  feature_importances: {
    heat_index: 40.1, temp_actual: 33.6, humedad: 11.0,
    hum_effect: 4.9, presion: 4.3, hour_cos: 4.3
  },
  hyperparameters: {
    n_estimators: 459, max_depth: 4, learning_rate: 0.0137,
    subsample: 0.7967, colsample_bytree: 0.6913,
    reg_alpha: 0.4653, reg_lambda: 1.4729
  },
  persist_rmse: 2.1537,
  arch: 'xgb'
};

const FEATURE_LABELS_I18N = {
  temp_actual: 'f_temp_actual', humedad: 'f_humedad',
  presion: 'f_presion', viento: 'f_viento',
  nubosidad: 'f_nubosidad', indice_uv: 'f_indice_uv',
  pressure_delta: 'f_pressure_delta', hum_effect: 'f_hum_effect',
  cloud_effect: 'f_cloud_effect', wind_chill: 'f_wind_chill',
  heat_index: 'f_heat_index', hour_sin: 'f_hour_sin',
  hour_cos: 'f_hour_cos',
};

const HP_ROWS = [
  ['n_estimators', 'n_estimators'], ['max_depth', 'max_depth'],
  ['learning_rate', 'learning_rate'], ['subsample', 'subsample'],
  ['colsample_bytree', 'colsample_bytree'],
  ['reg_alpha', 'reg_alpha (L1)'], ['reg_lambda', 'reg_lambda (L2)']
];

/**
 * Carga métricas reales, importancia de features e hiperparámetros
 * desde /model/info. Se ejecuta una sola vez al abrir la pestaña.
 */
async function loadModelInfo() {
  if (modelInfoLoaded) return;

  let info;
  let fromApi = false;
  try {
    info = await fetchModelInfo();
    fromApi = true;
    apiAvailable = true;
    setApiStatus('api-ok');
  } catch (err) {
    console.warn('[API] /model/info falló, se usan valores de referencia:', err.message);
    apiAvailable = false;
    setApiStatus('api-off');
    info = FALLBACK_MODEL_INFO;
  }

  setEl('metrics-source', fromApi ? t('ms_fuente') : t('ms_fuente_off'));

  // ── Métricas ─────────────────────────────────────────────
  setEl('m-r2',       info.r2_score.toFixed(3));
  setEl('m-rmse',     `${info.rmse.toFixed(2)}°C`);
  setEl('m-mae',      `${info.mae.toFixed(2)}°C`);
  setEl('m-samples',  info.n_samples.toLocaleString('es'));
  setEl('m-features', (info.features || []).length);
  if (info.persist_rmse) {
    setEl('m-persist', `${info.persist_rmse.toFixed(2)}°C`);
  }

  // ── Importancia de features (top 6 reales, cualquier feature) ──
  const imp = info.feature_importances || {};
  const colors = ['#378ADD', '#1D9E75', '#D85A30', '#BA7517', '#7F77DD', '#D4537E'];
  const texts  = ['#185FA5', '#0F6E56', '#993C1D', '#854F0B', '#534AB7', '#993556'];

  const top = Object.entries(imp)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6);

  const grid = document.getElementById('importance-grid');
  if (grid && top.length) {
    grid.innerHTML = top.map(([f, v], i) => `
        <div class="feature-item">
          <div class="f-label">${t(FEATURE_LABELS_I18N[f] || f)}</div>
          <div class="f-bar-wrap">
            <div class="f-bar" style="width:${Math.min(100, v)}%;background:${colors[i % colors.length]};"></div>
          </div>
          <div class="f-pct" style="color:${texts[i % texts.length]};">${v}%</div>
        </div>`).join('');
  }

  // ── Hiperparámetros reales (Optuna) ──────────────────────
  const hp = info.hyperparameters || {};
  if (Object.keys(hp).length > 0) {
    HP_ROWS.forEach(([key, label]) => {
      const el = document.getElementById('hp-' + key);
      if (el && hp[key] != null) {
        el.previousElementSibling.textContent = label;
        // Formato limpio: los floats largos de Optuna a 4 decimales
        el.textContent = (typeof hp[key] === 'number' && !Number.isInteger(hp[key]))
          ? hp[key].toFixed(4)
          : hp[key];
      }
    });
    setEl('hp-source', t('hp_fuente'));
  }

  modelInfoLoaded = true;
}

// ============================================================
//  REFRESCO DE TEXTOS DINÁMICOS (al cambiar idioma)
// ============================================================
// i18n.js lo invoca tras un cambio de ES/EN: re-renderiza lo que
// se pintó con el idioma anterior sin repetir las peticiones.

async function refrescarTextosDinamicos() {
  // Badge de estado de la API
  const badge = document.getElementById('api-status');
  if (badge) {
    const estado = ['api-ok', 'api-degraded', 'api-off']
      .find(c => badge.className.includes(c));
    if (estado) setApiStatus(estado);
  }
  // Panel de resultados (si ya hay una predicción)
  if (document.getElementById('result-panel').style.display !== 'none') {
    await predict();
  }
  // Métricas: relanzar el render con el idioma nuevo si ya cargaron
  if (modelInfoLoaded) {
    modelInfoLoaded = false;          // permite re-render
    await loadModelInfo();
  }
  // Pronóstico: si la pestaña está visible, regenerar tarjetas/gráfico
  const tabFc = document.getElementById('tab-forecast');
  if (tabFc && tabFc.style.display !== 'none') {
    await buildForecast();
  }
}

// ============================================================
//  HELPERS DOM
// ============================================================

/** Actualiza el textContent de un elemento por su ID */
function setEl(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}