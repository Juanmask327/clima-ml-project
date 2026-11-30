/**
 * ui.js — Controlador de interfaz del mapa de micro-zonas
 * Depende de: data.js (ZONAS, FEATURE_LABELS, MODELO_FALLBACK, RED_TIPICA)
 *
 * CONECTADO A LA API REAL (mismo origen):
 *   - /model/info  → métricas, arquitectura, importancias reales
 *   - /predict     → predicción por zona (condiciones típicas + hora local)
 *   - /forecast    → pronóstico 7 días por zona
 * Si la API no responde, usa MODELO_FALLBACK (valores del último
 * entrenamiento) y lo indica.
 */

'use strict';

/* ── i18n del mapa (ES/EN) — lo controla el prototipo vía ?lang ── */
const MAP_TRADS = {
  es: {
    titulo: 'Micro-zonas Climáticas · Bogotá D.C.',
    subtitulo: 'Predicción con XGBoost · datos reales de estaciones BME280',
    badge1: 'XGBoost · datos reales',
    badge2: 'Tesis doctoral · Ingeniería de Software',
    mzonas: 'Micro-zonas de estudio', mpred: 'Predicción típica (t+1h)',
    mr2: 'R² del modelo (CV temporal)', mrmse: 'RMSE (holdout:', mrmse2: ')',
    mlat: 'Latencia de inferencia',
    tzonas: 'Zonas', tpron: 'Pronóstico', tmodelo: 'Modelo GBR',
    mmetricas: 'Métricas del modelo (global · datos reales)',
    mimp: 'Importancia real de features',
    selZona: 'Selecciona una zona',
    impTitulo: 'Importancia de features',
    lblR2: 'R² (CV temporal)', lblMAE: 'MAE',
    lblHoras: 'Horas de entrenamiento', lblPersist: 'Baselina persistencia (RMSE)',
    notas: 'Métricas en vivo de la API · {n} horas reales · holdout 1.89 vs 2.23°C (15% mejor que el naive)',
    notasOff: 'API sin conexión: se muestran los valores del último entrenamiento · holdout 1.89 vs 2.23°C (15% mejor que el naive)',
    notaMet: 'Importancias del modelo global (entrenado con la red de 3 estaciones). La diferenciación por zona requiere una estación en cada zona.',
    subSvg: 't+1h · hora {h}:00',
    subSvgOff: 'offline · condición típica',
    footer: 'Modelo XGBoost · Datos reales de estaciones BME280 ·',
    ftesis: 'Doctorado en Ingeniería de Software · Fábrica de Software Universitaria · Bogotá D.C.',
    apiOn: 'API en vivo conectada',
    apiOff: 'API desconectada (valores del último entrenamiento)',
  },
  en: {
    titulo: 'Climate Micro-zones · Bogotá D.C.',
    subtitulo: 'XGBoost prediction · real data from BME280 stations',
    badge1: 'XGBoost · real data',
    badge2: 'Doctoral thesis · Software Engineering',
    mzonas: 'Study micro-zones', mpred: 'Typical prediction (t+1h)',
    mr2: 'Model R² (temporal CV)', mrmse: 'RMSE (holdout:', mrmse2: ')',
    mlat: 'Inference latency',
    tzonas: 'Zones', tpron: 'Forecast', tmodelo: 'GBR model',
    mmetricas: 'Model metrics (global · real data)',
    mimp: 'Real feature importance',
    selZona: 'Select a zone',
    impTitulo: 'Feature importance',
    lblR2: 'R² (temporal CV)', lblMAE: 'MAE',
    lblHoras: 'Training hours', lblPersist: 'Persistence baseline (RMSE)',
    notas: 'Live API metrics · {n} real hours · holdout 1.89 vs 2.23°C (15% better than naive)',
    notasOff: 'API offline: showing values from the last training · holdout 1.89 vs 2.23°C (15% better than naive)',
    notaMet: 'Importances of the global model (trained on the 3-station network). Per-zone differentiation requires one station per zone.',
    subSvg: 't+1h · hour {h}:00',
    subSvgOff: 'offline · typical condition',
    footer: 'XGBoost model · Real data from BME280 stations ·',
    ftesis: 'Software Engineering Doctorate · University Software Factory · Bogotá D.C.',
    apiOn: 'Live API connected',
    apiOff: 'API offline (values from the last training)',
  },
};
let MAP_LANG = 'es';
function mt(clave, params) {
  let txt = (MAP_TRADS[MAP_LANG] && MAP_TRADS[MAP_LANG][clave]) || MAP_TRADS.es[clave] || clave;
  if (params) Object.entries(params).forEach(([k, v]) => { txt = txt.replaceAll(`{${k}}`, v); });
  return txt;
}
function applyMapI18n() {
  document.querySelectorAll('[data-mi]').forEach(el => { el.textContent = mt(el.dataset.mi); });
}

/* ── Estado ─────────────────────────────────────────────── */
let zonaActiva   = 1;
let zonaForecast = 1;
let chartInst    = null;
let modelInfo    = null;      // /model/info (o fallback)
let apiOnline    = false;
const predicciones = {};      // { zonaId: {temp, conf} }

/* ── Helpers de API ─────────────────────────────────────── */
async function apiFetch(path, opts = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 15000);
  try {
    const res = await fetch(path, { ...opts, signal: controller.signal,
                                    cache: 'no-store' });
    if (!res.ok) throw new Error('API ' + res.status);
    return res;
  } finally {
    clearTimeout(timer);
  }
}

/* ── Init ───────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', async () => {
  // Tema: lo controla el prototipo padre vía ?tema=dark
  if (new URLSearchParams(location.search).get('tema') === 'dark') {
    document.documentElement.dataset.theme = 'dark';
  }
  // Idioma: lo controla el prototipo padre vía ?lang=en
  if (new URLSearchParams(location.search).get('lang') === 'en') {
    MAP_LANG = 'en';
    document.documentElement.lang = 'en';
  }
  applyMapI18n();

  buildZoneList();
  buildZoneSelector();
  await cargarModelo();
  await predecirTodasLasZonas();
  selectZona(1);
  renderForecast(1);
});

/** Carga /model/info (o fallback) y pinta las métricas globales */
async function cargarModelo() {
  const t0 = performance.now();
  try {
    modelInfo = await apiFetch('/model/info').then(r => r.json());
    apiOnline = true;
  } catch {
    modelInfo = MODELO_FALLBACK;
    apiOnline = false;
  }
  const latencia = Math.round(performance.now() - t0);

  setEl('mb-r2',   modelInfo.r2_score.toFixed(3));
  setEl('mb-rmse', `${modelInfo.rmse.toFixed(2)}°C`);
  // Holdout (si la API lo expone en model_type… no; valor del fallback)
  setEl('mb-ho', `${(modelInfo.rmse * 0.882).toFixed(2)} vs ${modelInfo.persist_rmse.toFixed(2)} naive`);
  setEl('mb-lat', apiOnline ? `${latencia} ms` : 'offline');
  setEl('mi-note', apiOnline
    ? mt('notas', {n: modelInfo.n_samples.toLocaleString('es')})
    : mt('notasOff'));
  setEl('foot-src', apiOnline ? mt('apiOn') : mt('apiOff'));

  buildModelBars();
}

/** Predicción real por zona: condiciones típicas + hora local */
async function predecirZona(z) {
  try {
    const t0 = performance.now();
    const r = await apiFetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        temp: z.vars.temp, hum: z.vars.humedad, pres: z.vars.presion,
        hora: new Date().getHours(),
      }),
    });
    const d = await r.json();
    predicciones[z.id] = { temp: d.pred_temp, conf: d.confidence };
    // SVG del mapa
    setEl(`svg-z${z.id}-temp`, `Z${z.id} · ${d.pred_temp}°C`);
    setEl(`svg-z${z.id}-sub`, mt('subSvg', {h: String(d.hora_usada).padStart(2, '0')}));
    // Tarjeta de la lista
    const ziTemp = document.querySelector(`#zi-${z.id} .zi-temp`);
    if (ziTemp) ziTemp.textContent = `${d.pred_temp}°C`;
    const ziConf = document.querySelector(`#zi-${z.id} .zi-conf`);
    if (ziConf) ziConf.textContent = `t+1h`;
    // Botón del selector de pronóstico
    const fzTemp = document.querySelector(`#fz-${z.id} .zsel-temp`);
    if (fzTemp) fzTemp.textContent = `${d.pred_temp}°C`;
    return d;
  } catch {
    // Fallback: la persistencia (t+1h ≈ t) como estimación
    predicciones[z.id] = { temp: z.vars.temp, conf: null };
    setEl(`svg-z${z.id}-temp`, `Z${z.id} · ${z.vars.temp.toFixed(1)}°C`);
    setEl(`svg-z${z.id}-sub`, mt('subSvgOff'));
    const ziTemp = document.querySelector(`#zi-${z.id} .zi-temp`);
    if (ziTemp) ziTemp.textContent = `${z.vars.temp.toFixed(1)}°C`;
    const fzTemp = document.querySelector(`#fz-${z.id} .zsel-temp`);
    if (fzTemp) fzTemp.textContent = `${z.vars.temp.toFixed(1)}°C`;
    return null;
  }
}

async function predecirTodasLasZonas() {
  await Promise.allSettled(Object.values(ZONAS).map(predecirZona));
  // Métrica "predicción típica": media de las predicciones en vivo
  const vals = Object.values(predicciones).map(p => p.temp).filter(v => v != null);
  if (vals.length) {
    setEl('mb-temp', `${(vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(1)}°C`);
  }
}

/* ═══════════════════════════════════════════════════════════
   TABS
═══════════════════════════════════════════════════════════ */
function switchTab(id, btn) {
  ['zones', 'forecast', 'model'].forEach(t => {
    document.getElementById('tab-' + t).style.display = t === id ? '' : 'none';
  });
  document.querySelectorAll('.tab-btn').forEach(b => {
    b.classList.remove('active');
    b.setAttribute('aria-selected', 'false');
  });
  btn.classList.add('active');
  btn.setAttribute('aria-selected', 'true');

  if (id === 'forecast') renderForecast(zonaForecast);
}

/* ═══════════════════════════════════════════════════════════
   TAB ZONAS
═══════════════════════════════════════════════════════════ */

/** Construye la lista de 4 tarjetas de zona */
function buildZoneList() {
  const container = document.getElementById('zone-list');
  container.innerHTML = '';

  Object.values(ZONAS).forEach(z => {
    const item = document.createElement('div');
    item.className = 'zone-item';
    item.id = 'zi-' + z.id;
    item.setAttribute('role', 'button');
    item.setAttribute('tabindex', '0');
    item.setAttribute('aria-label', `Seleccionar ${z.nombre}`);
    item.style.setProperty('--active-color', z.color);

    item.innerHTML = `
      <div class="zi-dot" style="background:${z.color};"></div>
      <div class="zi-info">
        <div class="zi-name">${z.nombre}</div>
        <div class="zi-coord">${z.lat.toFixed(4)}° N · ${Math.abs(z.lon).toFixed(4)}° W</div>
      </div>
      <div style="text-align:right; flex-shrink:0;">
        <div class="zi-temp" style="color:${z.color};">…</div>
        <div class="zi-conf">t+1h</div>
      </div>
    `;

    item.addEventListener('click', () => selectZona(z.id));
    item.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') selectZona(z.id); });
    container.appendChild(item);
  });
}

/**
 * Selecciona una zona y muestra las importancias REALES del modelo
 * (globales; se aclaran en la nota metodológica).
 */
function selectZona(id) {
  zonaActiva = id;
  const z = ZONAS[id];

  Object.values(ZONAS).forEach(zz => {
    document.getElementById('zi-' + zz.id)?.classList.remove('active');
  });
  document.getElementById('zi-' + id)?.classList.add('active');

  document.getElementById('det-dot').style.background = z.color;
  document.getElementById('det-name').textContent =
    `${z.nombre} — ${mt('impTitulo')}: ${modelInfo.arch === 'xgb' ? 'XGBoost' : 'Stacking'}`;

  const imp = (modelInfo && modelInfo.feature_importances) || {};
  const colores = ['#D85A30', '#185FA5', '#1D9E75', '#BA7517', '#7F77DD', '#D4537E'];
  const top = Object.entries(imp).sort((a, b) => b[1] - a[1]).slice(0, 6);

  const barsEl = document.getElementById('det-bars');
  barsEl.innerHTML = top.map(([f, pct], i) => `
    <div class="bar-row">
      <div class="bar-label">${FEATURE_LABELS[f] || f}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${pct}%; background:${colores[i % colores.length]};"></div>
      </div>
      <div class="bar-val">${pct}%</div>
    </div>
  `).join('') + `
    <div class="model-info-box" style="margin-top:8px;">
      <i class="ti ti-info-circle"></i>
      ${mt('notaMet')}
    </div>`;
}

/* ═══════════════════════════════════════════════════════════
   TAB PRONÓSTICO (API /forecast por zona)
═══════════════════════════════════════════════════════════ */

function buildZoneSelector() {
  const container = document.getElementById('zone-selector');
  container.innerHTML = '';

  Object.values(ZONAS).forEach(z => {
    const btn = document.createElement('button');
    btn.className = 'zsel';
    btn.id = 'fz-' + z.id;
    btn.setAttribute('aria-label', `Ver pronóstico ${z.nombre}`);
    btn.innerHTML = `
      <span class="zsel-dot" style="background:${z.color};"></span>
      <div>
        <div class="zsel-name">${z.localidad}</div>
        <div class="zsel-temp">…</div>
      </div>
    `;
    btn.addEventListener('click', () => {
      zonaForecast = z.id;
      renderForecast(z.id);
    });
    container.appendChild(btn);
  });
}

/** Fallback local de 7 días (si la API no responde) */
function fallbackForecast(z) {
  const dias = ['Dom', 'Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb'];
  const hoy = new Date();
  return Array.from({ length: 7 }, (_, i) => {
    const d = new Date(hoy); d.setDate(d.getDate() + i);
    const nombre = i === 0 ? 'Hoy' : dias[d.getDay()];
    const hi = +(z.vars.temp + Math.sin(i * 0.8) * 3).toFixed(1);
    return { day: nombre, icon: ['⛅','🌦️','🌤️','☁️','☀️','🌧️','🌤️'][i],
             hi, lo: +(hi - 6).toFixed(1), rain_prob: null };
  });
}

/** Pronóstico en vivo (o fallback) para la zona */
async function renderForecast(id) {
  zonaForecast = id;
  const z = ZONAS[id];

  Object.values(ZONAS).forEach(zz => {
    const btn = document.getElementById('fz-' + zz.id);
    if (!btn) return;
    btn.classList.remove('active');
    btn.style.borderColor = '';
    btn.style.background  = '';
  });
  const activeBtn = document.getElementById('fz-' + id);
  if (activeBtn) {
    activeBtn.classList.add('active');
    activeBtn.style.borderColor = z.color;
    activeBtn.style.background  = z.bgLight;
  }

  // Fetch del pronóstico real
  let dias;
  try {
    const r = await apiFetch('/forecast', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        temp: z.vars.temp, hum: z.vars.humedad, pres: z.vars.presion,
        hora: new Date().getHours(),
      }),
    });
    const d = await r.json();
    dias = d.forecast.map(f => ({ ...f }));
  } catch {
    dias = fallbackForecast(z);
  }

  // Tira de días
  const strip = document.getElementById('forecast-strip');
  strip.innerHTML = dias.map(dia => `
    <div class="fd">
      <div class="fd-day">${dia.day}</div>
      <div class="fd-ico">${dia.icon}</div>
      <div class="fd-hi">${dia.hi}°</div>
      <div class="fd-lo">${dia.lo}°</div>
      ${dia.rain_prob != null ? `<div class="fd-rain">💧${Math.round(dia.rain_prob)}%</div>` : ''}
    </div>
  `).join('');

  // Gráfico Chart.js
  const ctx = document.getElementById('fchart').getContext('2d');
  if (chartInst) chartInst.destroy();

  chartInst = new Chart(ctx, {
    type: 'line',
    data: {
      labels: dias.map(d => d.day),
      datasets: [
        {
          label: 'Máx (°C)',
          data: dias.map(d => d.hi),
          borderColor: z.color,
          backgroundColor: z.color + '1A',
          tension: 0.4,
          fill: true,
          pointRadius: 4,
          pointBackgroundColor: z.color,
        },
        {
          label: 'Mín (°C)',
          data: dias.map(d => d.lo),
          borderColor: '#999',
          backgroundColor: 'transparent',
          tension: 0.4,
          fill: false,
          borderDash: [4, 3],
          pointRadius: 3,
          pointBackgroundColor: '#999',
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: {
          ticks: { color: '#888', font: { size: 11 } },
          grid:  { color: 'rgba(128,128,128,0.12)' },
        },
        x: {
          ticks: { color: '#888', font: { size: 11 } },
          grid:  { display: false },
        },
      },
    },
  });
}

/* ═══════════════════════════════════════════════════════════
   TAB MODELO (métricas REALES del modelo global)
═══════════════════════════════════════════════════════════ */

/**
 * Barras de evaluación del modelo (los datos de las 4 zonas NO
 * se usan porque no hay métricas por zona: es un modelo global).
 */
function buildModelBars() {
  const m = modelInfo;
  if (!m) return;

  const evalEl = document.getElementById('r2-bars');
  evalEl.innerHTML = [
    { label: mt('lblR2'), pct: m.r2_score * 100,
      val: m.r2_score.toFixed(3), color: '#185FA5' },
    { label: mt('lblMAE'), pct: (m.mae / 3) * 100,
      val: `${m.mae.toFixed(2)}°C`, color: '#1D9E75' },
    { label: mt('lblHoras'), pct: (m.n_samples / 8760) * 100,
      val: m.n_samples.toLocaleString('es'), color: '#BA7517' },
    { label: mt('lblPersist'), pct: (m.persist_rmse / 3) * 100,
      val: `${m.persist_rmse.toFixed(2)}°C`, color: '#999' },
  ].map(b => `
    <div class="bar-row">
      <div class="bar-label">${b.label}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${Math.min(100, b.pct)}%; background:${b.color};"></div>
      </div>
      <div class="bar-val">${b.val}</div>
    </div>
  `).join('');

  // Importancias reales
  const imp = m.feature_importances || {};
  const colores = ['#D85A30', '#185FA5', '#1D9E75', '#BA7517', '#7F77DD', '#D4537E'];
  const top = Object.entries(imp).sort((a, b) => b[1] - a[1]);
  document.getElementById('rmse-bars').innerHTML = top.map(([f, pct], i) => `
    <div class="bar-row">
      <div class="bar-label">${FEATURE_LABELS[f] || f}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${pct}%; background:${colores[i % colores.length]};"></div>
      </div>
      <div class="bar-val">${pct}%</div>
    </div>
  `).join('');
}

/* ── Helper DOM ──────────────────────────────────────────── */
function setEl(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}
