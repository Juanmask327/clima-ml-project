# ============================================================
# Presentación de tesis · Predicción Climática por Micro-zonas
# ============================================================
# Genera: docs/presentacion/Presentacion_Tesis_Clima_ML.pptx
# Requiere: python-pptx (Requirements-dev)
#
# Uso (desde la raíz del proyecto):
#   python docs/presentacion/build_pptx.py
# ============================================================

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

RAIZ      = Path(__file__).resolve().parent.parent.parent
FIGURAS   = RAIZ / 'docs' / 'figuras'
SALIDA    = Path(__file__).resolve().parent / 'Presentacion_Tesis_Clima_ML.pptx'

# Paleta del proyecto
AZUL   = RGBColor(0x18, 0x5F, 0xA5)
VERDE  = RGBColor(0x0F, 0x6E, 0x56)
CORAL  = RGBColor(0xD8, 0x5A, 0x30)
AMBAR  = RGBColor(0xBA, 0x75, 0x17)
GRIS   = RGBColor(0x5F, 0x5E, 0x5A)
NEGRO  = RGBColor(0x1A, 0x1A, 0x18)
BLANCO = RGBColor(0xFF, 0xFF, 0xFF)
AZULCL = RGBColor(0xE6, 0xF1, 0xFB)

W, H = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width  = W
prs.slide_height = H
BLANK = prs.slide_layouts[6]


# ── Helpers ────────────────────────────────────────────────
def nueva():
    return prs.slides.add_slide(BLANK)

def texto(slide, x, y, w, h, contenido, size=18, color=NEGRO, bold=False,
          align=PP_ALIGN.LEFT, font='Calibri', anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = contenido
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font
    return box

def bullets(slide, x, y, w, h, items, size=17, color=NEGRO, espacio=Pt(10)):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = espacio
        prefijo, resto = (item if isinstance(item, tuple) else ('•', item))
        r1 = p.add_run(); r1.text = prefijo + ' '
        r1.font.size = Pt(size); r1.font.bold = True
        r1.font.color.rgb = AZUL
        r2 = p.add_run(); r2.text = resto
        r2.font.size = Pt(size); r2.font.color.rgb = color
    return box

def banda_titulo(slide, titulo, subtitulo=None, color=AZUL):
    shp = slide.shapes.add_shape(1, 0, 0, W, Inches(1.15))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    texto(slide, Inches(0.55), Inches(0.18), W - Inches(1.1), Inches(0.62),
          titulo, size=27, color=BLANCO, bold=True)
    if subtitulo:
        texto(slide, Inches(0.55), Inches(0.78), W - Inches(1.1), Inches(0.35),
              subtitulo, size=14, color=RGBColor(0xD9, 0xE8, 0xF6))

def imagen(slide, ruta, x, y, w=None, h=None):
    if not Path(ruta).exists():
        texto(slide, x, y, Inches(6), Inches(0.5), f'[falta {Path(ruta).name}]',
              size=12, color=CORAL)
        return None
    if w and not h:
        return slide.shapes.add_picture(str(ruta), x, y, width=w)
    if h and not w:
        return slide.shapes.add_picture(str(ruta), x, y, height=h)
    return slide.shapes.add_picture(str(ruta), x, y, w, h)

def tabla(slide, x, y, w, filas, col_w=None, header_color=AZUL, size=14):
    rows, cols = len(filas), len(filas[0])
    shp = slide.shapes.add_table(rows, cols, x, y, w, Inches(0.42 * rows)).table
    if col_w:
        total = sum(col_w)
        for i, cw in enumerate(col_w):
            shp.columns[i].width = Emu(int(w * cw / total))
    for ri, fila in enumerate(filas):
        for ci, celda in enumerate(fila):
            c = shp.cell(ri, ci)
            c.text = str(celda)
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.name = 'Calibri'
                    r.font.color.rgb = NEGRO if ri else BLANCO
                    r.font.bold = ri == 0
            c.fill.solid()
            c.fill.fore_color.rgb = header_color if ri == 0 else (
                RGBColor(0xF2, 0xF6, 0xFA) if ri % 2 else BLANCO)
    return shp

from pptx.util import Emu  # noqa: E402  (usado por tabla)


# ═══════════════════════════════════════════════════════════
# 1 · PORTADA
# ═══════════════════════════════════════════════════════════
s = nueva()
s.shapes.add_shape(1, 0, 0, W, H).fill.solid()
s.shapes[-1].fill.fore_color.rgb = AZULCL
s.shapes.add_shape(1, 0, Inches(4.6), W, H - Inches(4.6)).fill.solid()
s.shapes[-1].fill.fore_color.rgb = AZUL
texto(s, Inches(0.9), Inches(1.0), W - Inches(1.8), Inches(1.6),
      'Predicción Climática por Micro-zonas con Machine Learning',
      size=38, color=AZUL, bold=True)
texto(s, Inches(0.9), Inches(2.75), W - Inches(1.8), Inches(0.6),
      'Prototipo funcional entrenado con datos reales de estaciones BME280',
      size=20, color=GRIS)
texto(s, Inches(0.9), Inches(3.7), W - Inches(1.8), Inches(0.5),
      'R² 0.826 · Holdout: RMSE 1.89 °C (15 % mejor que el baseline naive)',
      size=16, color=VERDE, bold=True)
texto(s, Inches(0.9), Inches(5.0), W - Inches(1.8), Inches(0.5),
      'César Augusto Guerrero Mateus', size=22, color=BLANCO, bold=True)
texto(s, Inches(0.9), Inches(5.55), W - Inches(1.8), Inches(0.8),
      'Doctorado en Ingeniería de Software · Fábrica de Software '
      'Universitaria · Bogotá D.C., 2026', size=15,
      color=RGBColor(0xD9, 0xE8, 0xF6))

# ═══════════════════════════════════════════════════════════
# 2 · PROBLEMA Y MOTIVACIÓN
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'El problema: los pronósticos regionales no ven la micro-zona')
bullets(s, Inches(0.7), Inches(1.6), Inches(12), Inches(4.4), [
    ('-', 'Dos puntos de una misma ciudad a 3 km pueden diferir varios '
          'grados: islas de calor, corredores de viento, cobertura vegetal.'),
    ('-', 'Los servicios meteorológicos operan a escalas de decenas de '
          'kilómetros y con horizontes de días, no de horas para una '
          'micro-zona concreta.'),
    ('-', 'Decisiones operativas que necesitan 1 hora de margen: protección '
          'de cultivos ante helada, eventos al aire libre, obra civil, '
          'demanda energética por edificio.'),
    ('-', 'Objetivo del prototipo: predecir la temperatura de la SIGUIENTE '
          'hora en una micro-zona urbana usando solo un sensor de bajo '
          'coste (Raspberry Pi + BME280, ~USD 10).'),
], size=18)
texto(s, Inches(0.7), Inches(6.4), Inches(12), Inches(0.6),
      'Requisitos: horizonte t+1h · hardware reproducible · validación '
      'temporal honesta (sin fuga de información)', size=15, color=AZUL, bold=True)

# ═══════════════════════════════════════════════════════════
# 3 · OBJETIVOS
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'Objetivos', color=VERDE)
texto(s, Inches(0.7), Inches(1.55), Inches(12), Inches(0.9),
      'General: desarrollar un prototipo de predicción climática por '
      'micro-zona con datos reales de estaciones de bajo coste.',
      size=20, color=NEGRO, bold=True)
bullets(s, Inches(0.7), Inches(2.6), Inches(12), Inches(4), [
    ('1.', 'Integrar y depurar los datos crudos de 3 estaciones BME280 '
           '(432,823 registros, dumps MySQL).'),
    ('2.', 'Entrenar y validar un modelo ML con metodología de series '
           'temporales (TimeSeriesSplit, holdout final).'),
    ('3.', 'Comparar arquitecturas y baselines con rigor: XGBoost vs '
           'stacking vs persistencia.'),
    ('4.', 'Exponer el modelo como API REST + aplicación web con mapa '
           'geoespacial de las micro-zonas de Bogotá.'),
    ('5.', 'Explicar las predicciones (SHAP) y documentar limitaciones '
           'con honestidad científica.'),
], size=18)

# ═══════════════════════════════════════════════════════════
# 4 · ARQUITECTURA
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'Arquitectura del prototipo', 'pipeline reproducible de extremo a extremo')
pasos = [
    ('1 · Estaciones', 'Raspberry Pi + BME280\n432,823 registros cada 5 s', AZUL),
    ('2 · Pipeline de datos', 'parse → deduplica →\nagregación horaria (381 h)', VERDE),
    ('3 · Modelo', 'XGBoost + Optuna\nselección de arquitectura por CV', CORAL),
    ('4 · API + Web', 'FastAPI · 8 rutas\napp 5 pestañas + mapa', AMBAR),
]
x0, y0 = Inches(0.55), Inches(1.9)
for i, (titulo, cuerpo, color) in enumerate(pasos):
    x = x0 + Inches(3.2) * i
    box = s.shapes.add_shape(1, x, y0, Inches(2.9), Inches(2.6))
    box.fill.solid(); box.fill.fore_color.rgb = color
    texto(s, x + Inches(0.15), y0 + Inches(0.15), Inches(2.6), Inches(0.5),
          titulo, size=15, color=BLANCO, bold=True)
    texto(s, x + Inches(0.15), y0 + Inches(0.8), Inches(2.6), Inches(1.6),
          cuerpo, size=13, color=BLANCO)
    if i < 3:
        texto(s, x + Inches(2.95), y0 + Inches(1.0), Inches(0.3), Inches(0.5),
              '→', size=24, color=GRIS, bold=True)
bullets(s, Inches(0.7), Inches(5.0), Inches(12), Inches(1.6), [
    ('✓', 'Todo versionado en GitHub (evidencia reproducible) con CI/CD.'),
    ('✓', 'Contenedor Docker con el modelo embebido; despliegue cloud '
          'preparado (Render/Fly/Railway).'),
], size=16)

# ═══════════════════════════════════════════════════════════
# 5 · DATOS REALES
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'Datos reales de estaciones', 'cobertura, calidad y honestidad')
tabla(s, Inches(0.7), Inches(1.6), Inches(5.6), [
    ['Estación', 'Registros', 'Horas', 'Periodo'],
    ['rasberry_1', '191,106', '76', '2023-05 → 2024-12'],
    ['rasberry_3', '113,831', '124', '2023-05 → 2024-12'],
    ['rasberry_4', '127,892', '181', '2024-12-17 → 31'],
], col_w=[1.2, 1.1, 0.7, 1.6])
bullets(s, Inches(0.7), Inches(3.9), Inches(5.6), Inches(2.6), [
    ('•', 'Sensor BME280: temperatura, humedad, presión (NO viento/nubosidad/UV).'),
    ('•', 'Presión media ~750 hPa → Bogotá, 2.600 m.'),
    ('•', 'Deduplicación automática de exports solapados.'),
    ('•', 'Limitación documentada: 17 días de muestreo en 19 meses.'),
], size=14)
imagen(s, FIGURAS / '01_cobertura_muestreo.png', Inches(6.6), Inches(1.55), w=Inches(6.2))

# ═══════════════════════════════════════════════════════════
# 6 · CICLO DIARIO
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'El ciclo diario: la señal física que aprende el modelo',
             'media por hora del día · todas las estaciones', color=CORAL)
imagen(s, FIGURAS / '04_ciclo_diario.png', Inches(1.4), Inches(1.6), w=Inches(7.6))
bullets(s, Inches(9.3), Inches(1.9), Inches(3.6), Inches(4.5), [
    ('•', 'Pico térmico ~14:00, humedad en fase inversa.'),
    ('•', 'Justifica los features hour_sin / hour_cos (sin discontinuidad 23→0).'),
    ('•', 'La predicción a las 22:00 con 18 °C da 17.3 °C: enfriamiento nocturno, físicamente coherente.'),
], size=15)

# ═══════════════════════════════════════════════════════════
# 7 · METODOLOGÍA ML
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'Metodología de modelado', color=VERDE)
texto(s, Inches(0.7), Inches(1.5), Inches(5.8), Inches(0.4),
      'Features (7)', size=19, color=VERDE, bold=True)
bullets(s, Inches(0.7), Inches(2.0), Inches(5.8), Inches(2.4), [
    ('•', 'temp_actual, humedad, presion (medidas)'),
    ('•', 'hour_sin, hour_cos (ciclo diario codificado)'),
    ('•', 'hum_effect, heat_index (derivadas de humedad)'),
], size=16)
texto(s, Inches(0.7), Inches(4.0), Inches(5.8), Inches(0.4),
      'Hiperparámetros (Optuna, 50 trials)', size=19, color=VERDE, bold=True)
bullets(s, Inches(0.7), Inches(4.5), Inches(5.8), Inches(2.2), [
    ('•', 'n_estimators=459 · max_depth=4 · learning_rate=0.0137'),
    ('•', 'subsample=0.80 · colsample=0.69 · L1=0.465 · L2=1.473'),
    ('•', 'Búsqueda bayesiana con TimeSeriesSplit (semilla fija, reproducible)'),
], size=16)
texto(s, Inches(7.0), Inches(1.5), Inches(5.8), Inches(0.4),
      'Rigor metodológico', size=19, color=CORAL, bold=True)
bullets(s, Inches(7.0), Inches(2.0), Inches(5.8), Inches(4.6), [
    ('1.', 'TimeSeriesSplit sin shuffle — K-Fold introduciría fuga '
           'temporal (entrenar con el futuro).'),
    ('2.', 'Selección AUTOMÁTICA de arquitectura por CV: XGBoost solo vs '
           'stacking (XGB+RF+Ridge) — gana la de menor RMSE.'),
    ('3.', 'Baseline obligatorio: persistencia (t+1h = t). Un modelo que '
           'no la supere no se justifica.'),
    ('4.', 'Holdout final: 76 horas nunca vistas, tampoco usadas para '
           'Optuna ni para elegir arquitectura.'),
], size=16)

# ═══════════════════════════════════════════════════════════
# 8 · RESULTADOS CV
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'Resultados · validación cruzada temporal (5 folds)')
tabla(s, Inches(0.9), Inches(1.8), Inches(11.5), [
    ['Arquitectura', 'RMSE (°C)', 'R²', 'Veredicto'],
    ['XGBoost (elegido para despliegue)', '2.147 ± 0.987', '0.826', '✓ mejor CV'],
    ['Stacking (XGB + RF + Ridge)', '2.622 ± 1.835', '0.715', 'sobreajusta con 381 h'],
    ['Persistencia (t+1h = t) · baseline', '2.154', '—', 'requisito mínimo'],
], col_w=[3.4, 1.6, 0.8, 2.2], size=15)
bullets(s, Inches(0.9), Inches(4.4), Inches(11.5), Inches(2.2), [
    ('→', 'Con 381 horas, el Random Forest del stacking sobreajusta: '
          'la selección automática por CV prefiere XGBoost solo.'),
    ('→', 'Importancias reales: heat_index 40.1 % · temp_actual 33.6 % · '
          'humedad 11.0 % · presión 4.3 % · ciclo diario 6.2 %.'),
    ('→', 'El margen sobre el baseline en CV es estrecho porque los folds '
          'saltan meses entre rachas de muestreo — el holdout lo aclara.'),
], size=17)

# ═══════════════════════════════════════════════════════════
# 9 · HOLDOUT (el número estrella)
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'Validación final: 76 horas nunca vistas (29–31 dic 2024)',
             'el holdout no se usó ni para entrenar, ni para Optuna, ni para '
             'elegir arquitectura', color=CORAL)
tabla(s, Inches(1.2), Inches(2.1), Inches(10.9), [
    ['Modelo sobre HOLDOUT', 'RMSE (°C)', 'MAE (°C)', 'R²'],
    ['Modelo (stacking, elegido por CV en TRAIN)', '1.892', '0.960', '0.836'],
    ['Persistencia (t+1h = t)', '2.232', '1.005', '0.772'],
], col_w=[4.2, 1.3, 1.3, 1.0], size=16)
texto(s, Inches(1.2), Inches(4.6), Inches(10.9), Inches(0.8),
      'El modelo supera al baseline naive por 0.34 °C  →  15 % mejor',
      size=26, color=VERDE, bold=True, align=PP_ALIGN.CENTER)
texto(s, Inches(1.2), Inches(5.6), Inches(10.9), Inches(0.9),
      'El margen REAL es mayor de lo que sugería la CV: el holdout evalúa '
      'el caso operativo (predecir la hora siguiente en un periodo contiguo). '
      'Informe reproducible: backend/model/holdout_results.json',
      size=15, color=GRIS, align=PP_ALIGN.CENTER)

# ═══════════════════════════════════════════════════════════
# 10 · SHAP
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'Explicabilidad (SHAP): por qué predice lo que predice')
imagen(s, FIGURAS / '08_shap_importancia.png', Inches(0.8), Inches(1.55), w=Inches(6.6))
bullets(s, Inches(8.0), Inches(1.9), Inches(4.8), Inches(4.6), [
    ('•', 'temp_actual y heat_index dominan la contribución — coherente '
          'con la física del problema.'),
    ('•', 'La presión pesa más por SHAP (3.ª) que por importancia de gain '
          '(4.3 %): actúa como indicador de régimen.'),
    ('•', 'Detectamos un umbral de respuesta en ~751 hPa: limitación de '
          'árboles con pocos datos, documentada para la discusión.'),
], size=16)

# ═══════════════════════════════════════════════════════════
# 11 · EL PROTOTIPO EN VIVO
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'El prototipo en vivo', 'API REST + aplicación web', color=AMBAR)
imagen(s, FIGURAS / '10_app_prototipo.jpeg', Inches(0.75), Inches(1.5),
       w=Inches(7.9))
bullets(s, Inches(9.1), Inches(1.8), Inches(3.8), Inches(4.8), [
    ('•', 'Predicción interactiva: 3 sliders del sensor + hora automática.'),
    ('•', 'Pronóstico 7 días con gráfico.'),
    ('•', 'Métricas reales en vivo (nada hardcodeado).'),
    ('•', 'Badge con diagnóstico de la API.'),
    ('•', 'Panel "El prototipo" para el comité.'),
    ('•', '30/30 tests · Docker · CI/CD.'),
], size=15)

# ═══════════════════════════════════════════════════════════
# 12 · MAPA GEODESPACIAL
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'Mapa geoespacial de micro-zonas (Bogotá D.C.)',
             '4 zonas del estudio con predicciones en vivo', color=VERDE)
tabla(s, Inches(0.7), Inches(1.7), Inches(5.7), [
    ['Zona', 'Coordenadas'],
    ['Z1 · Chapinero / Chicó', '4.7375 N · 74.0515 W'],
    ['Z2 · Usaquén / Norte',    '4.7587 N · 74.0430 W'],
    ['Z3 · Santa Fe / Centro',  '4.6699 N · 74.0194 W'],
    ['Z4 · Fontibón / Occidente', '4.7160 N · 74.1089 W'],
], col_w=[2.4, 2.2], size=14)
bullets(s, Inches(0.7), Inches(4.5), Inches(5.7), Inches(2.4), [
    ('•', 'Integrado al prototipo como pestaña (y en /mapa/).'),
    ('•', 'Predicciones t+1h en vivo por zona.'),
    ('•', 'Métricas reales, sin valores inventados por zona.'),
    ('•', 'Nota metodológica en pantalla: modelo global; una estación por '
          'zona es trabajo futuro.'),
], size=14)
# Diagrama simple del mapa (no screenshot): círculos de colores
centros = [('Z1', 1.30, AZUL), ('Z2', 0.95, VERDE), ('Z3', 2.30, CORAL), ('Z4', 1.75, AMBAR)]
cx0, cy0 = Inches(6.8), Inches(2.0)
for i, (nombre, dy, color) in enumerate(centros):
    c = s.shapes.add_shape(9, cx0 + Inches(2.2 * (i % 2)), cy0 + Inches(1.55 * (i // 2)),
                           Inches(0.85), Inches(0.85))
    c.fill.solid(); c.fill.fore_color.rgb = color
    texto(s, cx0 + Inches(2.2 * (i % 2)) + Inches(0.12), cy0 + Inches(1.55 * (i // 2)) + Inches(0.22),
          Inches(0.6), Inches(0.4), nombre, size=13, color=BLANCO, bold=True)
texto(s, cx0, Inches(5.15), Inches(5.4), Inches(1.2),
      'Representación esquemática de las 4 micro-zonas del área de estudio '
      '(~2.600 m s.n.m.)', size=12, color=GRIS, align=PP_ALIGN.CENTER)

# ═══════════════════════════════════════════════════════════
# 13 · APLICABILIDAD
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'Aplicabilidad en el mundo real')
casos = [
    ('🌱 Agricultura', 'Alerta temprana de helada: el modelo ya usa la caída '
                      'nocturna y la humedad.', VERDE),
    ('🏙️ Ciudades inteligentes', 'Micro-climas urbanos: la escala que los '
                                  'pronósticos regionales no resuelven.', AZUL),
    ('❤️ Salud pública', 'Aviso de calor local con 1 h de margen para '
                         'proteger poblaciones vulnerables.', CORAL),
    ('⚡ Energía', 'Anticipa la demanda de climatización por zona/edificio.', AMBAR),
    ('📅 Eventos y obra civil', 'Reprogramar tareas sensibles a lluvia/viento '
                                'con margen operativo.', RGBColor(0x53, 0x4A, 0xB7)),
    ('📡 IoT e ingesta continua', 'El pipeline ya es de 3 comandos; escala a '
                                  'MQTT/InfluxDB para operación 24/7.', GRIS),
]
x0, y0 = Inches(0.55), Inches(1.55)
for i, (titulo, cuerpo, color) in enumerate(casos):
    x = x0 + Inches(4.3) * (i % 3)
    y = y0 + Inches(2.65) * (i // 3)
    box = s.shapes.add_shape(1, x, y, Inches(4.0), Inches(2.35))
    box.fill.solid(); box.fill.fore_color.rgb = color
    texto(s, x + Inches(0.18), y + Inches(0.14), Inches(3.6), Inches(0.5),
          titulo, size=16, color=BLANCO, bold=True)
    texto(s, x + Inches(0.18), y + Inches(0.75), Inches(3.6), Inches(1.4),
          cuerpo, size=13, color=BLANCO)

# ═══════════════════════════════════════════════════════════
# 14 · LIMITACIONES Y TRABAJO FUTURO
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'Limitaciones honestas y camino a producción', color=AMBAR)
texto(s, Inches(0.7), Inches(1.55), Inches(6.0), Inches(0.4),
      'Limitaciones actuales', size=19, color=CORAL, bold=True)
bullets(s, Inches(0.7), Inches(2.05), Inches(6.0), Inches(4.4), [
    ('•', '17 días de muestreo en 19 meses acotan las métricas.'),
    ('•', 'Red de 3 estaciones sin correspondencia 1:1 con las 4 zonas.'),
    ('•', 'rain_prob/sensación/confianza son heurísticas (documentadas).'),
    ('•', 'Umbral de presión ~751 hPa (split de árbol con pocos datos).'),
    ('•', 'El pronóstico de 7 días es ilustrativo; el modelo predice t+1h.'),
], size=16)
texto(s, Inches(7.1), Inches(1.55), Inches(5.6), Inches(0.4),
      'Trabajo futuro', size=19, color=VERDE, bold=True)
bullets(s, Inches(7.1), Inches(2.05), Inches(5.6), Inches(4.4), [
    ('→', 'Una estación por micro-zona con muestreo continuo.'),
    ('→', 'Ingesta en vivo (MQTT → DB) y re-entrenamiento automático: '
          'el pipeline ya existe.'),
    ('→', 'LSTM para comparar contra XGBoost con más datos.'),
    ('→', 'Validación operativa rolling (holdout deslizante).'),
    ('→', 'Despliegue permanente en cloud (configs ya listas).'),
], size=16)

# ═══════════════════════════════════════════════════════════
# 15 · CONCLUSIONES
# ═══════════════════════════════════════════════════════════
s = nueva()
banda_titulo(s, 'Conclusiones', color=AZUL)
bullets(s, Inches(0.9), Inches(1.7), Inches(11.5), Inches(4.6), [
    ('✓', 'Se construyó un prototipo COMPLETO y funcional: ingesta → '
          'modelo → API → web → mapa, 100 % con datos reales.'),
    ('✓', 'El modelo supera el baseline de persistencia tanto en CV '
          '(2.147 < 2.154) como en holdout (1.892 vs 2.232, +15 %) — '
          'el requisito mínimo para justificarse.'),
    ('✓', 'La evaluación es honesta: validación temporal, selección por '
          'CV, holdout final y heurísticas etiquetadas como tales.'),
    ('✓', 'El sistema es reproducible: pipeline de 3 comandos, 30/30 '
          'tests, CI/CD y despliegue con un clic preparado.'),
    ('✓', 'La arquitectura está diseñada para el escalado real: una '
          'estación por zona + ingesta continua = operación 24/7.'),
], size=19)
texto(s, Inches(0.9), Inches(6.5), Inches(11.5), Inches(0.5),
      'Gracias — el prototipo está en línea y puede probarse ahora mismo',
      size=15, color=AZUL, bold=True)

# ── Guardar ────────────────────────────────────────────────
SALIDA.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(SALIDA))
print(f"✓ Presentación generada: {SALIDA}")
print(f"  Diapositivas: {len(prs.slides.__iter__.__self__._sldIdLst)}")
