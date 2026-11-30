# ============================================================
# PREDICCIÓN CLIMÁTICA ML · Actualización con nuevos datos
# ============================================================
# Incorpora NUEVOS datos capturados por las estaciones:
#
#   1. Copia los dumps nuevos (.sql de phpMyAdmin o .csv) en
#      backend\data\   (pueden reemplazar los viejos o sumarse)
#   2. Ejecuta:  .\actualizar_datos.ps1
#
# El script hace TODO: parsear los dumps (con deduplicación
# automática de exports solapados), agregar por hora, re-entrenar
# el modelo, reiniciar la API y reconstruir el contenedor Docker
# (para que el túnel público sirva el modelo nuevo).
#
# Opcional:  .\actualizar_datos.ps1 -SinDocker
#            (salta el rebuild del contenedor, más rápido)
# ============================================================

param(
    [switch]$SinDocker
)

$ErrorActionPreference = 'Continue'
$Raiz = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py   = Join-Path $Raiz '.venv\Scripts\python.exe'
$Env:PYTHONUTF8 = '1'

Write-Host "`n=== ACTUALIZACIÓN DE DATOS · PREDICCIÓN CLIMÁTICA ML ===`n" -ForegroundColor Cyan

# ── 0. Comprobar que hay dumps ──────────────────────────────
$dumps = Get-ChildItem (Join-Path $Raiz 'backend\data') -File |
    Where-Object { $_.Name -match '^estacion.*\.(sql|csv)$' }
if (-not $dumps) {
    Write-Host "  No se encontraron dumps (estacion*.sql / estacion*.csv)" -ForegroundColor Red
    Write-Host "  en backend\data\ — copia primero los nuevos datos." -ForegroundColor Red
    exit 1
}
Write-Host "[0/5] Dumps encontrados: $($dumps.Count)" -ForegroundColor Yellow
$dumps | ForEach-Object { Write-Host "      $($_.Name)  ($([math]::Round($_.Length/1MB,1)) MB)" }

# ── 1. Parsear dumps (deduplica exports solapados) ────────
Write-Host "`n[1/5] Parseando dumps..." -ForegroundColor Yellow
& $Py (Join-Path $Raiz 'backend\data\parse_stations.py')
if ($LASTEXITCODE -ne 0) { Write-Host "  ✗ Falló el parser" -ForegroundColor Red; exit 1 }

# ── 2. Dataset horario ─────────────────────────────────────
Write-Host "`n[2/5] Agregando por hora..." -ForegroundColor Yellow
& $Py (Join-Path $Raiz 'backend\data\prepare_real_dataset.py')
if ($LASTEXITCODE -ne 0) { Write-Host "  ✗ Falló la preparación" -ForegroundColor Red; exit 1 }

# ── 3. Re-entrenar (Optuna + selección de arquitectura) ────
Write-Host "`n[3/5] Re-entrenando el modelo (~15 min)..." -ForegroundColor Yellow
& $Py -u (Join-Path $Raiz 'backend\model\train_model.py')
if ($LASTEXITCODE -ne 0) { Write-Host "  ✗ Falló el entrenamiento" -ForegroundColor Red; exit 1 }

# ── 4. Reiniciar la API local ───────────────────────────────
Write-Host "`n[4/5] Reiniciando la API local..." -ForegroundColor Yellow
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'uvicorn.*api\.main' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 2
$api = Start-Process -FilePath $Py `
    -ArgumentList '-m','uvicorn','api.main:app','--host','0.0.0.0','--port','8000' `
    -WorkingDirectory (Join-Path $Raiz 'backend') -WindowStyle Hidden -PassThru
Write-Host "      API relanzada (PID $($api.Id)); esperando el modelo..." -ForegroundColor DarkGray
$cargado = $false
for ($i = 0; $i -lt 45; $i++) {
    Start-Sleep -Seconds 2
    try {
        $h = Invoke-RestMethod 'http://localhost:8000/health' -TimeoutSec 5
        if ($h.model_loaded) { $cargado = $true; break }
    } catch {}
}
if ($cargado) {
    $m = Invoke-RestMethod 'http://localhost:8000/model/info' -TimeoutSec 10
    Write-Host "      ✓ API en línea · $($m.n_samples) horas · R² $($m.r2_score) · RMSE $($m.rmse)°C" -ForegroundColor Green
} else {
    Write-Host "      ⚠ La API no respondió aún (revisa con uvicorn manual)" -ForegroundColor Red
}

# ── 5. Contenedor Docker (túnel público) ──────────────────
if ($SinDocker) {
    Write-Host "`n[5/5] Docker omitido (-SinDocker)" -ForegroundColor Yellow
    Write-Host "      El túnel seguirá sirviendo el modelo ANTERIOR." -ForegroundColor DarkGray
} else {
    Write-Host "`n[5/5] Reconstruyendo contenedor Docker..." -ForegroundColor Yellow
    docker build -t clima-ml:test $Raiz 2>&1 | Select-Object -Last 1 | ForEach-Object { Write-Host "      $_" }
    docker rm -f clima-ml-test 2>$null | Out-Null
    docker run -d --name clima-ml-test -p 8099:8000 clima-ml:test | Out-Null
    Start-Sleep -Seconds 20
    $estado = docker ps --filter "name=clima-ml-test" --format "{{.Status}}"
    Write-Host "      Contenedor: $estado" -ForegroundColor Green
    Write-Host "      Si el túnel cloudflared sigue corriendo, la URL pública" -ForegroundColor DarkGray
    Write-Host "      ya sirve el modelo NUEVO sin más pasos." -ForegroundColor DarkGray
}

# ── Resumen ─────────────────────────────────────────────────
Write-Host "`n===================================================" -ForegroundColor Cyan
Write-Host "  ACTUALIZACIÓN COMPLETA" -ForegroundColor Green
Write-Host "  Local:      http://localhost:8000/" -ForegroundColor Cyan
Write-Host "  Docker:     http://localhost:8099/  (túnel público)" -ForegroundColor Cyan
Write-Host "===================================================`n" -ForegroundColor Cyan
