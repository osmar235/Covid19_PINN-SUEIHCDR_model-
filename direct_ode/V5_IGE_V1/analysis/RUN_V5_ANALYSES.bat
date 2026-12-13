@echo off
rem V5 / IGE V1 post hoc analyses (ANALYSIS_PLAN_V5_IGE_V1.md). Reads saved phase outputs only; no refit.
rem Uses the model environment (.venv). Each step writes a new folder under V5_IGE_V1\analysis\outputs.
setlocal
set PRJ=C:\Users\osmar\projects\Covid19_PINN-SUEIHCDR_model-
set MPY=C:\Users\osmar\projects\.venv\Scripts\python.exe
set AN=V5_IGE_V1\analysis
set OUT=%AN%\outputs
set LOG=%PRJ%\%AN%\run_v5_log.txt
cd /d "%PRJ%"
echo start %date% %time% > "%LOG%"
"%MPY%" -c "import hashlib,glob,sys; [print(hashlib.sha256(open(f,'rb').read()).hexdigest(), f) for f in sorted(glob.glob(r'%AN%\*.py'))]; print(sys.version)" >> "%LOG%" 2>&1 || goto fail
echo step A reference check >> "%LOG%"
"%MPY%" -B %AN%\a_reference_check.py --out %OUT%\a_reference >> "%LOG%" 2>&1 || goto fail
echo step B1 B2 fit quality >> "%LOG%"
"%MPY%" -B %AN%\b1_fit_quality.py --out %OUT%\b1_fit >> "%LOG%" 2>&1 || goto fail
echo step B3 B4 paired forecasts >> "%LOG%"
"%MPY%" -B %AN%\b3_forecast_paired.py --out %OUT%\b3_forecast >> "%LOG%" 2>&1 || goto fail
echo step B5 serology >> "%LOG%"
"%MPY%" -B %AN%\b5_serology_effect.py --out %OUT%\b5_serology >> "%LOG%" 2>&1 || goto fail
echo step C1 full reconstruction >> "%LOG%"
"%MPY%" -B %AN%\c1_reconstruction_full.py --out %OUT%\c1_reconstruction >> "%LOG%" 2>&1 || goto fail
echo step C3 scenario diagnostics >> "%LOG%"
"%MPY%" -B %AN%\c3_scenario_diagnostics.py --out %OUT%\c3_scenarios >> "%LOG%" 2>&1 || goto fail
echo ALL STEPS DONE %date% %time% >> "%LOG%"
echo ALL STEPS DONE. Log: %LOG%
goto end
:fail
echo FAILED, see %LOG% >> "%LOG%"
echo FAILED, see %LOG%
:end
pause
