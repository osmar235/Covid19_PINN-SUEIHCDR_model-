@echo off
rem V5 / IGE V1 main figures from saved outputs. Uses the SEPARATE figures environment (.venv_figures).
setlocal
set PRJ=C:\Users\osmar\projects\Covid19_PINN-SUEIHCDR_model-
set FPY=C:\Users\osmar\projects\.venv_figures\Scripts\python.exe
set LOG=%PRJ%\V5_IGE_V1\analysis\run_v5_figures_log.txt
cd /d "%PRJ%"
echo start %date% %time% > "%LOG%"
"%FPY%" -c "import reportlab, pypdfium2, pandas, numpy, sys; print('figures env', sys.version.split()[0], 'reportlab', reportlab.Version, 'pandas', pandas.__version__)" >> "%LOG%" 2>&1 || goto fail
"%FPY%" -B V5_IGE_V1\analysis\make_figures_v5.py --out V5_IGE_V1\figures >> "%LOG%" 2>&1 || goto fail
"%FPY%" -B V5_IGE_V1\analysis\graphical_abstract_v5.py --out V5_IGE_V1\submission >> "%LOG%" 2>&1 || goto fail
echo DONE %date% %time% >> "%LOG%"
echo DONE. Log: %LOG%
goto end
:fail
echo FAILED, see %LOG% >> "%LOG%"
echo FAILED, see %LOG%
:end
pause
