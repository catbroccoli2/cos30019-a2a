@echo off
rem One-time setup for Assignment 2B (Windows): install the libraries, run the tests, open the window.
rem If "python" is not found on this computer, change python to py in the lines below.
cd /d "%~dp0"
python -m pip install -r requirements.txt || goto fail
rem The tree model file (evaluation\outputs\gbt_model.joblib) comes with the zip. If this computer's
rem library versions cannot read it, TBRGS trains it again the first time it is needed (about 20 seconds).
python tests\run_tbrgs.py
python -m unittest discover -s tests
python -m tbrgs.gui
pause
exit /b 0
:fail
echo Setup stopped. Copy the messages above and send them to the team.
pause
exit /b 1
