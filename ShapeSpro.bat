@echo off
rem Launch ShapeSpro (no console window). Closing the app window stops it.
cd /d "%~dp0"
start "" pythonw "%~dp0ShapeSpro.py"
