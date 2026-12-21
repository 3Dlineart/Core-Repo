@echo off
setlocal
title LineForge
cd /d "%~dp0"

echo.
echo   LINE FORGE  -  photo to line art and printable 3D
echo   ----------------------------------------
echo.

if not exist ".venv\Scripts\python.exe" (
    echo   Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo.
        echo   Could not create the Python environment.
        echo   Install Python 3.12+ from https://www.python.org/downloads/ and
        echo   make sure "Add Python to PATH" is selected.
        echo.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -c "import PySide6, cv2, numpy, scipy, networkx, shapely, trimesh, manifold3d, mapbox_earcut, PIL" >nul 2>&1
    if errorlevel 1 (
        echo.
        echo   Dependencies are still incomplete. Run the app once from a terminal
        echo   with ".venv\Scripts\python.exe main.py" to see the exact error.
        echo.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import PySide6, cv2, numpy, scipy, networkx, shapely, trimesh, manifold3d, mapbox_earcut, PIL, torch, diffusers, transformers" >nul 2>&1
if errorlevel 1 (
    echo   Installing dependencies. This can take a few minutes on first run...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    echo   Installing the CUDA build of PyTorch for the NVIDIA GPU...
    ".venv\Scripts\python.exe" -m pip install torch ^
        --index-url https://download.pytorch.org/whl/cu130
    if errorlevel 1 (
        echo   CUDA PyTorch installation failed; trying the standard package.
        ".venv\Scripts\python.exe" -m pip install torch
    )
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo   Dependency installation failed. Check the messages above.
        echo   If the path to this folder is very long, enable Windows long-path
        echo   support or move LineForge to a short path such as C:\LineForge.
        echo.
        pause
        exit /b 1
    )
)

echo   Starting LineForge...
start "" ".venv\Scripts\pythonw.exe" "main.py"
if errorlevel 1 (
    echo   Could not start the application.
    pause
    exit /b 1
)
exit /b 0
