@echo off
echo ========================================
echo Snake Game - BEST Hand Detection
echo ========================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not installed!
    pause
    exit /b
)

echo Installing packages...
echo.

echo [1/4] Installing pygame...
python -m pip install pygame
echo.

echo [2/4] Installing opencv-python...
python -m pip install opencv-python
echo.

echo [3/4] Installing numpy...
python -m pip install numpy
echo.

echo [4/4] Installing mediapipe (best hand tracking)...
python -m pip install mediapipe
if errorlevel 1 (
    echo.
    echo MediaPipe install failed - will use basic detection
    echo This is OK, game will still work!
    echo.
) else (
    echo MediaPipe installed - you'll get the BEST hand tracking!
)

echo.
echo ========================================
echo Starting Game...
echo ========================================
echo.
echo CONTROLS:
echo - Point your hand in any direction
echo - The snake follows where you point
echo - Very accurate and smooth!
echo.
echo BACKUP: Arrow keys also work
echo.
pause

python snake_game_final.py

pause
