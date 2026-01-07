@echo off
REM Build script for Windows
REM This script creates a Windows executable

echo Building Seam Carving for Windows...

REM Clean previous builds
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
if exist __pycache__ rmdir /s /q __pycache__

REM Install PyInstaller if not already installed
pip install pyinstaller

REM Build the application
pyinstaller build.spec

REM Check if build was successful
if exist "dist\SeamCarving.exe" (
    echo.
    echo Build successful!
    echo Executable created at: dist\SeamCarving.exe
    echo.
    echo You can now distribute the SeamCarving.exe file along with any required DLLs
    echo (PyInstaller should have bundled everything needed)
) else (
    echo.
    echo Build failed. Check the output above for errors.
    exit /b 1
)

pause







