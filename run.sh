#!/bin/bash

# Script to run Seam Carving application from source
# This runs the Python code directly without building

echo "Running Seam Carving from source..."
echo ""

# Detect Python command
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
else
    echo "✗ Error: Python not found. Please install Python 3.9 or higher."
    exit 1
fi

echo "Using Python: $($PYTHON_CMD --version)"
echo ""

# Check if dependencies are installed
echo "Checking dependencies..."
if ! $PYTHON_CMD -c "import PyQt6" 2>/dev/null; then
    echo "⚠ PyQt6 not found. Installing dependencies..."
    $PYTHON_CMD -m pip install --break-system-packages -r requirements.txt
fi

# Run the application
echo "Starting application..."
echo ""
$PYTHON_CMD main.py




