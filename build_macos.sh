#!/bin/bash

# Build script for macOS
# This script creates a macOS application bundle
# Usage: ./build_macos.sh [--dmg]
#   --dmg: Also create a DMG installer after building

CREATE_DMG=false

# Check for --dmg flag
if [[ "$1" == "--dmg" ]]; then
    CREATE_DMG=true
fi

echo "Building Seam Carving for macOS..."

# Detect Python and pip commands
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
    PIP_CMD="python3 -m pip"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
    PIP_CMD="python -m pip"
else
    echo "✗ Error: Python not found. Please install Python 3.9 or higher."
    exit 1
fi

echo "Using Python: $($PYTHON_CMD --version)"
echo "Using pip: $($PIP_CMD --version)"

# Clean previous builds
rm -rf build/
rm -rf dist/
rm -rf *.app

# Check if PyInstaller is already installed
if $PYTHON_CMD -m PyInstaller --version &> /dev/null; then
    echo "✓ PyInstaller is already installed."
    $PYTHON_CMD -m PyInstaller --version
else
    echo "PyInstaller not found. Installing..."
    # Try with --break-system-packages first (works with Homebrew Python)
    echo "Installing PyInstaller..."
    if $PIP_CMD install --break-system-packages pyinstaller; then
        echo "✓ PyInstaller installed successfully"
    # Fallback to --user install
    elif $PIP_CMD install --user pyinstaller; then
        echo "✓ PyInstaller installed successfully (user install)"
    else
        echo "✗ Error: Failed to install PyInstaller."
        echo ""
        echo "Please install it manually:"
        echo "  $PIP_CMD install --break-system-packages pyinstaller"
        echo ""
        exit 1
    fi
fi

# Build the application
echo "Building application..."
$PYTHON_CMD -m PyInstaller build.spec

# Check if build was successful
if [ -d "dist/SeamCarving.app" ]; then
    echo "✓ Build successful!"
    echo "Application bundle created at: dist/SeamCarving.app"
    echo ""
    echo "To run the app:"
    echo "  open dist/SeamCarving.app"
    echo ""
    
    # Create DMG if requested
    if [ "$CREATE_DMG" = true ]; then
        echo "Creating DMG installer..."
        echo ""
        
        APP_BUNDLE="SeamCarving.app"
        DMG_NAME="SeamCarving"
        VOLUME_NAME="Seam Carving"
        
        # Clean up any previous DMG attempts
        rm -rf dist/${DMG_NAME}.dmg
        rm -rf dist/${DMG_NAME}_temp.dmg
        rm -rf dist/${DMG_NAME}_temp
        
        # Create temporary directory for DMG contents
        mkdir -p dist/${DMG_NAME}_temp
        
        # Copy app bundle to temp directory
        cp -R "dist/${APP_BUNDLE}" "dist/${DMG_NAME}_temp/"
        
        # Create Applications folder link (for easy drag-and-drop)
        ln -s /Applications "dist/${DMG_NAME}_temp/Applications"
        
        # Create README file
        cat > "dist/${DMG_NAME}_temp/README.txt" << EOF
Seam Carving - Content-Aware Image Resizing
===========================================

Installation:
-------------
1. Drag "SeamCarving.app" to the Applications folder
2. Open Applications folder
3. Double-click SeamCarving.app to launch

System Requirements:
--------------------
- macOS 10.13 (High Sierra) or later
- 64-bit Intel or Apple Silicon Mac

Features:
---------
- Content-aware image resizing
- Object removal
- Preserves important image content
- Fast processing with optimizations

Team:
-----
Naseeb, Pankaj, Shyam, Mekoya

For support or questions, please contact the development team.

EOF
        
        # Create the DMG
        hdiutil create -volname "${VOLUME_NAME}" \
            -srcfolder "dist/${DMG_NAME}_temp" \
            -ov \
            -format UDZO \
            "dist/${DMG_NAME}.dmg"
        
        # Clean up temp directory
        rm -rf "dist/${DMG_NAME}_temp"
        
        # Verify DMG was created
        if [ -f "dist/${DMG_NAME}.dmg" ]; then
            DMG_SIZE_BYTES=$(stat -f%z "dist/${DMG_NAME}.dmg" 2>/dev/null || stat -c%s "dist/${DMG_NAME}.dmg" 2>/dev/null)
            DMG_SIZE_MB=$((DMG_SIZE_BYTES / 1024 / 1024))
            
            echo "✓ DMG created successfully!"
            echo "  Location: dist/${DMG_NAME}.dmg"
            echo "  Size: ${DMG_SIZE_MB} MB"
            echo ""
            echo "To test the DMG:"
            echo "  open dist/${DMG_NAME}.dmg"
        else
            echo "✗ Warning: DMG creation failed, but app bundle is ready."
        fi
    else
        echo "To create a DMG installer, run:"
        echo "  ./build_macos.sh --dmg"
        echo ""
        echo "Or use the separate script:"
        echo "  ./create_dmg.sh"
    fi
else
    echo "✗ Build failed. Check the output above for errors."
    exit 1
fi

