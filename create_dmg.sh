#!/bin/bash

# Script to create a DMG installer for Seam Carving macOS application
# This creates a professional-looking disk image for distribution

set -e  # Exit on error

APP_NAME="Seam Carving"
APP_BUNDLE="SeamCarving.app"
DMG_NAME="SeamCarving"
VOLUME_NAME="Seam Carving"
DMG_SIZE="500m"  # Size of DMG (adjust if needed)

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo "=========================================="
echo "  Creating DMG for Seam Carving"
echo "=========================================="
echo ""

# Check if app bundle exists
if [ ! -d "dist/${APP_BUNDLE}" ]; then
    echo -e "${YELLOW}⚠ App bundle not found. Building application first...${NC}"
    echo ""
    bash build_macos.sh
    
    if [ ! -d "dist/${APP_BUNDLE}" ]; then
        echo -e "${RED}✗ Error: Failed to build application bundle.${NC}"
        exit 1
    fi
fi

echo -e "${GREEN}✓ App bundle found at: dist/${APP_BUNDLE}${NC}"
echo ""

# Clean up any previous DMG attempts
echo "Cleaning up previous DMG files..."
rm -rf dist/${DMG_NAME}.dmg
rm -rf dist/${DMG_NAME}_temp.dmg
rm -rf dist/${DMG_NAME}_temp

# Create temporary directory for DMG contents
echo "Creating DMG structure..."
mkdir -p dist/${DMG_NAME}_temp

# Copy app bundle to temp directory
echo "Copying application..."
cp -R "dist/${APP_BUNDLE}" "dist/${DMG_NAME}_temp/"

# Create Applications folder link (for easy drag-and-drop)
echo "Creating Applications folder link..."
ln -s /Applications "dist/${DMG_NAME}_temp/Applications"

# Create README file (optional but nice to have)
echo "Creating README..."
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
echo "Creating DMG file..."
hdiutil create -volname "${VOLUME_NAME}" \
    -srcfolder "dist/${DMG_NAME}_temp" \
    -ov \
    -format UDZO \
    "dist/${DMG_NAME}.dmg"

# Clean up temp directory
echo "Cleaning up temporary files..."
rm -rf "dist/${DMG_NAME}_temp"

# Verify DMG was created
if [ -f "dist/${DMG_NAME}.dmg" ]; then
    DMG_SIZE_BYTES=$(stat -f%z "dist/${DMG_NAME}.dmg" 2>/dev/null || stat -c%s "dist/${DMG_NAME}.dmg" 2>/dev/null)
    DMG_SIZE_MB=$((DMG_SIZE_BYTES / 1024 / 1024))
    
    echo ""
    echo -e "${GREEN}=========================================="
    echo -e "  ✓ DMG Created Successfully!"
    echo -e "==========================================${NC}"
    echo ""
    echo "DMG Location: dist/${DMG_NAME}.dmg"
    echo "DMG Size: ${DMG_SIZE_MB} MB"
    echo ""
    echo "You can now:"
    echo "  1. Test the DMG: open dist/${DMG_NAME}.dmg"
    echo "  2. Distribute the DMG file to users"
    echo "  3. Users can double-click to mount and install"
    echo ""
else
    echo -e "${RED}✗ Error: Failed to create DMG file.${NC}"
    exit 1
fi




