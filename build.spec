# -*- mode: python ; coding: utf-8 -*-
#
# PyInstaller spec file for Seam Carving Application
# Simplified and reliable version

import os
from PyInstaller.utils.hooks import collect_data_files

block_cipher = None

# Collect data files
datas = []

# Collect OpenCV data files
try:
    import cv2
    cv2_data = collect_data_files('cv2')
    if cv2_data:
        datas.extend(cv2_data)
except Exception as e:
    print(f"Warning: Could not collect cv2 data: {e}")

# Collect PyQt6 plugins
try:
    import PyQt6
    pyqt6_dir = os.path.dirname(PyQt6.__file__)
    plugins_dir = os.path.join(pyqt6_dir, 'Qt6', 'plugins')
    if os.path.exists(plugins_dir):
        datas.append((plugins_dir, 'PyQt6/Qt6/plugins'))
except Exception as e:
    print(f"Warning: Could not collect PyQt6 plugins: {e}")

# Analysis phase
a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=[
        # PyQt6
        'PyQt6.QtCore',
        'PyQt6.QtGui',
        'PyQt6.QtWidgets',
        'PyQt6.sip',
        
        # NumPy
        'numpy',
        'numpy.core._multiarray_umath',
        'numpy.core._multiarray_tests',
        'numpy.random._common',
        'numpy.random._generator',
        'numpy.linalg._umath_linalg',
        'numpy.fft._pocketfft_internal',
        
        # OpenCV
        'cv2',
        'cv2.data',
        
        # PIL
        'PIL',
        'PIL.Image',
        
        # Numba
        'numba',
        'numba.core',
        'numba.core.types',
        'numba.core.typing',
        'numba.typed',
        'numba.np',
        
        # SciPy
        'scipy',
        'scipy.ndimage',
        'scipy.special',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='SeamCarving',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,  # Show console for debugging - change to False after it works
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='SeamCarving',
)

app = BUNDLE(
    coll,
    name='SeamCarving.app',
    icon=None,
    bundle_identifier='com.seamcarving.app',
    info_plist={
        'NSPrincipalClass': 'NSApplication',
        'NSHighResolutionCapable': 'True',
        'LSBackgroundOnly': False,  # CRITICAL: Must be False for GUI apps!
        'NSRequiresAquaSystemAppearance': False,
        'CFBundleDisplayName': 'Seam Carving',
        'CFBundleShortVersionString': '1.0.0',
        'CFBundleVersion': '1.0.0',
        'CFBundleExecutable': 'SeamCarving',
    },
)
