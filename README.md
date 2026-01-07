## Seam Carving – Content‑Aware Image Resizing & Object Removal

Seam Carving is a desktop application (PyQt6) for **content‑aware image resizing**, **image expansion**, and **object removal**.  
Instead of stretching or cropping, it removes or inserts low‑importance pixel paths called **seams**, preserving important content (faces, objects, text) as much as possible.

- **Tech stack**: Python, PyQt6, NumPy, OpenCV, SciPy, Numba (JIT + parallel), PyInstaller  
- **Platforms**: Windows & macOS (run from source or as a built app)

---

## Features

- **Content‑aware resizing**
  - Shrink or expand images by specifying target **width** and/or **height** in pixels.
  - Uses **seam carving** instead of uniform scaling to preserve important content.

- **Object removal (red mask)**
  - Paint over an object with a **red mask**, then run object removal.
  - Seams are biased to go through painted regions, effectively carving them out.

- **Energy & seam visualization**
  - View **grayscale energy maps** (gradient magnitude via Sobel filters).
  - Visualize **multiple seams** over the image to see what the algorithm is removing.

- **Optimized performance**
  - Heavy use of **NumPy vectorization**.
  - Critical parts compiled with **Numba JIT**, with **parallel processing** in seam operations.
  - Separate **forward energy** (for high‑quality resizing) and **backward energy** (for fast object removal).

- **Cross‑platform**
  - Run directly from source (`run.sh` / Python).
  - Build standalone executables:
    - **macOS**: `.app` bundle + optional `.dmg`
    - **Windows**: `.exe` via PyInstaller.

---

## Project Structure (important files)

- `main.py` – Application entry point (creates `QApplication`, shows main window).
- `main_window.py` – All PyQt6 UI code:
  - Layout, buttons, image views, energy/seam visualization.
  - Mask drawing canvas for object removal.
  - Background worker thread for running seam carving without freezing the UI.
- `seam_carving.py` – Core algorithm implementation:
  - Energy computation (Sobel filters).
  - Dynamic Programming for seam cost and backtracking.
  - Seam removal & insertion (color and grayscale, JIT‑compiled).
  - Object removal logic and protection handling.
- `requirements.txt` – Python dependencies.
- `run.sh` – Helper script to run the app from source (macOS / Linux).
- `build_macos.sh` – Build macOS `.app` bundle (and optional `.dmg`).
- `build_windows.bat` – Build Windows `.exe` with PyInstaller.
- `build.spec` – PyInstaller configuration (used by both build scripts).

---

## 1. Quick Start – Run from Source

### 1.1. Prerequisites

- **Python**: 3.9 or higher
- Recommended:
  - macOS / Linux: use a virtual environment
  - Windows: install Python from the official installer **with** “Add Python to PATH”

### 1.2. Clone the repository

```bash
git clone <your-repo-url>.git
cd SeamCarvingProject
```

### 1.3. Easiest way (macOS / Linux): `run.sh`

```bash
chmod +x run.sh
./run.sh
```

`run.sh` will:
- Detect `python3` / `python`
- Install dependencies from `requirements.txt` (if PyQt6 is missing)
- Start the GUI (`main.py`)

### 1.4. Run manually (Windows, macOS, Linux)

You can also set up and run the project the standard Python way.

```bash
# (optional but recommended) create and activate a virtual env
python -m venv env

# macOS / Linux
source env/bin/activate

# Windows (PowerShell)
env\Scripts\Activate.ps1

# Install dependencies
python -m pip install -r requirements.txt

# Run the app
python main.py
```

---

## 2. Building Standalone Applications

### 2.1. macOS – `.app` bundle (and optional `.dmg`)

#### 2.1.1. Prerequisites

- macOS 10.13+ (Intel or Apple Silicon)
- Python 3.9+ installed

#### 2.1.2. Build the `.app`

From the project root:

```bash
chmod +x build_macos.sh
./build_macos.sh
```

If successful, you should see:

- `dist/SeamCarving.app`

Run it with:

```bash
open dist/SeamCarving.app
```

You can then drag `SeamCarving.app` into `/Applications` like any other app.

#### 2.1.3. Create a DMG installer (optional)

```bash
./build_macos.sh --dmg
```

This will:
- Build `dist/SeamCarving.app` (if needed)
- Create `dist/SeamCarving.dmg` with:
  - `SeamCarving.app`
  - A shortcut to `Applications`
  - A short `README.txt`

To test the DMG:

```bash
open dist/SeamCarving.dmg
```

#### 2.1.4. macOS Gatekeeper note

If macOS warns that the app is from an unidentified developer:

1. Right‑click `SeamCarving.app` → **Open**  
2. Confirm in the dialog; after that, you can open it normally.

---

### 2.2. Windows – `.exe` via PyInstaller

#### 2.2.1. Prerequisites

- Windows 10 or later
- Python 3.9+ (installed with **“Add Python to PATH”**)

#### 2.2.2. Build the executable

Open **Command Prompt** or **PowerShell** in the project directory and run:

```bat
build_windows.bat
```

The script will:
- Clean previous `build` / `dist` folders
- Install PyInstaller (if missing)
- Run `pyinstaller build.spec`

If successful, you will get:

- `dist\SeamCarving.exe`

Double‑click `SeamCarving.exe` to run the application.

> Note: On some systems you may need to install dependencies first:
> ```bat
> python -m pip install -r requirements.txt
> ```

---

## 3. How to Use the Application

### 3.1. Basic workflow

1. **Open an image** (JPEG/PNG, etc.).  
2. The **Input** and **Output** panels will show the original and processed images.  
3. Enter the desired **width** and/or **height**:
   - Decreasing values → shrink (remove seams).
   - Increasing values → expand (insert seams).
4. Click the appropriate **resize button(s)** to apply seam carving.  
5. Optionally enable **energy / seam visualization** to inspect how seams are chosen.

### 3.2. Object removal (red mask)

1. Switch to **object removal mode** (UI option in the toolbar/side panel).  
2. **Draw over the object** you want to remove using the **red brush**.  
3. Run the **object removal** operation:
   - The algorithm:
     - Computes an energy map.
     - Strongly penalizes pixels **outside** the red mask and **strongly favors** pixels **inside** the mask.
     - Repeatedly removes seams that go through the masked region.
     - Optionally re‑expands the image width to avoid over‑shrinking.

### 3.3. Energy map & seams

- Energy is computed using **Sobel filters**:
  - \( \text{energy}(x, y) = |dx| + |dy| \)
  - High energy → edges / important structure; low energy → flat areas.
- The app can show:
  - **Grayscale energy maps**.
  - **Multiple seam paths** (red lines) overlayed on the image.

---

## 4. Algorithm Overview (High Level)

- **Energy computation**
  - Convert image to grayscale.
  - Apply Sobel filters in X and Y to get gradients.
  - Combine them into a single **energy map**.

- **Dynamic Programming for seam finding**
  - Build a DP table where each cell = local energy + minimum energy from the row above (respecting adjacency).
  - For vertical seams, move from **top → bottom**; for horizontal seams, operate on a rotated view.
  - Backtrack from the minimum in the last row to get the **minimum‑energy seam**.

- **Seam removal / insertion**
  - **Removal**: delete one pixel per row (vertical seam) or per column (horizontal seam).
  - **Insertion**: duplicate or interpolate pixels along chosen seams to enlarge the image.
  - These operations are implemented with **Numba JIT** and **parallel loops** for speed.

- **Forward vs backward energy**
  - **Backward energy**: simple gradient magnitude (fast; good for object removal).
  - **Forward energy**: also considers the **cost of new edges created** when removing a seam (better visual quality for resizing, at higher compute cost).

---

## 5. Troubleshooting

- **GUI doesn’t open when running from source**
  - Ensure dependencies are installed:
    ```bash
    python -m pip install -r requirements.txt
    ```
  - Run from a terminal to see error messages:
    ```bash
    python main.py
    ```

- **macOS `.app` doesn’t open from Applications**
  - Try launching from the terminal for logs:
    ```bash
    open /Applications/SeamCarving.app
    ```
  - Or run the underlying binary directly:
    ```bash
    ./dist/SeamCarving/SeamCarving
    ```
  - Check for Gatekeeper warnings (see section 2.1.4).

- **Windows build fails**
  - Verify Python and pip are on PATH:
    ```bat
    python --version
    pip --version
    ```
  - Install requirements first:
    ```bat
    python -m pip install -r requirements.txt
    ```
  - Then re‑run `build_windows.bat`.

---

## 6. License & Credits

- This project was created as an academic / learning project around Seam Carving.  
- **Team**: Naseeb, Pankaj, Shyam, Mekoya.  

