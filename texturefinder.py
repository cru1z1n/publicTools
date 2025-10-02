def sobel_normal_map(height_img, strength=1.0, detail_only=False):
    """Generate a normal map from a grayscale PIL image. strength: 0.1-4.0. detail_only: blend with flat."""
    arr = np.array(height_img.convert('L'), dtype=np.float32) / 255.0
    # Sobel kernels
    Kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    Ky = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32)
    gx = np.zeros_like(arr)
    gy = np.zeros_like(arr)
    gx[1:-1,1:-1] = sum(Kx[i,j]*arr[1-i:arr.shape[0]-1-i,1-j:arr.shape[1]-1-j] for i in range(3) for j in range(3))
    gy[1:-1,1:-1] = sum(Ky[i,j]*arr[1-i:arr.shape[0]-1-i,1-j:arr.shape[1]-1-j] for i in range(3) for j in range(3))
    # Normal calculation
    dz = 1.0 / max(1e-5, strength)
    nx = -gx * strength
    ny = -gy * strength
    nz = dz * np.ones_like(arr)
    norm = np.sqrt(nx**2 + ny**2 + nz**2)
    nx, ny, nz = nx/norm, ny/norm, nz/norm
    # Remap to 0-255
    r = ((nx + 1.0) * 127.5).clip(0,255).astype(np.uint8)
    g = ((ny + 1.0) * 127.5).clip(0,255).astype(np.uint8)
    b = (nz * 255.0).clip(0,255).astype(np.uint8)
    normal = np.stack([r,g,b], axis=2)
    normal_img = Image.fromarray(normal, mode='RGB')
    if detail_only:
        # Blend with flat normal (128,128,255)
        flat = np.full_like(normal, [128,128,255])
        normal = (0.5*normal + 0.5*flat).astype(np.uint8)
        normal_img = Image.fromarray(normal, mode='RGB')
    return normal_img

def get_histogram(image):
    """Return per-channel histogram for a PIL image (returns dict: channel->hist[256])."""
    arr = np.array(image)
    hist = {}
    if arr.ndim == 2:
        hist['gray'] = np.bincount(arr.flatten(), minlength=256)
    elif arr.ndim == 3:
        for i, ch in enumerate('RGBA' if arr.shape[2] == 4 else 'RGB'):
            hist[ch] = np.bincount(arr[..., i].flatten(), minlength=256)
    return hist
# --- SMDI per-channel curve utilities ---
import bisect

def apply_curve_to_channel(channel, points):
    """Apply a curve defined by (x, y) points to a single channel (numpy array 0-255)."""
    # points: list of (x, y) in 0-255
    if not points or len(points) < 2:
        return channel
    xp, yp = zip(*sorted(points))
    lut = [int(np.interp(i, xp, yp)) for i in range(256)]
    return np.take(lut, channel)

def auto_levels_channel(channel):
    """Stretch channel to full 0-255 range."""
    minv, maxv = int(channel.min()), int(channel.max())
    if maxv > minv:
        scale = 255.0 / (maxv - minv)
        return np.clip((channel - minv) * scale, 0, 255).astype(np.uint8)
    return channel
# --- Optional OpenCV (cv2) for advanced filters ---
try:
    import cv2
    CV2_OK = True
except ImportError:
    CV2_OK = False

def bilateral_filter_image(image, d=7, sigmaColor=75, sigmaSpace=75):
    """Apply edge-aware bilateral filter to a PIL image. Uses OpenCV if available, else PIL blur."""
    if CV2_OK:
        arr = np.array(image.convert("RGB"))
        filtered = cv2.bilateralFilter(arr, d, sigmaColor, sigmaSpace)
        return Image.fromarray(filtered)
    else:
        # PIL fallback: simple Gaussian blur
        return image.filter(ImageFilter.GaussianBlur(radius=sigmaSpace/20.0))
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Texture / RVMAT Browser (Pro - PanedWindow portable)
- Same features as before.
- Pane options set via a helper that gracefully ignores unsupported options
  (fixes 'unknown option -minsize' / '-weight' on some Windows Tk builds).
"""

import os, sys, re, json, threading, queue, subprocess, shutil, time, math, zipfile
from io import BytesIO
from typing import Dict, List, Optional

# --- Icon loader for toolbar buttons ---
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

def load_icon(path, size=(18, 18)):
    try:
        img = Image.open(path).convert("RGBA").resize(size, Image.LANCZOS)
        return ImageTk.PhotoImage(img)
    except Exception:
        return None

# ---- RVMat Maker: presets & template ----

# --- Lightweight tooltip helper for Tk widgets ---
class ToolTip:
    def __init__(self, widget, text: str, delay: int = 500):
        self.widget = widget
        self.text = text
        self.delay = delay
        self._tip = None
        self._after_id = None
        widget.bind("<Enter>", self._on_enter, add=True)
        widget.bind("<Leave>", self._on_leave, add=True)
        widget.bind("<ButtonPress>", self._on_leave, add=True)


class IconStore:
    def __init__(self, base_dir):
        self.icons = {}
        self.base_dir = base_dir
        self._load_icons()

    def _load_icons(self):
        icon_files = {
            "open": "open.png",
            "save": "save.png",
            "export": "export.png",
            "reset": "reset.png",
        }
        for key, fname in icon_files.items():
            fpath = os.path.join(self.base_dir, fname)
            self.icons[key] = load_icon(fpath)

    def get(self, key):
        return self.icons.get(key)

    def _on_enter(self, _evt=None):
        self._schedule()

    def _on_leave(self, _evt=None):
        self._cancel()
        self._hide()

    def _schedule(self):
        self._cancel()
        try:
            self._after_id = self.widget.after(self.delay, self._show)
        except Exception:
            pass

    def _cancel(self):
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self):
        if self._tip or not self.text:
            return
        try:
            x = self.widget.winfo_rootx() + 12
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
            self._tip = tk.Toplevel(self.widget)
            self._tip.wm_overrideredirect(True)
            self._tip.wm_geometry(f"+{x}+{y}")
            lbl = ttk.Label(self._tip, text=self.text, relief=tk.SOLID, borderwidth=1, padding=(6, 3))
            lbl.pack()
        except Exception:
            self._tip = None

    def _hide(self):
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None

def add_tooltip(widget, text: str):
    try:
        widget._tooltip = ToolTip(widget, text)
    except Exception:
        pass
    return widget


class NotebookToolTip:
    def __init__(self, notebook, tips, delay: int = 500):
        self.notebook = notebook
        self.tips = tips
        self.delay = delay
        self._tip = None
        self._after_id = None
        self._current_index = None
        notebook.bind("<Motion>", self._on_motion, add=True)
        notebook.bind("<Leave>", self._on_leave, add=True)
        notebook.bind("<ButtonPress>", self._on_leave, add=True)

    def _on_motion(self, event):
        try:
            index = self.notebook.index(f"@{event.x},{event.y}")
        except Exception:
            index = None
        if index is None or index >= len(self.tips):
            self._reset()
            return
        if index != self._current_index:
            self._current_index = index
            self._reset(show_only=False)
            tip_text = self.tips[index] if index < len(self.tips) else ""
            if not tip_text:
                return
            x_root, y_root = event.x_root, event.y_root + 24
            self._after_id = self.notebook.after(
                self.delay,
                lambda xr=x_root, yr=y_root, text=tip_text: self._show(xr, yr, text)
            )

    def _on_leave(self, _event=None):
        self._reset()

    def _reset(self, show_only: bool = True):
        if not show_only:
            self._current_index = None
        if self._after_id is not None:
            try:
                self.notebook.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self._hide()

    def _show(self, x_root: int, y_root: int, text: str):
        if self._tip is not None or not text:
            return
        try:
            tip = tk.Toplevel(self.notebook)
            tip.wm_overrideredirect(True)
            tip.wm_geometry(f"+{x_root}+{y_root}")
            lbl = ttk.Label(tip, text=text, relief=tk.SOLID, borderwidth=1, padding=(6, 3))
            lbl.pack()
            self._tip = tip
        except Exception:
            self._tip = None

    def _hide(self):
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None

try:
    from watchdog.observers import Observer  # type: ignore
    from watchdog.events import FileSystemEventHandler  # type: ignore
    WATCHDOG_OK = True
    class Changed(FileSystemEventHandler):
        def __init__(self, on_any_change):
            self.on_any_change = on_any_change
        def on_any_event(self, _):
            self.on_any_change()
except ImportError:
    WATCHDOG_OK = False

def _start_watch(self, path):
    if not WATCHDOG_OK:
        return
    if hasattr(self, '_observer') and getattr(self, '_observer', None):
        try:
            self._observer.stop()
            self._observer.join(timeout=1)
        except Exception:
            pass
    self._observer = Observer()
    # Throttle: only allow scan every 1s
    def throttled_scan():
        now = time.time()
        if not hasattr(self, '_last_scan') or now - getattr(self, '_last_scan', 0) > 1.0:
            self._last_scan = now
            self.after(250, self.scan_now)
    self._observer.schedule(Changed(throttled_scan), path, recursive=True)
    self._observer.start()
RV_PRESETS = {
    # PBR-first presets (metalness, roughness, ior). env_map optional.
    "General (balanced)": {"metalness": 0.05, "roughness": 0.45, "ior": 1.45, "env_map": "dz\\data\\data\\env_land_co.paa"},
    "Plastic (semi-gloss)": {"metalness": 0.00, "roughness": 0.35, "ior": 1.46, "env_map": "dz\\data\\data\\env_land_co.paa"},
    "Stone (matte)":       {"metalness": 0.00, "roughness": 0.70, "ior": 1.33},
    "Super-matte":         {"metalness": 0.00, "roughness": 0.85, "ior": 1.33},
    "Metal (painted)":     {"metalness": 0.20, "roughness": 0.40, "ior": 1.60},
    "Chrome":              {"metalness": 1.00, "roughness": 0.05, "ior": 2.00},
    "Glass":               {"metalness": 0.00, "roughness": 0.01, "ior": 1.50},
    "Fabric":              {"metalness": 0.00, "roughness": 0.80, "ior": 1.40},
    "Ceramic":             {"metalness": 0.00, "roughness": 0.25, "ior": 1.55},
}

UV_TRANSFORM_BLOCK = """  class uvTransform {
    aside[] = {1,0,0};
    up[] = {0,1,0};
    dir[] = {0,0,0};
    pos[] = {0,0,0};
  };"""

# ---- PBR helpers (safe, local) ----
def pbr_f0_from_ior(ior: float) -> float:
    i = max(1.0, float(ior))
    return ((i - 1.0) / (i + 1.0)) ** 2

def pbr_roughness_to_phong(roughness: float) -> int:
    # Convert GGX roughness to a Phong-like exponent. Clamp for DayZ.
    try:
        r = float(roughness)
    except Exception:
        r = 0.5
    r = max(0.01, min(1.0, r))
    alpha = r * r
    val = (2.0 / max(1e-6, (alpha * alpha))) - 2.0
    # DayZ samples vary widely; keep 2..128 for safe highlight sizes
    return int(max(2, min(128, round(val))))

def pbr_to_spec_rgba(metalness: float, base_color_hint=(1.0, 1.0, 1.0), ior=1.5):
    try:
        m = float(metalness)
    except Exception:
        m = 0.0
    m = max(0.0, min(1.0, m))
    f0_dielectric = pbr_f0_from_ior(ior)
    if m < 0.5:
        f0 = max(0.02, min(1.0, float(f0_dielectric)))
        return [f0, f0, f0, 1.0]
    rgb = [max(0.02, min(1.0, float(c))) for c in (base_color_hint or (1.0, 1.0, 1.0))]
    return [rgb[0], rgb[1], rgb[2], 1.0]

def pbr_to_fresnel_bias_scale(roughness: float, ior: float):
    f0 = pbr_f0_from_ior(ior)
    bias = max(0.02, min(2.0, 0.02 + f0 * 1.2))
    scale = max(0.6, min(2.2, 1.0 + (1.6 - roughness * 1.2)))
    return (round(bias, 3), round(scale, 3))

# Optional: estimate PBR from existing *_smdi.png
def estimate_pbr_from_maps(tex_dir: str, base: str) -> dict:
    try:
        if not (HAS_NUMPY and PIL_OK):
            return {}
        smdi_png = os.path.join(tex_dir, f"{base}_smdi.png")
        if not os.path.isfile(smdi_png):
            return {}
        arr = np.array(Image.open(smdi_png).convert("RGBA"), dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] < 3:
            return {}
        g = float(arr[..., 1].astype(np.float32).mean() / 255.0)  # metalness
        b = float(arr[..., 2].astype(np.float32).mean() / 255.0)  # gloss
        rough = max(0.01, min(0.99, 1.0 - b))
        metal = max(0.0, min(1.0, g))
        return {"roughness": rough, "metalness": metal}
    except Exception:
        return {}

def heuristic_adjust_from_name(base: str, rough: float, metal: float) -> tuple[float, float]:
    name = (base or "").lower()
    def lerp(x, t, a):
        return max(0.0, min(1.0, x * (1 - a) + t * a))
    if any(k in name for k in ("chrome","steel","iron","metal","aluminum","aluminium","brass","copper")):
        metal = lerp(metal, 0.90, 0.5)
        rough = lerp(rough, 0.15, 0.35)
    if any(k in name for k in ("wood","fabric","cloth","leather","concrete","asphalt","stone","rock","brick")):
        metal = lerp(metal, 0.00, 0.6)
        rough = lerp(rough, 0.70, 0.3)
    if "glass" in name:
        metal = lerp(metal, 0.00, 0.6)
        rough = lerp(rough, 0.02, 0.6)
    return rough, metal

# Canonical DayZ placeholders (use exact tokens seen in repo)
DT_PLACEHOLDER   = "#(argb,8,8,3)color(0.5,0.5,0.5,1,DT)"
MC_PLACEHOLDER   = "#(argb,8,8,3)color(0,0,0,0,MC)"
ASW_PLACEHOLDER  = "#(argb,8,8,3)color(1,1,1,1,AS)"  # white AS
SMDI_PLACEHOLDER = "#(argb,8,8,3)color(1,1,1,1,SMDI)"
NOHQ_PLACEHOLDER = "#(argb,8,8,3)color(0.5,0.5,1,1,NOHQ)"


def _format_vec(values) -> str:
    return ",".join(str(x) for x in values)


def _to_mod_rel_path(tex_dir: str) -> str:
    cleaned = tex_dir.strip().replace('/', os.sep)
    if not cleaned:
        return ""
    drive, tail = os.path.splitdrive(cleaned)
    if tail:
        cleaned = tail
    cleaned = cleaned.strip("\\/")
    return cleaned.replace(os.sep, "\\")


def _stage_block(index: int, texture: str, uv_source: str = "tex") -> str:
    return f"""class Stage{index} {{
  texture = "{texture}";
  uvSource = "{uv_source}";
{UV_TRANSFORM_BLOCK}
}};"""

def make_rvmat_text(tex_dir: str, base_name: str, preset_key: str, map_info: Optional[Dict[str, bool]] = None, options: Optional[Dict] = None) -> str:
    """Build a DayZ-authentic rvmat (Super). Uses PBR-driven values with safe fallbacks.

    options: dict with keys
      - use_map_estimates: bool
      - roughness: float (0..1)
      - metalness: float (0..1)
      - ior: float (>=1)
      - as_uv2: bool (use tex1 for AS stage)
      - env_map: optional path override
    """
    options = options or {}
    preset = RV_PRESETS.get(preset_key)
    if not preset:
        raise ValueError(f"Unknown preset '{preset_key}'.")

    if map_info is None:
        map_info = validate_maps_exist(tex_dir, base_name)

    # Compute PBR from preset + optional map estimates and heuristics
    preset_metal = float(preset.get("metalness", 0.0))
    preset_rough = float(preset.get("roughness", 0.5))
    ior = float(options.get("ior", preset.get("ior", 1.5)))
    # Optional estimates from *_smdi.png (PNG companion to PAA)
    roughness = float(options.get("roughness", preset_rough))
    metalness = float(options.get("metalness", preset_metal))
    if options.get("use_map_estimates", False):
        est = estimate_pbr_from_maps(tex_dir, base_name)
        if est:
            if "roughness" in est:
                roughness = 0.5 * roughness + 0.5 * float(est["roughness"])  # blend 50/50
            if "metalness" in est:
                metalness = 0.5 * metalness + 0.5 * float(est["metalness"])
    # Heuristic nudge from name
    roughness, metalness = heuristic_adjust_from_name(base_name, roughness, metalness)
    roughness = max(0.01, min(0.99, float(roughness)))
    metalness = max(0.0, min(1.0, float(metalness)))

    specularPower = pbr_roughness_to_phong(roughness)
    spec_rgba = pbr_to_spec_rgba(metalness, preset.get("base_color_hint", (1.0, 1.0, 1.0)), ior)
    f_bias, f_scale = pbr_to_fresnel_bias_scale(roughness, ior)

    rel_root = _to_mod_rel_path(tex_dir)
    if rel_root:
        rel_root = rel_root.rstrip("\\")

    def tex_path(suffix: str) -> str:
        if rel_root:
            return f"{rel_root}\\{base_name}{suffix}"
        return f"{base_name}{suffix}"

    # Stage1..Stage7 canonical
    stage1_tex = tex_path("_nohq.paa") if map_info.get("nohq") else NOHQ_PLACEHOLDER
    stage_blocks = [
        _stage_block(1, stage1_tex, uv_source="tex"),
        _stage_block(2, DT_PLACEHOLDER, uv_source="tex"),
        _stage_block(3, MC_PLACEHOLDER, uv_source="tex"),
    ]

    as_uv = "tex1" if options.get("as_uv2", False) else "tex"
    stage4_tex = tex_path("_as.paa") if map_info.get("as") else ASW_PLACEHOLDER
    stage_blocks.append(_stage_block(4, stage4_tex, uv_source=as_uv))

    stage5_tex = tex_path("_smdi.paa") if map_info.get("smdi") else SMDI_PLACEHOLDER
    stage_blocks.append(_stage_block(5, stage5_tex, uv_source="tex"))

    stage_blocks.append(_stage_block(6, f"#(ai,64,64,1)fresnel({f_bias},{f_scale})", uv_source="tex"))

    env_map = options.get("env_map", preset.get("env_map", "dz\\data\\data\\env_land_co.paa"))
    stage_blocks.append(_stage_block(7, env_map, uv_source="tex"))

    header_lines = [
        "class StageTI {};",
        "ambient[]      = {1,1,1,1};",
        "diffuse[]      = {1,1,1,1};",
        f"forcedDiffuse[] = {{{_format_vec([0, 0, 0, 0])}}};",
        f"emmisive[]     = {{{_format_vec([0, 0, 0, 1])}}};",
        f"specular[]     = {{{_format_vec([round(spec_rgba[0],3), round(spec_rgba[1],3), round(spec_rgba[2],3), 1])}}};",
        f"specularPower  = {int(specularPower)};",
        "PixelShaderID  = \"Super\";",
        "VertexShaderID = \"Super\";",
        "",
    ]

    return "\n".join(header_lines + stage_blocks) + "\n"


def validate_maps_exist(tex_dir: str, base_name: str) -> Dict[str, bool]:
    """Return dict of map->bool for common DayZ suffixes in tex_dir."""
    if not tex_dir:
        return {k: False for k in ("co", "co_em", "nohq", "as", "smdi")}

    probe_root = tex_dir
    if not os.path.isabs(probe_root):
        probe_root = os.path.abspath(probe_root)

    probe_root = probe_root.rstrip("\\/")
    want = {
        "co": os.path.join(probe_root, f"{base_name}_co.paa"),
        "co_em": os.path.join(probe_root, f"{base_name}_co.em.paa"),
        "nohq": os.path.join(probe_root, f"{base_name}_nohq.paa"),
        "as": os.path.join(probe_root, f"{base_name}_as.paa"),
        "smdi": os.path.join(probe_root, f"{base_name}_smdi.paa"),
    }
    return {k: os.path.isfile(v) for k, v in want.items()}


PG_RES_OPTIONS = [512, 1024, 2048, 4096, -1]

PG_MATERIAL_PRESETS = {
    "metal":    {"specular": 0.9,  "gloss": 0.8,  "metalness": 0.9,  "contrast": 1.5, "gamma": 0.9,  "detail": 0.3, "blur": 0.0},
    "plastic":  {"specular": 0.7,  "gloss": 0.7,  "metalness": 0.1,  "contrast": 1.3, "gamma": 1.0,  "detail": 0.1, "blur": 0.1},
    "wood":     {"specular": 0.25, "gloss": 0.4,  "metalness": 0.0,  "contrast": 1.1, "gamma": 1.1,  "detail": 0.4, "blur": 0.2},
    "stone":    {"specular": 0.15, "gloss": 0.25, "metalness": 0.0,  "contrast": 1.0, "gamma": 1.05, "detail": 0.2, "blur": 0.3},
    "glass":    {"specular": 0.95, "gloss": 0.95, "metalness": 0.05, "contrast": 0.8, "gamma": 0.8,  "detail": 0.0, "blur": 0.0},
    "fabric":   {"specular": 0.05, "gloss": 0.1,  "metalness": 0.0,  "contrast": 0.9, "gamma": 1.2,  "detail": 0.1, "blur": 0.8},
    "ceramic":  {"specular": 0.6,  "gloss": 0.8,  "metalness": 0.05, "contrast": 1.2, "gamma": 0.95, "detail": 0.2, "blur": 0.0},
    "chrome":   {"specular": 0.98, "gloss": 0.98, "metalness": 1.0,  "contrast": 1.0, "gamma": 0.8,  "detail": 0.5, "blur": 0.0},
}

PG_ALGORITHMS = [
    ("luminance", "Luminance Based"),
    ("desaturated", "Desaturated"),
    ("edge_enhanced", "Edge Enhanced"),
    ("frequency_split", "Frequency Split"),
    ("material_aware", "Material Aware"),
    ("advanced_pbr", "Advanced PBR"),
]


def guess_base_from_paa(paa_path: str) -> tuple[str, str]:
    """If user selects a *_nohq/_as/_smdi or *_co, guess <tex_dir> and <base_name>."""
    d = os.path.dirname(paa_path)
    b = os.path.basename(paa_path)
    name = os.path.splitext(b)[0]
    for suf in ("_nohq", "_as", "_smdi", "_co"):
        if name.lower().endswith(suf):
            name = name[: -len(suf)]
            break
    return d, name

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, simpledialog
    from tkinter import font as tkfont
except Exception as e:
    print("Tkinter is required. Error:", e); sys.exit(1)

try:
    from PIL import Image, ImageTk, ImageFilter, ImageEnhance, ImageOps
    PIL_OK = True
except Exception:
    PIL_OK = False

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    HAS_NUMPY = False
    np = None

PAA_REF_RE = re.compile(r'([A-Za-z0-9_\\/-\\.]+?\\.paa)', re.IGNORECASE)

SETTINGS_PATH = os.path.join(os.path.expanduser("~"), ".texturebrowser_settings.json")
DEFAULT_SETTINGS = {
    "geometry": "1280x820+100+100",
    "dark": True,
    "font_size": 11,
    "paa_split": None,
}

PAL2PACE_ENV_VAR = "PAL2PACE_PATH"
PAL2PACE_DEFAULT = os.path.join(os.path.dirname(__file__), "Pal2PacE.exe")

def load_settings():
    try:
        if os.path.isfile(SETTINGS_PATH):
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                return {**DEFAULT_SETTINGS, **data}
    except Exception:
        pass
    return DEFAULT_SETTINGS.copy()

def save_settings(data: dict):
    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def resolve_pal2pace_path() -> Optional[str]:
    candidates: List[str] = []
    env_path = os.environ.get(PAL2PACE_ENV_VAR)
    if env_path:
        candidates.append(env_path)
    candidates.append(PAL2PACE_DEFAULT)
    # Allow lookup on PATH as a final fallback
    which_name = "Pal2PacE.exe" if sys.platform.startswith("win") else "Pal2PacE"
    found_on_path = shutil.which(which_name)
    if found_on_path:
        candidates.append(found_on_path)
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None

def read_text_safely(path: str) -> str:
    try:
        with open(path, 'rb') as f:
            data = f.read()
        try:
            return data.decode('utf-8', errors='ignore')
        except Exception:
            return data.decode('latin1', errors='ignore')
    except Exception:
        return ''

def index_files(root: str):
    paa_map: Dict[str, List[str]] = {}
    rvmat_map: Dict[str, List[str]] = {}
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            low = fn.lower(); full = os.path.join(dirpath, fn)
            if low.endswith('.paa'):
                paa_map.setdefault(low, []).append(full)
            elif low.endswith('.rvmat'):
                rvmat_map.setdefault(low, []).append(full)
    return paa_map, rvmat_map

# ---- NEW: safe pane config helper ----
def set_pane(pw: ttk.PanedWindow, child, **opts):
    """
    Safely set pane options on a ttk.PanedWindow. Some Tk builds
    don't support 'minsize' or 'weight'. We try each one and ignore errors.
    """
    for k, v in opts.items():
        try:
            pw.pane(child, **{k: v})
        except Exception:
            # Option unsupported on this build; skip
            pass

class App(tk.Tk):
    # --- Advanced SMDI / Normal helpers ---

    def _show_smdi_histogram(self):
        entry = self._pg_get_selected_entry()
        if not entry or 'results' not in entry or 'smdi' not in entry['results']:
            messagebox.showinfo("Histogram", "No SMDI map available.")
            return
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        except Exception as e:
            messagebox.showerror("Matplotlib missing", f"Install matplotlib to view histograms.\n\n{e}")
            return
        img = entry['results']['smdi']
        hist = get_histogram(img)
        win = tk.Toplevel(self); win.title("SMDI Histogram"); win.geometry("420x320")
        fig, ax = plt.subplots()
        for ch, color in zip('RGB', ['red','green','blue']):
            if ch in hist:
                ax.plot(hist[ch], color=color, label=ch)
        ax.legend(); ax.set_title('SMDI Histogram'); ax.set_xlim(0,255)
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw(); canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)


    def _auto_levels_smdi_img(self, img):
        # Pipeline version
        if not HAS_NUMPY or img is None:
            return img
        arr = np.array(img)
        for i in range(min(3, arr.shape[2])):
            arr[..., i] = auto_levels_channel(arr[..., i])
        return Image.fromarray(arr, mode='RGBA')

    def _apply_bilateral_smdi(self, d):
        # UI handler
        entry = self._pg_get_selected_entry()
        if not entry or 'results' not in entry or 'smdi' not in entry['results']:
            messagebox.showinfo("Bilateral", "No SMDI map available.")
            return
        img = entry['results']['smdi']
        filtered = self._apply_bilateral_smdi_img(img, d)
        entry['results']['smdi'] = filtered
        self._pg_render_image_to_canvas('smdi', filtered)

    def _apply_bilateral_smdi_img(self, img, d=None):
        # Pipeline version
        if img is None:
            return img
        dval = d
        if dval is None:
            d = getattr(self, 'smdi_bilateral', None)
            dval = d.get() if d and hasattr(d, 'get') else 0
        if dval:
            return bilateral_filter_image(img, d=int(dval))
        return img


    def _apply_smdi_curves_img(self, img, curve_vars=None):
        # Pipeline version
        if not HAS_NUMPY or img is None:
            return img
        arr = np.array(img)
        if curve_vars is None:
            curve_vars = self.smdi_curve_vars
        for i, ch in enumerate('SMG'):
            var = curve_vars.get(ch)
            v = var.get() if var and hasattr(var, 'get') else 1.0
            arr[..., i] = np.clip(arr[..., i] * v, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode='RGBA')

    def _open_normal_map_helper(self):
        win = tk.Toplevel(self); win.title("Normal Map Helper"); win.geometry("520x340")
        frame = ttk.Frame(win); frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        ttk.Label(frame, text="Load grayscale heightmap (PNG)").pack(pady=4)
        path_var = tk.StringVar(); ttk.Entry(frame, textvariable=path_var, width=44).pack(pady=2)
        ttk.Button(frame, text="Browse", command=lambda: path_var.set(filedialog.askopenfilename(filetypes=[("PNG","*.png"), ("All files","*.*")] ))).pack(pady=2)
        strength_var = tk.DoubleVar(value=1.0)
        ttk.Label(frame, text="Strength").pack(); tk.Scale(frame, from_=0.1, to=4.0, resolution=0.05, orient=tk.HORIZONTAL, variable=strength_var, length=240).pack()
        detail_var = tk.BooleanVar(value=False); ttk.Checkbutton(frame, text="Detail only blend", variable=detail_var).pack(pady=2)
        out_var = tk.StringVar(); ttk.Entry(frame, textvariable=out_var, width=44).pack(pady=2)
        ttk.Button(frame, text="Save as...", command=lambda: out_var.set(filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG","*.png")] ))).pack(pady=2)
        def run():
            try:
                with Image.open(path_var.get()) as img:
                    normal = sobel_normal_map(img, strength=strength_var.get(), detail_only=detail_var.get())
                    normal.save(out_var.get())
                messagebox.showinfo("Done", f"Saved normal map to {out_var.get()}")
            except Exception as e:
                messagebox.showerror("Error", str(e))
        ttk.Button(frame, text="Generate Normal Map", command=run).pack(pady=10)
        ttk.Button(frame, text="Close", command=win.destroy).pack(pady=4)
    def __init__(self):
        super().__init__()
        self.settings = load_settings()
        self.title("Marks Texture / RVMAT Browser Pro")
        try:
            self.geometry(self.settings["geometry"])
        except Exception:
            self.geometry(DEFAULT_SETTINGS["geometry"])
        self.minsize(980, 620)

        # Fonts & theme
        self.base_font_family = self._detect_dyslexia_font()
        self.ui_font_size = tk.IntVar(value=int(self.settings.get("font_size", 11)))
        self.uifont = tkfont.Font(family=self.base_font_family, size=self.ui_font_size.get())
        self.headerfont = tkfont.Font(family=self.base_font_family, size=self.ui_font_size.get() + 2, weight="bold")
        self.monofont = tkfont.Font(family="Consolas", size=max(9, self.ui_font_size.get()))
        self.smallfont = tkfont.Font(family=self.base_font_family, size=max(8, self.ui_font_size.get() - 1))

        # Data
        self.msg_queue = queue.Queue()
        self.paa_map = {}
        self.rvmat_map = {}
        self._all_paa_paths = []
        self._all_rvmat_basenames = []

        # Favorites
        self.fav_file = os.path.join(os.path.expanduser('~'), '.texturefinder_favs.json')
        self.favorites = []
        self._load_favorites()
        # Ensure favorites are shown on startup
        self.after(0, self._rebuild_favorites_list)

        # External tools
        self.pal2pace_path = resolve_pal2pace_path()

        # Theme state
        self.dark_mode = tk.BooleanVar(value=bool(self.settings.get("dark", True)))

        # Spec/Gloss generator state
        self.pg_images = []
        self.pg_results = []
        self.pg_stats = {"files": 0, "processed": 0, "times": [], "total_size": 0}
        self.pg_resolution = tk.IntVar(value=2048)
        self.pg_current_index = tk.IntVar(value=-1)
        self.pg_slider_vars = {}
        self.pg_preset_buttons = []
        self.pg_resolution_buttons = []
        self.pg_export_vars = {}
        self.pg_preview_images = {"source": None, "spec": None, "gloss": None, "smdi": None}
        self.pg_preview_canvases = {}
        self.pg_slider_value_labels = {}
        self.pg_stats_vars = {
            "files": tk.StringVar(value="0"),
            "processed": tk.StringVar(value="0"),
            "avg_time": tk.StringVar(value="0 ms"),
            "total_size": tk.StringVar(value="0 MB"),
            "resolution": tk.StringVar(value="2048px"),
        }
        self.pg_progress = tk.DoubleVar(value=0.0)
        self.pg_selected_name = tk.StringVar(value="No image loaded")
        self.pg_algorithm_var = tk.StringVar(value=PG_ALGORITHMS[0][0])
        self.pg_file_var = tk.StringVar(value="")
        self.pg_algorithm_combo = None
        self.pg_file_combo = None

        # Splitter init flags
        self._sashes_applied = False

        self._build_ui()
        self._apply_theme()
        self.after(50, self._apply_initial_layout)
        self.after(100, self._poll_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # -------- Theme / Fonts --------
    def _detect_dyslexia_font(self) -> str:
        try:
            families = set(tkfont.families())
            for name in ("OpenDyslexic", "OpenDyslexic3", "OpenDyslexic Alta"):
                if name in families:
                    return name
        except Exception:
            pass
        return "Verdana"

    def _apply_theme(self):
        style = ttk.Style(self)
        try: style.theme_use("clam")
        except Exception: pass
        if self.dark_mode.get():
            bg="#1e1f22"; fg="#e6e6e6"; entry_bg="#2b2d31"; hi="#3a3d41"; canvas_bg="#222"
        else:
            bg="#f3f3f3"; fg="#222"; entry_bg="#ffffff"; hi="#d9d9d9"; canvas_bg="#fff"
        self.configure(bg=bg)
        subtle_fg = "#b9bdc3" if self.dark_mode.get() else "#5a5d60"
        row_height = max(22, self.ui_font_size.get() + 6)
        style.configure(".", background=bg, foreground=fg, fieldbackground=entry_bg)
        style.configure("TButton", padding=(10, 5))
        style.configure("Treeview", background=entry_bg, fieldbackground=entry_bg, foreground=fg,
                        rowheight=row_height, borderwidth=0)
        style.map("Treeview", background=[('selected', hi)])
        style.configure("Treeview.Heading", background=bg, foreground=fg, relief="flat", padding=(8, 4))
        style.map("Treeview.Heading", background=[('active', hi)])
        style.configure("TEntry", fieldbackground=entry_bg)
        # --- Combobox (dropdown) style ---
        cb_bg = entry_bg
        cb_fg = fg
        # Ensure accent and tab_active_bg are defined before use
        if self.dark_mode.get():
            accent = "#3b82f6"
            tab_active_bg = "#3b82f6"
        else:
            accent = "#1d4ed8"
            tab_active_bg = "#1d4ed8"
        cb_arrow = accent if self.dark_mode.get() else tab_active_bg
        style.element_create("CustomCombobox.field", "from", "clam")
        style.layout("Custom.TCombobox",
            [('Combobox.downarrow', {'side': 'right', 'sticky': ''}),
             ('CustomCombobox.field', {'children': [
                 ('Combobox.padding', {'children': [
                     ('Combobox.textarea', {'sticky': 'nswe'})
                 ], 'sticky': 'nswe'})
             ], 'sticky': 'nswe'})]
        )
        style.configure("Custom.TCombobox",
            fieldbackground=cb_bg,
            background=cb_bg,
            foreground=cb_fg,
            bordercolor=hi,
            lightcolor=hi,
            darkcolor=bg,
            arrowcolor=cb_arrow,
            padding=(8, 6, 28, 6),
            borderwidth=2,
            relief="flat",
            selectbackground=hi,
            selectforeground=cb_fg,
            font=self.uifont
        )
        style.map("Custom.TCombobox",
            fieldbackground=[('readonly', cb_bg)],
            background=[('readonly', cb_bg)],
            foreground=[('readonly', cb_fg)],
            arrowcolor=[('active', cb_arrow), ('!active', cb_arrow)]
        )
        # Notebook (tab) backgrounds and tab text for dark/light
        style.configure("TNotebook", background=bg, borderwidth=0)
        if self.dark_mode.get():
            tab_bg = "#232428"
            tab_fg = "#e6e6e6"
            tab_active_bg = "#3b82f6"
            tab_active_fg = "#fff"
            accent = "#3b82f6"
        else:
            tab_bg = "#e5e7eb"
            tab_fg = "#222"
            tab_active_bg = "#1d4ed8"
            tab_active_fg = "#fff"
            accent = "#1d4ed8"
        style.configure("TNotebook.Tab", background=tab_bg, foreground=tab_fg, padding=(16, 8), borderwidth=0)
        style.map("TNotebook.Tab",
            background=[('selected', tab_active_bg), ('active', hi), ('!active', tab_bg)],
            foreground=[('selected', tab_active_fg), ('active', tab_fg), ('!active', tab_fg)])
        # Accent button for primary actions
        style.configure("Accent.TButton", background=accent, foreground="#ffffff")
        style.map(
            "Accent.TButton",
            background=[('active', accent), ('pressed', tab_active_bg), ('!active', accent), ('hover', tab_active_bg)],
            foreground=[('active', '#fff'), ('pressed', '#fff'), ('!active', '#fff'), ('hover', '#fff')]
        )
        # Muted button for secondary actions
        muted = "#44474a" if self.dark_mode.get() else "#e5e7eb"
        muted_fg = "#e6e6e6" if self.dark_mode.get() else "#222"
        style.configure("Muted.TButton", background=muted, foreground=muted_fg)
        style.map(
            "Muted.TButton",
            background=[('active', hi), ('pressed', tab_active_bg), ('!active', muted), ('hover', hi)],
            foreground=[('active', muted_fg), ('pressed', muted_fg), ('!active', muted_fg), ('hover', muted_fg)]
        )
        style.configure("Subtle.TLabel", background=bg, foreground=subtle_fg)

        # Panel backgrounds (frames, labelframes)
        style.configure("TFrame", background=bg)
        style.configure("TLabelframe", background=bg)
        style.configure("TLabelframe.Label", background=bg, foreground=fg)

        if hasattr(self, "canvas"):
            self.canvas.configure(bg=canvas_bg)
        if getattr(self, "pg_preview_canvases", None):
            for canvas in self.pg_preview_canvases.values():
                try:
                    canvas.configure(bg=canvas_bg)
                except Exception:
                    continue
        self.uifont.configure(size=self.ui_font_size.get())
        self.monofont.configure(size=max(9, self.ui_font_size.get()))
        self.smallfont.configure(size=max(8, self.ui_font_size.get() - 1))
        if hasattr(self, "text_rvmat"):
            try:
                self.text_rvmat.configure(font=self.monofont, bg=entry_bg, fg=fg,
                                          insertbackground=fg, selectbackground=hi,
                                          selectforeground=fg, highlightbackground=bg,
                                          highlightcolor=bg, relief=tk.FLAT, borderwidth=0)
            except Exception:
                pass
        if hasattr(self, "mk_preview"):
            try:
                self.mk_preview.configure(font=self.monofont, bg=entry_bg, fg=fg,
                                          insertbackground=fg, selectbackground=hi,
                                          selectforeground=fg, highlightbackground=bg,
                                          highlightcolor=bg, relief=tk.FLAT, borderwidth=0)
            except Exception:
                pass
        if hasattr(self, "_listboxes"):
            for lb in self._listboxes:
                try:
                    lb.configure(bg=entry_bg, fg=fg, selectbackground=hi, selectforeground=fg,
                                 highlightbackground=bg, highlightcolor=bg, relief=tk.FLAT,
                                 borderwidth=0, activestyle='none', font=self.uifont)
                except Exception:
                    continue
        if hasattr(self, "fav_tree"):
            accent_paa = "#7cc6ff" if self.dark_mode.get() else "#0a74da"
            accent_rv = "#ffb98a" if self.dark_mode.get() else "#cc5a00"
            self.fav_tree.tag_configure("PAA", foreground=accent_paa)
            self.fav_tree.tag_configure("RVMAT", foreground=accent_rv)

    def _nudge_font(self, delta: int):
        try:
            new_size = int(self.ui_font_size.get()) + int(delta)
            new_size = max(8, min(20, new_size))
            self.ui_font_size.set(new_size)
            self._apply_theme()
        except Exception:
            pass

    def _reset_layout(self):
        try:
            # Reset sash positions to defaults and refresh
            self.settings["paa_split"] = None
            self.settings.pop("rv_split", None)
            self.settings.pop("rv_stack_sashes", None)
            self.settings.pop("rv_detail_split", None)
            self._sashes_applied = False
            self.after(10, self._apply_initial_layout)
        except Exception:
            pass

    # -------- UI (splitters + layout) --------
    def _build_ui(self):
        # Load icons for toolbar buttons
        icon_dir = os.path.join(os.path.dirname(__file__), "icons")
        self._icons = IconStore(icon_dir)
        # (Removed top-level Advanced buttons/menu; moved tools into dedicated tabs)
        self._listboxes = []
        # Menubar
        try:
            menubar = tk.Menu(self)
            # File menu
            file_menu = tk.Menu(menubar, tearoff=0)
            file_menu.add_command(label="Open Folder…", command=self.choose_folder)
            file_menu.add_separator()
            file_menu.add_command(label="Exit", command=self._on_close)
            menubar.add_cascade(label="File", menu=file_menu)
            # View menu
            view_menu = tk.Menu(menubar, tearoff=0)
            view_menu.add_checkbutton(label="Dark Mode", onvalue=True, offvalue=False, variable=self.dark_mode, command=self._on_theme_toggle)
            view_menu.add_separator()
            view_menu.add_command(label="Increase Font Size", command=lambda: self._nudge_font(+1))
            view_menu.add_command(label="Decrease Font Size", command=lambda: self._nudge_font(-1))
            view_menu.add_separator()
            view_menu.add_command(label="Reset Layout", command=self._reset_layout)
            menubar.add_cascade(label="View", menu=view_menu)
            # Help menu
            help_menu = tk.Menu(menubar, tearoff=0)
            help_menu.add_command(label="About", command=lambda: messagebox.showinfo("About", "Texture / RVMAT Browser Pro\nby Mark\nDayZ tooling helpers"))
            menubar.add_cascade(label="Help", menu=help_menu)
            self.config(menu=menubar)
        except Exception:
            pass
        # Top bar
        top = ttk.Frame(self, padding=6); top.pack(side=tk.TOP, fill=tk.X)
        self.folder_var = tk.StringVar()
        ttk.Label(top, text="Folder:", font=self.uifont).pack(side=tk.LEFT)
        self.entry = ttk.Entry(top, textvariable=self.folder_var, width=60, font=self.uifont)
        self.entry.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        add_tooltip(self.entry, "Folder to scan (root of your unpacked DayZ data or mod)")
        ttk.Button(top, text="Browse…", command=self.choose_folder, image=self._icons.get("open"), compound=tk.LEFT).pack(side=tk.LEFT, padx=4)
        self.btn_scan = ttk.Button(top, text="Scan", style="Accent.TButton", command=self.scan_now, image=self._icons.get("export"), compound=tk.LEFT)
        self.btn_scan.pack(side=tk.LEFT, padx=4)
        add_tooltip(self.btn_scan, "Scan the selected folder for .paa and .rvmat files")

        ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X)

        # Toolbar 2
        bar2 = ttk.Frame(self, padding=(6,6,6,0)); bar2.pack(side=tk.TOP, fill=tk.X)
        self.selected_path_var = tk.StringVar()
        ttk.Label(bar2, text="Selected:", font=self.uifont).pack(side=tk.LEFT)
        self.entry_selected = ttk.Entry(bar2, textvariable=self.selected_path_var, width=50, font=self.uifont)
        self.entry_selected.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        add_tooltip(self.entry_selected, "The currently selected file path")
        ttk.Button(bar2, text="Copy path", command=self.copy_selected_to_clipboard, image=self._icons.get("save"), compound=tk.LEFT).pack(side=tk.LEFT, padx=(0,8))
        ttk.Checkbutton(bar2, text="Dark", variable=self.dark_mode, command=self._on_theme_toggle).pack(side=tk.LEFT, padx=8)
        ttk.Label(bar2, text="Font size:", font=self.uifont).pack(side=tk.LEFT, padx=(10,2))
        self.font_scale = ttk.Scale(bar2, from_=8, to=18, value=self.ui_font_size.get(), command=self._on_font_size_change)
        self.font_scale.pack(side=tk.LEFT, padx=4, fill=tk.X)
        add_tooltip(self.font_scale, "Adjust UI font size")

        # Global search
        search_bar = ttk.Frame(self, padding=(6,6,6,6)); search_bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(search_bar, text="Search:", font=self.uifont).pack(side=tk.LEFT)
        self.global_search_var = tk.StringVar()
        self.global_search_var.trace_add('write', self._on_global_search_change)
        self.global_entry = ttk.Entry(search_bar, textvariable=self.global_search_var, font=self.uifont)
        self.global_entry.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        add_tooltip(self.global_entry, "Search across filenames in all tabs")
        ttk.Button(search_bar, text="Clear", command=lambda: self.global_search_var.set("")).pack(side=tk.LEFT)

        # Main content notebook
        content = ttk.Frame(self, padding=(6, 0, 6, 6))
        content.pack(fill=tk.BOTH, expand=True)
        self.left_notebook = ttk.Notebook(content)
        self.left_notebook.pack(fill=tk.BOTH, expand=True)

        # PAA tab
        tab_paa = ttk.Frame(self.left_notebook)
        filter_frame_paa = ttk.Frame(tab_paa); filter_frame_paa.pack(fill=tk.X, padx=6, pady=(6,0))
        ttk.Label(filter_frame_paa, text="Filter PAA:", font=self.uifont).pack(side=tk.LEFT)
        self.paa_filter_var = tk.StringVar(); self.paa_filter_var.trace_add('write', self._on_paa_filter_change)
        ttk.Entry(filter_frame_paa, textvariable=self.paa_filter_var, font=self.uifont)\
            .pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        ttk.Button(filter_frame_paa, text="Clear", command=lambda: self.paa_filter_var.set("")).pack(side=tk.LEFT)
        paa_split = ttk.PanedWindow(tab_paa, orient=tk.HORIZONTAL)
        self.paa_split = paa_split
        paa_split.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        paa_left = ttk.Frame(paa_split)
        accent_paa = "#7cc6ff"
        ttk.Label(paa_left, text=".paa files (folder tree)", font=self.uifont, foreground=accent_paa).pack(anchor='w')
        tree_wrap = ttk.Frame(paa_left)
        tree_wrap.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.paa_tree = ttk.Treeview(tree_wrap, show='tree')
        self.paa_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sc_paa = ttk.Scrollbar(tree_wrap, orient=tk.VERTICAL, command=self.paa_tree.yview)
        self.paa_tree.configure(yscrollcommand=sc_paa.set)
        sc_paa.pack(side=tk.RIGHT, fill=tk.Y)
        self.paa_tree.bind('<<TreeviewSelect>>', self.on_select_paa_tree)
        self.paa_tree.bind('<Double-1>', self._on_double_click_tree)
        for ev in ("<Button-3>", "<Button-2>", "<Control-Button-1>"):
            self.paa_tree.bind(ev, self._on_right_click_tree)
        add_tooltip(self.paa_tree, "PAA folder tree. Double-click to open. Right-click for actions.")
        paa_split.add(paa_left)
        set_pane(paa_split, paa_left, weight=1, minsize=260)

        preview_frame = ttk.Frame(paa_split, padding=(12, 6, 6, 6))
        self.preview_frame = preview_frame
        top_preview_bar = ttk.Frame(preview_frame)
        top_preview_bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(top_preview_bar, text="PNG Preview (companion to selected PAA)", font=self.uifont).pack(side=tk.LEFT)
        self.zoom_label = ttk.Label(top_preview_bar, text="Zoom: 100%", font=self.uifont)
        self.zoom_label.pack(side=tk.RIGHT, padx=6)
        ttk.Button(top_preview_bar, text="Fit", command=self._preview_fit).pack(side=tk.RIGHT, padx=2)
        ttk.Button(top_preview_bar, text="1:1", command=self._preview_one_to_one).pack(side=tk.RIGHT, padx=2)
        self.canvas = tk.Canvas(preview_frame, bg="#222", height=420, cursor="tcross", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        add_tooltip(self.canvas, "Image preview. Scroll to zoom, drag to pan. Use 1:1 / Fit buttons.")
        paa_split.add(preview_frame)
        set_pane(paa_split, preview_frame, weight=2, minsize=320)

        self._orig_image = None; self._img_tk = None
        self._zoom_mode = 'fit'; self._scale = 1.0
        self._pan_start = None; self._pan_offset = [0, 0]
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.bind(ev, self._on_canvas_scroll)
        self.canvas.bind("<Configure>", lambda e: self._redraw_preview())

        self.left_notebook.add(tab_paa, text=".PAA")
        self._paa_tree_paths = {}

        # RVMAT tab - Simple 3-section grid layout
        tab_rv = ttk.Frame(self.left_notebook)
        filter_frame_rv = ttk.Frame(tab_rv); filter_frame_rv.pack(fill=tk.X, padx=6, pady=(6,0))
        accent_rv = "#7cc6ff"
        ttk.Label(filter_frame_rv, text="Filter RVMAT:", font=self.uifont, foreground=accent_rv).pack(side=tk.LEFT)
        self.rv_filter_var = tk.StringVar(); self.rv_filter_var.trace_add('write', self._on_rv_filter_change)
        ttk.Entry(filter_frame_rv, textvariable=self.rv_filter_var, font=self.uifont)\
            .pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        ttk.Button(filter_frame_rv, text="Clear", command=lambda: self.rv_filter_var.set("")).pack(side=tk.LEFT)
        
        # Main content area using grid
        rv_body = ttk.Frame(tab_rv)
        rv_body.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        rv_body.grid_columnconfigure(0, weight=2, minsize=250)  # Left: RVMAT list
        rv_body.grid_columnconfigure(1, weight=3, minsize=350)  # Right: Preview + refs
        rv_body.grid_rowconfigure(0, weight=1)

        # Left: RVMAT list
        left_frame = ttk.LabelFrame(rv_body, text="RVMAT files", padding=8)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 3))
        left_frame.grid_rowconfigure(0, weight=1)
        left_frame.grid_columnconfigure(0, weight=1)
        
        list_wrap = ttk.Frame(left_frame)
        list_wrap.grid(row=0, column=0, sticky="nsew")
        list_wrap.grid_rowconfigure(0, weight=1)
        list_wrap.grid_columnconfigure(0, weight=1)
        
        self.list_rvmat = tk.Listbox(list_wrap, exportselection=False, font=self.uifont)
        self.list_rvmat.grid(row=0, column=0, sticky="nsew")
        sc_rv = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=self.list_rvmat.yview)
        self.list_rvmat.configure(yscrollcommand=sc_rv.set)
        sc_rv.grid(row=0, column=1, sticky="ns")
        
        self._listboxes.append(self.list_rvmat)
        self.list_rvmat.bind("<<ListboxSelect>>", self.on_select_rvmat)
        self.list_rvmat.bind("<Double-1>", self._on_double_click_rvlist)
        for ev in ("<Button-3>", "<Button-2>", "<Control-Button-1>"):
            self.list_rvmat.bind(ev, self._on_right_click_rvlist)
        add_tooltip(self.list_rvmat, "RVMAT files. Double-click to open. Right-click for actions.")

        # Right: Preview and references in vertical layout
        right_frame = ttk.Frame(rv_body)
        right_frame.grid(row=0, column=1, sticky="nsew", padx=(3, 0))
        right_frame.grid_rowconfigure(0, weight=2)  # Preview gets 2/3
        right_frame.grid_rowconfigure(1, weight=1)  # Refs get 1/3
        right_frame.grid_columnconfigure(0, weight=1)

        # Preview section (top right)
        preview_frame = ttk.LabelFrame(right_frame, text="RVMAT preview", padding=8)
        preview_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 3))
        preview_frame.grid_rowconfigure(1, weight=1)
        preview_frame.grid_columnconfigure(0, weight=1)
        
        # Preview header with copy button
        preview_hdr = ttk.Frame(preview_frame)
        preview_hdr.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        preview_hdr.grid_columnconfigure(0, weight=1)
        btn_copy = ttk.Button(preview_hdr, text="Copy Text", style="Muted.TButton", command=lambda: self._copy_widget_text(self.text_rvmat))
        add_tooltip(btn_copy, "Copy the current rvmat text to clipboard")
        btn_copy.pack(side=tk.RIGHT)
        
        # Preview text area
        text_wrap = ttk.Frame(preview_frame)
        text_wrap.grid(row=1, column=0, sticky="nsew")
        text_wrap.grid_rowconfigure(0, weight=1)
        text_wrap.grid_columnconfigure(0, weight=1)
        
        self.text_rvmat = tk.Text(text_wrap, wrap='none', font=self.monofont, undo=False)
        self.text_rvmat.grid(row=0, column=0, sticky="nsew")
        yscroll = ttk.Scrollbar(text_wrap, orient=tk.VERTICAL, command=self.text_rvmat.yview)
        self.text_rvmat.configure(yscrollcommand=yscroll.set)
        yscroll.grid(row=0, column=1, sticky="ns")
        add_tooltip(self.text_rvmat, "RVMat text preview. Copy or edit before saving from Maker.")

        # References section (bottom right)
        refs_frame = ttk.LabelFrame(right_frame, text="PAA references", padding=8)
        refs_frame.grid(row=1, column=0, sticky="nsew", pady=(3, 0))
        refs_frame.grid_rowconfigure(0, weight=1)
        refs_frame.grid_columnconfigure(0, weight=1)
        
        refs_wrap = ttk.Frame(refs_frame)
        refs_wrap.grid(row=0, column=0, sticky="nsew")
        refs_wrap.grid_rowconfigure(0, weight=1)
        refs_wrap.grid_columnconfigure(0, weight=1)
        
        self.list_rvmat_refs = tk.Listbox(refs_wrap, exportselection=False, font=self.uifont)
        self.list_rvmat_refs.grid(row=0, column=0, sticky="nsew")
        sc_refs = ttk.Scrollbar(refs_wrap, orient=tk.VERTICAL, command=self.list_rvmat_refs.yview)
        self.list_rvmat_refs.configure(yscrollcommand=sc_refs.set)
        sc_refs.grid(row=0, column=1, sticky="ns")
        
        self._listboxes.append(self.list_rvmat_refs)
        self.list_rvmat_refs.bind("<<ListboxSelect>>", self.on_select_rvmat_ref)
        self.list_rvmat_refs.bind("<Double-1>", self._on_double_click_rvref)
        for ev in ("<Button-3>", "<Button-2>", "<Control-Button-1>"):
            self.list_rvmat_refs.bind(ev, self._on_right_click_rvref)
        add_tooltip(self.list_rvmat_refs, "PAA references found in the selected rvmat.")

        self.left_notebook.add(tab_rv, text=".RVMATs")

        # Favorites tab
        tab_fav = ttk.Frame(self.left_notebook)
        fav_header = ttk.Frame(tab_fav)
        fav_header.pack(fill=tk.X, padx=6, pady=(6, 0))
        ttk.Label(fav_header, text="Favorites", font=self.uifont).pack(side=tk.LEFT)
        ttk.Label(
            fav_header,
            text="Pinned .paa and .rvmat entries",
            style="Subtle.TLabel",
            font=self.smallfont,
        ).pack(side=tk.LEFT, padx=8)
        fav_holder = ttk.Frame(tab_fav)
        fav_holder.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        columns = ("type", "name", "folder")
        self.fav_tree = ttk.Treeview(fav_holder, columns=columns, show="headings", selectmode="browse")
        self.fav_tree.heading("type", text="Type")
        self.fav_tree.heading("name", text="Name")
        self.fav_tree.heading("folder", text="Folder")
        self.fav_tree.column("type", width=70, anchor=tk.CENTER, stretch=False)
        self.fav_tree.column("name", width=220, anchor=tk.W)
        self.fav_tree.column("folder", width=320, anchor=tk.W)
        self.fav_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sc_fv = ttk.Scrollbar(fav_holder, orient=tk.VERTICAL, command=self.fav_tree.yview)
        sc_fv.pack(side=tk.RIGHT, fill=tk.Y)
        self.fav_tree.configure(yscrollcommand=sc_fv.set)
        sc_fvh = ttk.Scrollbar(tab_fav, orient=tk.HORIZONTAL, command=self.fav_tree.xview)
        sc_fvh.pack(fill=tk.X, padx=6, pady=(0, 6))
        self.fav_tree.configure(xscrollcommand=sc_fvh.set)
        self.fav_tree.bind("<<TreeviewSelect>>", self.on_select_favorite)
        self.fav_tree.bind("<Double-1>", self._on_double_click_fav)
        for ev in ("<Button-3>", "<Button-2>", "<Control-Button-1>"):
            self.fav_tree.bind(ev, self._on_right_click_fav)
        self.left_notebook.add(tab_fav, text="Favorites")
        self._favorite_items = {}
        add_tooltip(self.fav_tree, "Pinned items. Double-click to open. Right-click for actions.")

        # RVMat Maker tab (visual overhaul)
        tab_maker = ttk.Frame(self.left_notebook)
        frm = ttk.Frame(tab_maker, padding=12)
        frm.pack(fill=tk.BOTH, expand=True)

        # --- Input group ---
        input_group = ttk.LabelFrame(frm, text="Input")
        input_group.configure(labelwidget=ttk.Label(input_group, text="Input", font=self.headerfont))
        input_group.pack(fill=tk.X, padx=4, pady=(0, 12))
        row = ttk.Frame(input_group)
        row.pack(fill=tk.X, pady=(8, 6))
        ttk.Label(row, text="Texture dir:", font=self.uifont).pack(side=tk.LEFT)
        self.mk_texdir = tk.StringVar()
        ttk.Entry(row, textvariable=self.mk_texdir, font=self.uifont).pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        ttk.Button(row, text="Browse…", command=lambda: self._mk_browse_dir(self.mk_texdir), image=self._icons.get("open"), compound=tk.LEFT).pack(side=tk.LEFT)

        row = ttk.Frame(input_group)
        row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row, text="Base name:", font=self.uifont).pack(side=tk.LEFT)
        self.mk_basename = tk.StringVar()
        ttk.Entry(row, textvariable=self.mk_basename, font=self.uifont, width=24).pack(side=tk.LEFT, padx=6)

        row = ttk.Frame(input_group)
        row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row, text="Preset:", font=self.uifont).pack(side=tk.LEFT)
        self.mk_preset = tk.StringVar(value=list(RV_PRESETS.keys())[0])
        cb_preset = ttk.Combobox(row, textvariable=self.mk_preset, values=list(RV_PRESETS.keys()), state="readonly", width=24, style="Custom.TCombobox")
        add_tooltip(cb_preset, "Choose a PBR preset for typical material values")
        cb_preset.pack(side=tk.LEFT, padx=6)
        try:
            self.mk_preset.trace_add('write', lambda *_: self._mk_live_update())
        except Exception:
            pass

        input_actions = ttk.Frame(input_group)
        input_actions.pack(fill=tk.X, pady=(4, 6))
        btn_from_sel = ttk.Button(input_actions, text="← From selected file", command=self._mk_fill_from_selected, image=self._icons.get("open"), compound=tk.LEFT)
        add_tooltip(btn_from_sel, "Fill fields from the currently selected .rvmat or .paa")
        btn_from_sel.pack(side=tk.LEFT)
        btn_check = ttk.Button(input_actions, text="Check maps", command=self._mk_check_maps, image=self._icons.get("export"), compound=tk.LEFT)
        add_tooltip(btn_check, "Scan for _co/_nohq/_as/_smdi files for this texture base")
        btn_check.pack(side=tk.LEFT, padx=6)

        # --- PBR Options group ---
        pbr_group = ttk.LabelFrame(frm, text="PBR Options")
        pbr_group.configure(labelwidget=ttk.Label(pbr_group, text="PBR Options", font=self.headerfont))
        pbr_group.pack(fill=tk.X, padx=4, pady=(0, 12))
        opts1 = ttk.Frame(pbr_group); opts1.pack(fill=tk.X, pady=2)
        self.mk_use_est = tk.BooleanVar(value=True)
        self.mk_as_uv2 = tk.BooleanVar(value=False)
        self.mk_rough = tk.DoubleVar(value=0.5)
        self.mk_metal = tk.DoubleVar(value=0.0)
        self.mk_ior = tk.DoubleVar(value=1.5)
        self.mk_live = tk.BooleanVar(value=True)
        c_use_est = ttk.Checkbutton(opts1, text="Use map estimates (SMDI)", variable=self.mk_use_est, command=self._mk_live_update)
        c_use_est.pack(side=tk.LEFT)
        add_tooltip(c_use_est, "Derive roughness/metal hints from SMDI channel values")
        c_as_uv2 = ttk.Checkbutton(opts1, text="AS uses UV set 2 (tex1)", variable=self.mk_as_uv2, command=self._mk_live_update)
        c_as_uv2.pack(side=tk.LEFT, padx=8)
        add_tooltip(c_as_uv2, "Use secondary UV set for ambient shadow map (tex1)")
        c_live = ttk.Checkbutton(opts1, text="Live preview", variable=self.mk_live)
        c_live.pack(side=tk.LEFT, padx=8)
        add_tooltip(c_live, "Automatically regenerate the rvmat text when values change")

        # Sliders/entries (aligned)
        rowp = ttk.Frame(pbr_group)
        rowp.pack(fill=tk.X, pady=2)
        ttk.Label(rowp, text="Roughness", width=10, anchor='w').grid(row=0, column=0, sticky='w', padx=(0,4))
        self.mk_rough_scale = tk.Scale(rowp, from_=0.01, to=0.99, resolution=0.01, orient=tk.HORIZONTAL,
            variable=self.mk_rough, length=180,
            command=lambda _=None: (self._mk_live_update() if self.mk_live.get() else None))
        self.mk_rough_scale.grid(row=0, column=1, sticky='ew', padx=4)
        add_tooltip(self.mk_rough_scale, "Surface microfacet roughness (0=mirror, 1=matte)")
        self.mk_rough_readout = ttk.Label(rowp, text=f"{self.mk_rough.get():.2f}", width=5, anchor='e')
        self.mk_rough_readout.grid(row=0, column=2, sticky='e', padx=(4,0))
        ttk.Label(rowp, text="Metalness", width=10, anchor='w').grid(row=1, column=0, sticky='w', padx=(0,4))
        self.mk_metal_scale = tk.Scale(rowp, from_=0.0, to=1.0, resolution=0.01, orient=tk.HORIZONTAL,
            variable=self.mk_metal, length=160,
            command=lambda _=None: (self._mk_live_update() if self.mk_live.get() else None))
        self.mk_metal_scale.grid(row=1, column=1, sticky='ew', padx=4)
        add_tooltip(self.mk_metal_scale, "Metalness (0=dielectric, 1=metal)")
        self.mk_metal_readout = ttk.Label(rowp, text=f"{self.mk_metal.get():.2f}", width=5, anchor='e')
        self.mk_metal_readout.grid(row=1, column=2, sticky='e', padx=(4,0))
        rowp.columnconfigure(1, weight=1)
        # Initialize readouts
        try:
            self._mk_update_readouts()
        except Exception:
            pass
        rowp2 = ttk.Frame(pbr_group); rowp2.pack(fill=tk.X, pady=2)
        ttk.Label(rowp2, text="IOR", width=10, anchor='w').pack(side=tk.LEFT)
        self.mk_ior_entry = ttk.Entry(rowp2, width=8)
        self.mk_ior_entry.insert(0, "1.5")
        self.mk_ior_entry.pack(side=tk.LEFT, padx=6)
        self.mk_ior_entry.bind("<KeyRelease>", lambda _e: self._mk_on_ior_change())
        add_tooltip(self.mk_ior_entry, "Index of refraction (1.0-2.5 typical)")
        btn_reset_preset = ttk.Button(rowp2, text="Reset to Preset", command=self._mk_reset_to_preset, image=self._icons.get("reset"), compound=tk.LEFT)
        add_tooltip(btn_reset_preset, "Restore roughness/metal/IOR from the selected preset")
        btn_reset_preset.pack(side=tk.LEFT, padx=8)
        # Readouts update on value changes
        try:
            self.mk_rough.trace_add('write', lambda *_: self._mk_update_readouts())
            self.mk_metal.trace_add('write', lambda *_: self._mk_update_readouts())
        except Exception:
            pass

        # --- Output group ---
        output_group = ttk.LabelFrame(frm, text="Output")
        output_group.configure(labelwidget=ttk.Label(output_group, text="Output", font=self.headerfont))
        output_group.pack(fill=tk.X, padx=4, pady=(0, 12))
        row = ttk.Frame(output_group)
        row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row, text="Output .rvmat:", font=self.uifont).pack(side=tk.LEFT)
        self.mk_out = tk.StringVar()
        ttk.Entry(row, textvariable=self.mk_out, font=self.uifont).pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        ttk.Button(row, text="Browse…", command=lambda: self._mk_browse_file(self.mk_out), image=self._icons.get("save"), compound=tk.LEFT).pack(side=tk.LEFT)

        btns = ttk.Frame(output_group)
        btns.pack(fill=tk.X, pady=(4, 8))
        btn_gen = ttk.Button(btns, text="Generate", style="Accent.TButton", command=self._mk_generate, image=self._icons.get("export"), compound=tk.LEFT)
        add_tooltip(btn_gen, "Generate rvmat text and write it to the output path")
        btn_gen.pack(side=tk.RIGHT)

        # --- Preview group ---
        preview_group = ttk.LabelFrame(frm, text="Preview")
        preview_group.configure(labelwidget=ttk.Label(preview_group, text="Preview (editable before save)", font=self.headerfont))
        preview_group.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 8))
        prev_tools = ttk.Frame(preview_group)
        prev_tools.pack(fill=tk.X, pady=(0, 2))
        btn_refresh = ttk.Button(prev_tools, text="Refresh Preview", command=self._mk_live_update, image=self._icons.get("reset"), compound=tk.LEFT)
        add_tooltip(btn_refresh, "Regenerate preview without saving")
        btn_refresh.pack(side=tk.LEFT)
        self.mk_preview = tk.Text(preview_group, wrap="none", height=12, font=self.monofont)
        self.mk_preview.pack(fill=tk.BOTH, expand=True)

        self.left_notebook.add(tab_maker, text="RVMat Maker")
        self.tab_maker = tab_maker

        # --- Status bar at bottom ---
        if hasattr(self, 'status_bar') and self.status_bar:
            self.status_bar.destroy()
        self.status_bar = ttk.Frame(self, padding=6)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(self.status_bar, textvariable=self.status_var, font=self.uifont).pack(side=tk.LEFT)

        # SMDI Maker tab (was Spec/Gloss)
        tab_pg = ttk.Frame(self.left_notebook)
        self._build_pg_tab(tab_pg)
        self.left_notebook.add(tab_pg, text="SMDI Maker")
        self.tab_pg = tab_pg

        # Normal Map Maker tab
        tab_normal = ttk.Frame(self.left_notebook)
        self._build_normal_tab(tab_normal)
        self.left_notebook.add(tab_normal, text="Normal Maker")
        self.tab_normal = tab_normal

        # Tooltips for left notebook tabs
        left_tab_tips = [
            "Browse and filter .paa files in the folder tree.",
            "View and filter discovered .rvmat files.",
            "Manage your pinned favorites for quick access.",
            "Design and export DayZ-style RVMat files.",
            "Generate SMDI maps with advanced controls.",
            "Generate normal maps from heightmap textures."
        ]
        self._left_notebook_tooltip = NotebookToolTip(self.left_notebook, left_tab_tips)

        # Bottom status
        bbar = ttk.Frame(self, padding=6); bbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.counters_var = tk.StringVar(value="PAA 0 | RVMAT 0")
        ttk.Label(bbar, textvariable=self.counters_var, font=self.uifont).pack(side=tk.RIGHT, padx=10)
        self.status_var = tk.StringVar(value="Select a folder and click Scan.")
        ttk.Label(bbar, textvariable=self.status_var).pack(side=tk.RIGHT)

        # Context menu + shortcuts
        self._ctx_idx_mk = None
        self._make_context_menu()
        self.bind_all("<Control-f>", lambda e: (self.global_entry.focus_set(), "break"))
        self.bind_all("<Control-c>", lambda e: (self.copy_selected_to_clipboard(), "break"))

    def _apply_initial_layout(self):
        if getattr(self, "_sashes_applied", False):
            return
        self._sashes_applied = True
        try:
            self.update_idletasks()
            if hasattr(self, "paa_split"):
                try:
                    default_pos = int(max(self.paa_split.winfo_width(), 600) * 0.55)
                    saved = self.settings.get("paa_split")
                    self.paa_split.sashpos(0, int(saved) if saved is not None else default_pos)
                except Exception:
                    pass
        except Exception:
            pass

    # -------- Specular / Gloss Generator UI --------
    def _build_pg_tab(self, tab):

        self.pg_preset_buttons.clear()
        self.pg_resolution_buttons.clear()
        self.pg_export_vars.clear()
        self.pg_preview_canvases.clear()
        self.pg_slider_value_labels.clear()

        container = ttk.Frame(tab, padding=6)
        container.pack(fill=tk.BOTH, expand=True)
        container.columnconfigure(0, weight=1)
        container.columnconfigure(1, weight=1)
        container.columnconfigure(2, weight=1)
        container.rowconfigure(0, weight=1)

        # Left panel --------------------------------------------------
        left = ttk.Frame(container)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        # --- Input group ---
        input_group = ttk.LabelFrame(left, text="Input")
        input_group.configure(labelwidget=ttk.Label(input_group, text="Input", font=self.headerfont))
        input_group.pack(fill=tk.X, padx=4, pady=(0, 12))
        load_frame = ttk.Frame(input_group)
        load_frame.pack(fill=tk.X, padx=6, pady=(10, 8))
        btn_add = ttk.Button(load_frame, text="Add images…", style="Accent.TButton", command=self._pg_select_files)
        btn_add.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 8))
        add_tooltip(btn_add, "Add one or more images to process into SMDI maps.")
        btn_use_selected = ttk.Button(load_frame, text="Use Selected Image", style="Muted.TButton", command=self._pg_use_selected_image)
        btn_use_selected.pack(side=tk.LEFT, padx=(0, 8))
        add_tooltip(btn_use_selected, "Add the currently selected image from the main file list as SMDI input.")
        btn_clear = ttk.Button(load_frame, text="Clear", style="Muted.TButton", command=self._pg_clear_images)
        btn_clear.pack(side=tk.LEFT, padx=(0, 0))
        add_tooltip(btn_clear, "Remove all loaded images from the list.")

        file_select = ttk.Frame(input_group)
        file_select.pack(fill=tk.X, padx=6, pady=(0, 10))
        ttk.Label(file_select, text="Active file:", font=self.smallfont).pack(anchor="w", pady=(0, 2))
        self.pg_file_combo = ttk.Combobox(file_select, textvariable=self.pg_file_var, state="readonly", style="Custom.TCombobox")
        self.pg_file_combo.pack(fill=tk.X, pady=(2, 0))
        self.pg_file_combo.bind("<<ComboboxSelected>>", self._pg_on_select_image)
        add_tooltip(self.pg_file_combo, "Select the active image for preview and processing.")

        lbl_selected = ttk.Label(input_group, textvariable=self.pg_selected_name, style="Subtle.TLabel", font=self.smallfont, wraplength=240, justify="left")
        lbl_selected.pack(fill=tk.X, padx=6, pady=(6, 10))
        add_tooltip(lbl_selected, "Currently selected image file.")

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=2)

        # --- Stats group ---
        stats_group = ttk.LabelFrame(left, text="Stats")
        stats_group.configure(labelwidget=ttk.Label(stats_group, text="Stats", font=self.headerfont))
        stats_group.pack(fill=tk.X, padx=4, pady=(0, 12))
        stats = [
            ("files", "Files"),
            ("processed", "Done"),
            ("avg_time", "Avg time"),
            ("total_size", "Size"),
        ]
        stats_frame = ttk.Frame(stats_group)
        stats_frame.pack(fill=tk.X, padx=6, pady=(8, 8))
        for idx, (key, label) in enumerate(stats):
            cell = ttk.Frame(stats_frame, padding=6)
            cell.grid(row=0, column=idx, sticky="nsew", padx=2, pady=2)
            val_lbl = ttk.Label(cell, textvariable=self.pg_stats_vars[key], font=self.uifont, anchor="center")
            val_lbl.pack()
            add_tooltip(val_lbl, f"{label} for loaded images.")
            lbl = ttk.Label(cell, text=label, style="Subtle.TLabel", font=self.smallfont)
            lbl.pack()
            stats_frame.columnconfigure(idx, weight=1)

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=2)

        # --- Output Resolution group ---
        res_frame = ttk.LabelFrame(left, text="Output Resolution")
        res_frame.configure(labelwidget=ttk.Label(res_frame, text="Output Resolution", font=self.headerfont))
        res_frame.pack(fill=tk.X, padx=4, pady=(0, 12))
        res_frame.columnconfigure(0, weight=1)
        res_frame.columnconfigure(1, weight=1)
        res_frame.columnconfigure(2, weight=1)
        texts = {512: "512px", 1024: "1K", 2048: "2K", 4096: "4K", -1: "Original"}
        for idx, value in enumerate(PG_RES_OPTIONS):
            rb = ttk.Radiobutton(res_frame, text=texts.get(value, str(value)), variable=self.pg_resolution, value=value, command=self._pg_on_resolution_change)
            row = idx // 3
            col = idx % 3
            rb.grid(row=row, column=col, sticky="ew", padx=3, pady=3)
            add_tooltip(rb, f"Set output resolution to {texts.get(value, str(value))}.")
            self.pg_resolution_buttons.append(rb)
        btn_custom = ttk.Button(res_frame, text="Custom…", style="Muted.TButton", command=self._pg_set_custom_resolution)
        btn_custom.grid(row=2, column=0, columnspan=3, sticky="ew", padx=3, pady=(3, 0))
        add_tooltip(btn_custom, "Set a custom output resolution.")
        lbl_res = ttk.Label(res_frame, textvariable=self.pg_stats_vars["resolution"], style="Subtle.TLabel", font=self.smallfont)
        lbl_res.grid(row=3, column=0, columnspan=3, pady=(4, 0))
        add_tooltip(lbl_res, "Current output resolution.")

        # --- Presets group ---
        preset_frame = ttk.LabelFrame(left, text="Presets")
        preset_frame.configure(labelwidget=ttk.Label(preset_frame, text="Presets", font=self.headerfont))
        preset_frame.pack(fill=tk.X, padx=4, pady=(0, 12))
        preset_keys = list(PG_MATERIAL_PRESETS.keys())
        for idx, key in enumerate(preset_keys):
            btn = ttk.Button(preset_frame, text=key.capitalize(), style="Muted.TButton", command=lambda k=key: self._pg_apply_preset(k))
            btn.grid(row=idx // 2, column=idx % 2, sticky="ew", padx=3, pady=3)
            add_tooltip(btn, f"Apply the '{key}' preset for typical SMDI values.")
            self.pg_preset_buttons.append((key, btn))
        preset_frame.columnconfigure(0, weight=1)
        preset_frame.columnconfigure(1, weight=1)

        # --- Algorithm group ---
        algo_frame = ttk.LabelFrame(left, text="Algorithm")
        algo_frame.configure(labelwidget=ttk.Label(algo_frame, text="Algorithm", font=self.headerfont))
        algo_frame.pack(fill=tk.X, padx=4, pady=(0, 12))
        algo_labels = [label for _, label in PG_ALGORITHMS]
        self.pg_algorithm_combo = ttk.Combobox(algo_frame, values=algo_labels, state="readonly", style="Custom.TCombobox")
        self.pg_algorithm_combo.pack(fill=tk.X, pady=(4, 0))
        self.pg_algorithm_combo.bind("<<ComboboxSelected>>", self._pg_on_algorithm_change)
        self.pg_algorithm_combo.current(0)
        add_tooltip(self.pg_algorithm_combo, "Choose the algorithm for SMDI generation.")

        # Center panel ------------------------------------------------
        center = ttk.Frame(container)
        center.grid(row=0, column=1, sticky="nsew", padx=6)
        center.rowconfigure((0, 1), weight=1)
        center.columnconfigure((0, 1), weight=1)

        preview_titles = [
            ("source", "Source Albedo"),
            ("spec", "Specular Map"),
            ("gloss", "Gloss Map"),
            ("smdi", "SMDI Combined"),
        ]
        for idx, (key, title) in enumerate(preview_titles):
            frame = ttk.Frame(center, padding=4)
            frame.grid(row=idx // 2, column=idx % 2, sticky="nsew", padx=4, pady=4)
            lbl = ttk.Label(frame, text=title, font=self.smallfont)
            lbl.pack(anchor="w")
            canvas = tk.Canvas(frame, width=240, height=240, highlightthickness=0, bg="#2b2d31")
            canvas.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
            add_tooltip(canvas, f"Preview: {title}.")
            self.pg_preview_canvases[key] = canvas

        # Right panel -------------------------------------------------
        right = ttk.Frame(container)
        right.grid(row=0, column=2, sticky="nsew", padx=(6, 0))


        # Right panel -------------------------------------------------
        right = ttk.Frame(container)
        right.grid(row=0, column=2, sticky="nsew", padx=(6, 0))

        slider_defs = [
            ("specular", "Specular Intensity", 0.0, 1.0, 0.01, 0.5),
            ("gloss", "Gloss Level", 0.0, 1.0, 0.01, 0.5),
            ("metalness", "Metalness", 0.0, 1.0, 0.01, 0.0),
            ("contrast", "Contrast", 0.1, 3.0, 0.05, 1.0),
            ("gamma", "Gamma", 0.5, 2.5, 0.05, 1.0),
            ("detail", "Detail Enhance", 0.0, 1.0, 0.05, 0.0),
            ("blur", "Blur / Smooth", 0.0, 5.0, 0.1, 0.0),
        ]

        params_frame = ttk.LabelFrame(right, text="Parameters")
        params_frame.configure(labelwidget=ttk.Label(params_frame, text="Parameters", font=self.headerfont))
        params_frame.pack(fill=tk.X, pady=(0, 10))
        for key, label, vmin, vmax, step, default in slider_defs:
            row = ttk.Frame(params_frame)
            row.pack(fill=tk.X, pady=4)
            row.columnconfigure(1, weight=1)
            lbl = ttk.Label(row, text=label, font=self.smallfont)
            lbl.grid(row=0, column=0, sticky="w")
            add_tooltip(lbl, f"{label} parameter.")
            var = self.pg_slider_vars.setdefault(key, tk.DoubleVar(value=default))
            scale = ttk.Scale(row, from_=vmin, to=vmax, variable=var, command=lambda val, k=key: self._pg_on_slider_change(k))
            scale.grid(row=0, column=1, sticky="ew", padx=6)
            add_tooltip(scale, f"Adjust {label}.")
            value_label = ttk.Label(row, text=f"{default:.2f}", style="Subtle.TLabel", width=6, anchor="e")
            value_label.grid(row=0, column=2, sticky="e")
            add_tooltip(value_label, f"Current value for {label}.")
            self.pg_slider_value_labels[key] = value_label

        # --- SMDI Advanced controls (always visible) ---
        self.smdi_curve_vars = {}
        self.smdi_auto_levels = tk.BooleanVar(value=False)
        self.smdi_bilateral = tk.BooleanVar(value=False)
        smdi_frame = ttk.LabelFrame(right, text="SMDI Advanced")
        smdi_frame.configure(labelwidget=ttk.Label(smdi_frame, text="SMDI Advanced", font=self.headerfont))
        smdi_frame.pack(fill="x", padx=4, pady=4)
        for channel, ch_short in zip(("Spec", "Metal", "Gloss"), "SMG"):
            var = tk.DoubleVar(value=1.0)
            self.smdi_curve_vars[ch_short] = var
            row = ttk.Frame(smdi_frame); row.pack(fill="x", pady=1)
            lbl = ttk.Label(row, text=f"{channel} curve")
            lbl.pack(side="left")
            add_tooltip(lbl, f"Adjust the {channel} channel curve.")
            scale = ttk.Scale(row, from_=0.1, to=2.0, variable=var, command=lambda _=None: self._pg_mark_dirty())
            scale.pack(side="left", fill="x", expand=True)
            add_tooltip(scale, f"Curve adjustment for {channel} channel.")
        btnrow = ttk.Frame(smdi_frame); btnrow.pack(fill="x", pady=4)
        cb_auto = ttk.Checkbutton(btnrow, text="Auto-levels", variable=self.smdi_auto_levels, command=self._pg_mark_dirty)
        cb_auto.pack(side="left", padx=2)
        add_tooltip(cb_auto, "Automatically stretch each channel to full range.")
        cb_bilat = ttk.Checkbutton(btnrow, text="Bilateral filter", variable=self.smdi_bilateral, command=self._pg_mark_dirty)
        cb_bilat.pack(side="left", padx=2)
        add_tooltip(cb_bilat, "Apply edge-preserving smoothing to reduce noise.")

        archive_frame = ttk.LabelFrame(right, text="Export")
        archive_frame.configure(labelwidget=ttk.Label(archive_frame, text="Export", font=self.headerfont))
        archive_frame.pack(fill=tk.X, pady=(0, 10))
        opts = [
            ("specular", "Specular maps", True),
            ("gloss", "Gloss maps", True),
            ("smdi", "SMDI combined", True),
            ("original", "Original files", False),
        ]
        for key, label, default in opts:
            var = tk.BooleanVar(value=default)
            chk = ttk.Checkbutton(archive_frame, text=label, variable=var)
            chk.pack(anchor="w")
            add_tooltip(chk, f"Include {label.lower()} in export.")
            self.pg_export_vars[key] = var

        # Bottom controls ---------------------------------------------
        bottom = ttk.Frame(tab, padding=(6, 0, 6, 6))
        bottom.pack(fill=tk.X)
        self.pg_progressbar = ttk.Progressbar(bottom, variable=self.pg_progress, maximum=100)
        self.pg_progressbar.pack(fill=tk.X, pady=(0, 6))
        add_tooltip(self.pg_progressbar, "Shows progress of SMDI processing/export.")

        actions = ttk.Frame(bottom)
        actions.pack(fill=tk.X)
        btn_proc = ttk.Button(actions, text="Process all", style="Accent.TButton", command=self._pg_process_all)
        btn_proc.pack(side=tk.LEFT, padx=(0, 6))
        add_tooltip(btn_proc, "Process all loaded images with current settings.")
        btn_smdi = ttk.Button(actions, text="Export SMDI", style="Accent.TButton", command=self._pg_export_smdi)
        btn_smdi.pack(side=tk.LEFT, padx=3)
        add_tooltip(btn_smdi, "Export the combined SMDI map for the active image.")
        btn_zip = ttk.Button(actions, text="Export ZIP", style="Muted.TButton", command=self._pg_export_zip)
        btn_zip.pack(side=tk.LEFT, padx=3)
        add_tooltip(btn_zip, "Export all selected outputs as a ZIP archive.")
        btn_sep = ttk.Button(actions, text="Export separate", style="Muted.TButton", command=self._pg_export_separate)
        btn_sep.pack(side=tk.LEFT, padx=3)
        add_tooltip(btn_sep, "Export each output as a separate file.")
        btn_reset = ttk.Button(actions, text="Reset", style="Muted.TButton", command=self._pg_reset)
        btn_reset.pack(side=tk.RIGHT)
        add_tooltip(btn_reset, "Reset all SMDI parameters to defaults.")

        self._pg_update_slider_labels()
        self._pg_refresh_stats_labels()

    # -------- SMDI Tools UI (tab) --------

    # -------- Normal Map UI (tab) --------
    def _build_normal_tab(self, tab):
        container = ttk.Frame(tab, padding=6)
        container.pack(fill=tk.BOTH, expand=True)
        container.columnconfigure(0, weight=1)
        container.columnconfigure(1, weight=1)
        container.rowconfigure(0, weight=1)

        # Left panel - Controls
        left = ttk.Frame(container)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        # Input section
        input_group = ttk.LabelFrame(left, text="Input", padding=8)
        input_group.pack(fill=tk.X, pady=(0, 8))
        
        path_var = tk.StringVar()
        path_var.trace_add('write', lambda *_: self._normal_update_preview())
        
        row1 = ttk.Frame(input_group)
        row1.pack(fill=tk.X, pady=2)
        ttk.Label(row1, text="Heightmap PNG:", font=self.uifont).pack(anchor='w')
        ttk.Entry(row1, textvariable=path_var).pack(fill=tk.X, pady=(2,4))
        
        btn_row = ttk.Frame(input_group)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="Browse…", command=lambda: self._normal_browse_file(path_var)).pack(side=tk.LEFT)
        ttk.Button(btn_row, text="Use Selected Image", style="Accent.TButton", command=lambda: self._normal_use_selected(path_var)).pack(side=tk.LEFT, padx=(4,0))

        # Advanced options
        opts_group = ttk.LabelFrame(left, text="Normal Map Options", padding=8)
        opts_group.pack(fill=tk.X, pady=(0, 8))
        
        # Algorithm selection
        alg_frame = ttk.Frame(opts_group)
        alg_frame.pack(fill=tk.X, pady=2)
        ttk.Label(alg_frame, text="Algorithm:", font=self.uifont).pack(anchor='w')
        self.normal_algorithm = tk.StringVar(value="Sobel")
        alg_combo = ttk.Combobox(alg_frame, textvariable=self.normal_algorithm, values=["Sobel", "Scharr", "Prewitt", "Central Difference"], state="readonly")
        alg_combo.pack(fill=tk.X, pady=(2,4))
        alg_combo.bind('<<ComboboxSelected>>', lambda e: self._normal_update_preview())
        add_tooltip(alg_combo, "Algorithm for edge detection")
        
        # Strength with numeric readout
        str_frame = ttk.Frame(opts_group)
        str_frame.pack(fill=tk.X, pady=2)
        str_frame.columnconfigure(1, weight=1)
        ttk.Label(str_frame, text="Strength:", font=self.uifont).grid(row=0, column=0, sticky='w')
        self.normal_strength = tk.DoubleVar(value=1.0)
        self.normal_strength.trace_add('write', lambda *_: self._normal_update_preview())
        strength_scale = tk.Scale(str_frame, from_=0.1, to=8.0, resolution=0.1, orient=tk.HORIZONTAL, 
                                variable=self.normal_strength, length=140)
        strength_scale.grid(row=0, column=1, sticky='ew', padx=4)
        self.normal_strength_readout = ttk.Label(str_frame, text="1.0", width=4, anchor='e')
        self.normal_strength_readout.grid(row=0, column=2, sticky='e')
        
        # Blur radius
        blur_frame = ttk.Frame(opts_group)
        blur_frame.pack(fill=tk.X, pady=2)
        blur_frame.columnconfigure(1, weight=1)
        ttk.Label(blur_frame, text="Blur Radius:", font=self.uifont).grid(row=0, column=0, sticky='w')
        self.normal_blur = tk.DoubleVar(value=0.0)
        self.normal_blur.trace_add('write', lambda *_: self._normal_update_preview())
        blur_scale = tk.Scale(blur_frame, from_=0.0, to=5.0, resolution=0.1, orient=tk.HORIZONTAL,
                            variable=self.normal_blur, length=140)
        blur_scale.grid(row=0, column=1, sticky='ew', padx=4)
        self.normal_blur_readout = ttk.Label(blur_frame, text="0.0", width=4, anchor='e')
        self.normal_blur_readout.grid(row=0, column=2, sticky='e')
        add_tooltip(blur_scale, "Pre-blur heightmap to smooth details")
        
        # Options checkboxes
        self.normal_invert_x = tk.BooleanVar(value=False)
        self.normal_invert_y = tk.BooleanVar(value=False)
        self.normal_detail_blend = tk.BooleanVar(value=False)
        self.normal_wrap_edges = tk.BooleanVar(value=True)
        
        for var in [self.normal_invert_x, self.normal_invert_y, self.normal_detail_blend, self.normal_wrap_edges]:
            var.trace_add('write', lambda *_: self._normal_update_preview())
        
        ttk.Checkbutton(opts_group, text="Invert X (flip horizontal)", variable=self.normal_invert_x).pack(anchor='w', pady=1)
        ttk.Checkbutton(opts_group, text="Invert Y (flip vertical)", variable=self.normal_invert_y).pack(anchor='w', pady=1)
        ttk.Checkbutton(opts_group, text="Detail blend with flat normal", variable=self.normal_detail_blend).pack(anchor='w', pady=1)
        ttk.Checkbutton(opts_group, text="Wrap edges (tileable)", variable=self.normal_wrap_edges).pack(anchor='w', pady=1)
        
        # Output section
        out_group = ttk.LabelFrame(left, text="Output", padding=8)
        out_group.pack(fill=tk.X, pady=(0, 8))
        
        self.normal_output_var = tk.StringVar()
        ttk.Label(out_group, text="Output file:", font=self.uifont).pack(anchor='w')
        ttk.Entry(out_group, textvariable=self.normal_output_var).pack(fill=tk.X, pady=(2,4))
        
        # Info about automatic PAA conversion
        info_label = ttk.Label(out_group, text="💡 Both PNG and PAA files will be generated automatically", 
                              font=("Segoe UI", 8), foreground="#666")
        info_label.pack(anchor='w', pady=(0,4))
        add_tooltip(info_label, "The normal map will be saved as both PNG and PAA formats")
        
        btn_out_row = ttk.Frame(out_group)
        btn_out_row.pack(fill=tk.X)
        ttk.Button(btn_out_row, text="Save as…", command=self._normal_browse_output).pack(side=tk.LEFT)
        ttk.Button(btn_out_row, text="Generate & Save", style="Accent.TButton", command=self._normal_generate).pack(side=tk.RIGHT)
        
        # Right panel - Preview
        right = ttk.Frame(container)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        
        preview_group = ttk.LabelFrame(right, text="Preview", padding=8)
        preview_group.pack(fill=tk.BOTH, expand=True)
        preview_group.columnconfigure(0, weight=1)
        preview_group.rowconfigure(1, weight=1)
        
        # Preview controls
        prev_controls = ttk.Frame(preview_group)
        prev_controls.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        ttk.Button(prev_controls, text="Update Preview", command=self._normal_update_preview, 
                  image=self._icons.get("reset"), compound=tk.LEFT).pack(side=tk.LEFT)
        
        # Preview canvas
        self.normal_preview_canvas = tk.Canvas(preview_group, bg="#222", height=300, cursor="tcross", highlightthickness=0)
        self.normal_preview_canvas.grid(row=1, column=0, sticky="nsew")
        add_tooltip(self.normal_preview_canvas, "Normal map preview - updates automatically when settings change")
        
        # Store variables for access
        self.normal_path_var = path_var
        self.normal_preview_image = None
        
        # Update readouts initially
        self._normal_update_readouts()

    def _pg_make_entry(self, path: str) -> Optional[dict]:
        if not os.path.isfile(path):
            return None
        entry = {
            "path": os.path.abspath(path),
            "name": os.path.basename(path),
            "stem": os.path.splitext(os.path.basename(path))[0],
            "size": 0,
            "width": None,
            "height": None,
            "processed": False,
            "results": {},
            "image": None,
        }
        try:
            entry["size"] = os.path.getsize(path)
        except Exception:
            entry["size"] = 0

        if PIL_OK:
            try:
                with Image.open(path) as img:
                    entry["width"], entry["height"] = img.size
            except Exception:
                entry["width"], entry["height"] = None, None
        return entry

    def _pg_format_bytes(self, num_bytes: int) -> str:
        if num_bytes <= 0:
            return "0 B"
        units = ["B", "KB", "MB", "GB", "TB"]
        idx = min(int(math.log(num_bytes, 1024)), len(units) - 1)
        value = num_bytes / (1024 ** idx)
        return f"{value:.1f} {units[idx]}"

    def _pg_refresh_stats_labels(self):
        total_files = len(self.pg_images)
        processed = sum(1 for item in self.pg_images if item.get("processed"))
        total_size = sum(item.get("size", 0) for item in self.pg_images)
        avg_time = 0.0
        if self.pg_stats["times"]:
            avg_time = sum(self.pg_stats["times"]) / len(self.pg_stats["times"])

        self.pg_stats_vars["files"].set(str(total_files))
        self.pg_stats_vars["processed"].set(str(processed))
        self.pg_stats_vars["total_size"].set(self._pg_format_bytes(total_size))
        if avg_time >= 1.0:
            self.pg_stats_vars["avg_time"].set(f"{avg_time:.0f} ms")
        else:
            self.pg_stats_vars["avg_time"].set("0 ms")

        value = self.pg_resolution.get()
        if value <= 0:
            self.pg_stats_vars["resolution"].set("Original")
        else:
            self.pg_stats_vars["resolution"].set(f"{value}px")

    def _pg_rebuild_file_combo(self):
        if not self.pg_file_combo:
            return
        names = [item["name"] for item in self.pg_images]
        self.pg_file_combo.configure(values=names)
        current_index = self.pg_current_index.get()
        if names:
            if current_index < 0 or current_index >= len(names):
                current_index = 0
                self.pg_current_index.set(current_index)
            self.pg_file_combo.current(current_index)
            self.pg_file_var.set(names[current_index])
        else:
            self.pg_file_combo.set("")
            self.pg_file_var.set("")
            self.pg_current_index.set(-1)

    def _pg_update_selected_label(self, entry: Optional[dict]):
        if not entry:
            self.pg_selected_name.set("No image loaded")
            return
        parts = [entry["name"]]
        if entry.get("width") and entry.get("height"):
            parts.append(f"{entry['width']}×{entry['height']}")
        parts.append(self._pg_format_bytes(entry.get("size", 0)))
        parts.append("Processed" if entry.get("processed") else "Needs processing")
        self.pg_selected_name.set(" • ".join(parts))

    def _pg_select_files(self):
        filetypes = [
            ("Texture files", "*.png;*.tga;*.tif;*.tiff;*.jpg;*.jpeg;*.bmp"),
            ("All files", "*.*"),
        ]
        paths = filedialog.askopenfilenames(title="Select texture files", filetypes=filetypes)
        if not paths:
            return
        added = 0
        existing_paths = {item["path"] for item in self.pg_images}
        for path in paths:
            if path in existing_paths:
                continue
            entry = self._pg_make_entry(path)
            if entry:
                self.pg_images.append(entry)
                added += 1
        if added:
            self.pg_stats["files"] = len(self.pg_images)
            self.pg_stats["total_size"] = sum(item.get("size", 0) for item in self.pg_images)
            self._pg_refresh_stats_labels()
            self.pg_current_index.set(len(self.pg_images) - 1)
            self._pg_rebuild_file_combo()
            self._pg_set_selected_index(self.pg_current_index.get())

    def _pg_use_selected_image(self):
        selected = getattr(self, "selected_path_var", None)
        path = selected.get().strip() if selected is not None else ""
        if not path or not os.path.isfile(path):
            self.status_var.set("No valid file selected in the main list.")
            return

        ext = os.path.splitext(path)[1].lower()
        load_path = path
        if ext == ".paa":
            png_path = os.path.splitext(path)[0] + ".png"
            if not os.path.isfile(png_path):
                converted = self._convert_paa_to_png(path, png_path)
                if not converted or not os.path.isfile(png_path):
                    # _convert_paa_to_png already updates status_var with reason
                    return
            load_path = png_path
        elif ext not in (".png", ".tga", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"):
            self.status_var.set("Selected file isn't a supported image type.")
            return

        entry = self._pg_make_entry(load_path)
        if not entry:
            self.status_var.set("Failed to load selected image.")
            return

        if any(item["path"] == entry["path"] for item in self.pg_images):
            self.status_var.set("Image already added to SMDI Maker.")
            return

        self.pg_images.append(entry)
        self.pg_stats["files"] = len(self.pg_images)
        self.pg_stats["total_size"] = sum(item.get("size", 0) for item in self.pg_images)
        self._pg_refresh_stats_labels()
        self.pg_current_index.set(len(self.pg_images) - 1)
        self._pg_rebuild_file_combo()
        self._pg_set_selected_index(self.pg_current_index.get())
        added_name = os.path.basename(load_path)
        self.status_var.set(f"Added PNG for SMDI: {added_name}")

    def _pg_clear_images(self):
        if not self.pg_images:
            return
        if messagebox.askyesno("Clear list", "Remove all loaded textures from the generator?"):
            self.pg_images.clear()
            self.pg_results.clear()
            self.pg_stats = {"files": 0, "processed": 0, "times": [], "total_size": 0}
            self.pg_progress.set(0)
            self._pg_clear_previews()
            self._pg_refresh_stats_labels()
            self._pg_rebuild_file_combo()
            self._pg_update_selected_label(None)

    def _pg_set_selected_index(self, index: int):
        if not self.pg_images:
            self.pg_current_index.set(-1)
            self._pg_update_selected_label(None)
            self._pg_clear_previews()
            return
        index = max(0, min(index, len(self.pg_images) - 1))
        self.pg_current_index.set(index)
        entry = self.pg_images[index]
        if self.pg_file_combo:
            try:
                self.pg_file_combo.current(index)
            except Exception:
                pass
            self.pg_file_var.set(entry["name"])
        self._pg_update_selected_label(entry)
        self._pg_show_previews(entry)

    def _pg_on_select_image(self, _event=None):
        if not self.pg_file_combo:
            return
        try:
            idx = self.pg_file_combo.current()
        except Exception:
            idx = -1
        if idx < 0 and self.pg_images:
            # fallback to string lookup
            name = self.pg_file_var.get()
            for i, item in enumerate(self.pg_images):
                if item["name"] == name:
                    idx = i
                    break
        if idx >= 0:
            self._pg_set_selected_index(idx)

    def _pg_on_resolution_change(self):
        self._pg_refresh_stats_labels()
        self._pg_mark_dirty()

    def _pg_set_custom_resolution(self):
        value = simpledialog.askinteger(
            "Custom resolution",
            "Enter target size in pixels (e.g. 2048)",
            minvalue=128,
            maxvalue=16384,
            initialvalue=max(self.pg_resolution.get(), 512),
        )
        if value:
            self.pg_resolution.set(value)
            self._pg_refresh_stats_labels()
            self._pg_mark_dirty()

    def _pg_apply_preset(self, preset_key: str):
        preset = PG_MATERIAL_PRESETS.get(preset_key)
        if not preset:
            return
        for key, value in preset.items():
            var = self.pg_slider_vars.get(key)
            if var is None:
                continue
            var.set(value)
        self._pg_update_slider_labels()
        self._pg_update_preset_buttons(preset_key)
        self._pg_mark_dirty()

    def _pg_update_preset_buttons(self, active_key: Optional[str]):
        for key, btn in self.pg_preset_buttons:
            label = key.capitalize()
            if key == active_key:
                btn.configure(text=f"{label} ✓")
            else:
                btn.configure(text=label)

    def _pg_on_algorithm_change(self, _event=None):
        if not self.pg_algorithm_combo:
            return
        idx = self.pg_algorithm_combo.current()
        if 0 <= idx < len(PG_ALGORITHMS):
            self.pg_algorithm_var.set(PG_ALGORITHMS[idx][0])
            self._pg_mark_dirty()

    def _pg_on_slider_change(self, key: str):
        var = self.pg_slider_vars.get(key)
        label = self.pg_slider_value_labels.get(key)
        if var is not None and label is not None:
            label.configure(text=f"{var.get():.2f}")
        self._pg_mark_dirty()

    def _pg_update_slider_labels(self):
        for key, label in self.pg_slider_value_labels.items():
            var = self.pg_slider_vars.get(key)
            if var is not None:
                label.configure(text=f"{var.get():.2f}")

    def _pg_clear_previews(self):
        for key in self.pg_preview_images:
            self.pg_preview_images[key] = None
        for canvas in self.pg_preview_canvases.values():
            try:
                canvas.delete("all")
            except Exception:
                pass

    def _pg_show_previews(self, entry: dict):
        # Placeholder until processing pipeline populates previews.
        if not entry:
            self._pg_clear_previews()
            return
        results = entry.get("results") or {}
        if results:
            for key in ("source", "spec", "gloss", "smdi"):
                image = results.get(key)
                if image is not None:
                    self._pg_render_image_to_canvas("source" if key == "source" else key, image)
            return
        if not PIL_OK or "path" not in entry:
            return
        try:
            with Image.open(entry["path"]) as img:
                display = img.convert("RGB")
        except Exception:
            return
        self._pg_render_image_to_canvas("source", display)
        for key in ("spec", "gloss", "smdi"):
            canvas = self.pg_preview_canvases.get(key)
            if canvas:
                canvas.delete("all")
                self.pg_preview_images[key] = None

    def _pg_render_image_to_canvas(self, key: str, image):
        canvas = self.pg_preview_canvases.get(key)
        if not canvas or not PIL_OK:
            return
        width = max(canvas.winfo_width(), 1)
        height = max(canvas.winfo_height(), 1)
        thumbnail = image.copy()
        thumbnail.thumbnail((width, height), Image.LANCZOS)
        self.pg_preview_images[key] = ImageTk.PhotoImage(thumbnail)
        canvas.delete("all")
        canvas.create_image(width // 2, height // 2, image=self.pg_preview_images[key], anchor="center")

    def _pg_reset(self):
        self.pg_stats = {"files": len(self.pg_images), "processed": 0, "times": [], "total_size": sum(item.get("size", 0) for item in self.pg_images)}
        for item in self.pg_images:
            item["processed"] = False
            item["results"] = {}
        self.pg_progress.set(0)
        self._pg_clear_previews()
        self._pg_update_preset_buttons(None)
        self._pg_refresh_stats_labels()
        self._pg_update_slider_labels()
        selected = self._pg_get_selected_entry()
        if selected:
            self._pg_show_previews(selected)

    def _pg_mark_dirty(self):
        dirty = False
        for entry in self.pg_images:
            if entry.get("processed"):
                entry["processed"] = False
                entry["results"] = {}
                dirty = True
        if dirty:
            self.pg_stats["processed"] = 0
            self.pg_progress.set(0)
        self._pg_refresh_stats_labels()
        selected = self._pg_get_selected_entry()
        if selected:
            self._pg_show_previews(selected)

    def _pg_get_selected_entry(self) -> Optional[dict]:
        idx = self.pg_current_index.get()
        if 0 <= idx < len(self.pg_images):
            return self.pg_images[idx]
        return None

    def _pg_require_results(self, entry: dict, update_preview: bool = False) -> bool:
        if entry.get("processed") and entry.get("results"):
            return True
        return self._pg_process_entry(entry, update_preview=update_preview)

    def _pg_load_image(self, entry: dict, reload: bool = False):
        if not PIL_OK:
            messagebox.showerror("Pillow required", "This feature needs Pillow installed to process images.")
            return None
        cached = entry.get("image")
        if cached is not None and not reload:
            return cached
        try:
            with Image.open(entry["path"]) as img:
                converted = img.convert("RGB")
        except Exception as exc:
            messagebox.showerror("Load failed", f"Could not open image:\n{entry['path']}\n\n{exc}")
            return None
        entry["image"] = converted
        entry["width"], entry["height"] = converted.size
        return converted

    def _pg_prepare_image(self, image, target_res: int):
        working = image
        if working.mode != "RGB":
            working = working.convert("RGB")
        if target_res and target_res > 0:
            w, h = working.size
            if max(w, h) > 0:
                scale = target_res / float(max(w, h))
                if scale < 0.999 or scale > 1.001:
                    new_size = (
                        max(1, int(round(w * scale))),
                        max(1, int(round(h * scale))),
                    )
                    working = working.resize(new_size, Image.LANCZOS)
        return working

    def _pg_gaussian_blur_array(self, array, radius: float):
        if radius <= 0:
            return array
        img = Image.fromarray(np.clip(array * 255.0, 0, 255).astype("uint8"), mode="L")
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))
        return np.asarray(img, dtype=np.float32) / 255.0

    def _pg_apply_contrast(self, array, contrast: float):
        if abs(contrast - 1.0) < 1e-3:
            return array
        return np.clip((array - 0.5) * contrast + 0.5, 0.0, 1.0)

    def _pg_generate_maps(self, image, params: dict):
        if not HAS_NUMPY:
            return self._pg_generate_maps_fallback(image, params)
        return self._pg_generate_maps_numpy(image, params)

    def _pg_generate_maps_numpy(self, image, params: dict):
        rgb = np.asarray(image, dtype=np.float32) / 255.0
        lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        maxc = rgb.max(axis=2)
        minc = rgb.min(axis=2)
        sat = np.zeros_like(lum)
        denom = np.maximum(maxc, 1e-5)
        sat = np.clip((maxc - minc) / denom, 0.0, 1.0)

        blurred = self._pg_gaussian_blur_array(lum, radius=2.0)
        high_freq = np.clip((lum - blurred) * 1.5 + 0.5, 0.0, 1.0)

        gx = np.gradient(lum, axis=1)
        gy = np.gradient(lum, axis=0)
        edges = np.clip((np.abs(gx) + np.abs(gy)) * 0.5, 0.0, 1.0)

        algo = params.get("algorithm", "luminance")
        if algo == "desaturated":
            avg = rgb.mean(axis=2)
            base_spec = np.clip(0.65 * lum + 0.35 * avg, 0.0, 1.0)
        elif algo == "edge_enhanced":
            base_spec = np.clip(lum * 0.6 + edges * 0.7 + high_freq * 0.4, 0.0, 1.0)
        elif algo == "frequency_split":
            base_spec = np.clip(high_freq, 0.0, 1.0)
        elif algo == "material_aware":
            base_spec = np.clip(lum * (0.6 + 0.7 * (1.0 - sat)) + high_freq * 0.5, 0.0, 1.0)
        elif algo == "advanced_pbr":
            base_spec = np.clip(0.5 * lum + 0.3 * (1.0 - sat) + 0.4 * high_freq + 0.25 * edges, 0.0, 1.0)
        else:  # luminance
            base_spec = np.clip(lum, 0.0, 1.0)

        detail_strength = params.get("detail", 0.0)
        spec_map = np.clip(base_spec + high_freq * detail_strength * 0.8, 0.0, 1.0)
        spec_map = self._pg_apply_contrast(spec_map, params.get("contrast", 1.0))
        gamma = params.get("gamma", 1.0)
        if abs(gamma - 1.0) > 1e-3:
            spec_map = np.power(np.clip(spec_map, 1e-4, 1.0), 1.0 / gamma)
        spec_strength = params.get("specular", 0.5)
        spec_floor = 0.12 + spec_strength * 0.32
        spec_gain = 0.65 + spec_strength * 0.9
        spec_map = np.clip(spec_floor + spec_map * spec_gain, 0.0, 1.0)

        gloss_base = np.clip(1.0 - lum * 0.6 + high_freq * 0.3, 0.0, 1.0)
        gloss_strength = params.get("gloss", 0.5)
        gloss_gain = 0.4 + gloss_strength * 0.55
        gloss_floor = 0.05 + gloss_strength * 0.15
        gloss_map = np.clip(gloss_floor + gloss_base * gloss_gain + edges * 0.18, 0.0, 1.0)
        gloss_map = self._pg_apply_contrast(gloss_map, 0.75 + (params.get("contrast", 1.0) - 1.0) * 0.55)
        if abs(gamma - 1.0) > 1e-3:
            gloss_map = np.power(np.clip(gloss_map, 1e-4, 1.0), gamma)

        blur_amount = params.get("blur", 0.0)
        if blur_amount > 0:
            radius = max(0.5, blur_amount * 0.75)
            spec_map = self._pg_gaussian_blur_array(spec_map, radius)
            gloss_map = self._pg_gaussian_blur_array(gloss_map, radius)

        metal_value = float(np.clip(params.get("metalness", 0.0), 0.0, 1.0))
        metal_map = np.full(spec_map.shape, metal_value, dtype=np.float32)

        spec_img = Image.fromarray(np.clip(spec_map * 255.0, 0, 255).astype("uint8"), mode="L")
        gloss_img = Image.fromarray(np.clip(gloss_map * 255.0, 0, 255).astype("uint8"), mode="L")
        metal_img = Image.fromarray(np.clip(metal_map * 255.0, 0, 255).astype("uint8"), mode="L")
        smdi_arr = np.zeros((spec_map.shape[0], spec_map.shape[1], 4), dtype=np.uint8)
        smdi_arr[..., 0] = np.clip(spec_map * 255.0, 0, 255).astype("uint8")
        smdi_arr[..., 1] = np.clip(metal_map * 255.0, 0, 255).astype("uint8")
        smdi_arr[..., 2] = np.clip(gloss_map * 255.0, 0, 255).astype("uint8")
        smdi_arr[..., 3] = 255
        smdi_img = Image.fromarray(smdi_arr, mode="RGBA")

        return spec_img, gloss_img, metal_img, smdi_img

    def _pg_generate_maps_fallback(self, image, params: dict):
        gray = ImageOps.grayscale(image)
        spec = ImageEnhance.Contrast(gray).enhance(params.get("contrast", 1.0))
        spec = ImageEnhance.Brightness(spec).enhance(0.6 + params.get("specular", 0.5))
        if params.get("detail", 0.0) > 0:
            edges = gray.filter(ImageFilter.FIND_EDGES)
            spec = Image.blend(spec, edges, min(0.5, params["detail"]))
        if params.get("blur", 0.0) > 0:
            spec = spec.filter(ImageFilter.GaussianBlur(radius=params["blur"]))

        gloss = ImageOps.invert(spec)
        gloss = ImageEnhance.Brightness(gloss).enhance(0.7 + params.get("gloss", 0.5))

        metal_value = float(params.get("metalness", 0.0))
        metal_value = max(0.0, min(1.0, metal_value))
        metal_px = int(metal_value * 255)
        metal_img = Image.new("L", spec.size, metal_px)

        smdi_img = Image.merge("RGBA", (spec, metal_img, gloss, Image.new("L", spec.size, 255)))
        return spec, gloss, metal_img, smdi_img

    def _pg_process_entry(self, entry: dict, update_preview: bool = True):
        image = self._pg_load_image(entry)
        if image is None:
            return False
        prepared = self._pg_prepare_image(image, self.pg_resolution.get())
        params = {
            "specular": self.pg_slider_vars.get("specular").get() if "specular" in self.pg_slider_vars else 0.5,
            "gloss": self.pg_slider_vars.get("gloss").get() if "gloss" in self.pg_slider_vars else 0.5,
            "metalness": self.pg_slider_vars.get("metalness").get() if "metalness" in self.pg_slider_vars else 0.0,
            "contrast": self.pg_slider_vars.get("contrast").get() if "contrast" in self.pg_slider_vars else 1.0,
            "gamma": self.pg_slider_vars.get("gamma").get() if "gamma" in self.pg_slider_vars else 1.0,
            "detail": self.pg_slider_vars.get("detail").get() if "detail" in self.pg_slider_vars else 0.0,
            "blur": self.pg_slider_vars.get("blur").get() if "blur" in self.pg_slider_vars else 0.0,
            "algorithm": self.pg_algorithm_var.get(),
        }
        start = time.time()
        spec_img, gloss_img, metal_img, smdi_img = self._pg_generate_maps(prepared, params)
        # --- SMDI Advanced pipeline ---
        if hasattr(self, "smdi_curve_vars") and self.smdi_curve_vars:
            smdi_img = self._apply_smdi_curves_img(smdi_img)
        if getattr(self, "smdi_auto_levels", None) and self.smdi_auto_levels.get():
            smdi_img = self._auto_levels_smdi_img(smdi_img)
        if getattr(self, "smdi_bilateral", None) and self.smdi_bilateral.get():
            smdi_img = self._apply_bilateral_smdi_img(smdi_img)
        elapsed = (time.time() - start) * 1000.0

        entry["processed"] = True
        entry["results"] = {
            "source": prepared,
            "spec": spec_img,
            "gloss": gloss_img,
            "metal": metal_img,
            "smdi": smdi_img,
            "params": params,
        }
        self.pg_stats["processed"] = sum(1 for item in self.pg_images if item.get("processed"))
        self.pg_stats["times"].append(elapsed)
        self._pg_refresh_stats_labels()

        if update_preview:
            self._pg_render_image_to_canvas("source", prepared)
            self._pg_render_image_to_canvas("spec", spec_img)
            self._pg_render_image_to_canvas("gloss", gloss_img)
            self._pg_render_image_to_canvas("smdi", smdi_img)

        return True

    def _pg_process_all(self):
        if not self.pg_images:
            messagebox.showinfo("Nothing to process", "Load one or more textures first.")
            return
        if not PIL_OK:
            messagebox.showerror("Pillow required", "Install Pillow to enable processing.")
            return

        for item in self.pg_images:
            item["processed"] = False
        self.pg_stats["processed"] = 0
        self.pg_stats["times"] = []
        self.pg_progress.set(0)
        self._pg_refresh_stats_labels()

        total = len(self.pg_images)
        selected_idx = self.pg_current_index.get()
        for idx, entry in enumerate(self.pg_images):
            self._pg_process_entry(entry, update_preview=(idx == selected_idx))
            pct = ((idx + 1) / total) * 100.0
            self.pg_progress.set(pct)
            self.update_idletasks()

        self.pg_progress.set(100.0)
        if 0 <= selected_idx < len(self.pg_images):
            self._pg_set_selected_index(selected_idx)
        messagebox.showinfo("Processing complete", f"Processed {total} texture(s).")

    def _pg_export_smdi(self):
        entry = self._pg_get_selected_entry()
        if not entry:
            messagebox.showinfo("No selection", "Select a texture first.")
            return
        if not self._pg_require_results(entry, update_preview=True):
            return
        default_name = f"{entry['stem']}_smdi.png"
        path = filedialog.asksaveasfilename(
            title="Save SMDI map",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG", "*.png")],
        )
        if not path:
            return
        try:
            entry["results"]["smdi"].save(path)
        except Exception as exc:
            messagebox.showerror("Export failed", f"Could not save file:\n{exc}")
            return
        converted = False
        if self._pal2pace_available():
            paa_path = os.path.splitext(path)[0] + ".paa"
            converted = self._convert_png_to_paa(path, paa_path)
            if not converted:
                messagebox.showwarning(
                    "PAA conversion failed",
                    "Saved PNG but could not create the .paa copy. Check the status bar for details.",
                )
        else:
            if hasattr(self, "status_var"):
                self.status_var.set("Saved SMDI PNG. Configure Pal2PacE to auto-create .paa copies.")

        suffix = " (+ .paa)" if converted else ""
        messagebox.showinfo("Saved", os.path.basename(path) + suffix)

    def _pg_collect_export_targets(self) -> List[dict]:
        targets = []
        for entry in self.pg_images:
            if not self._pg_require_results(entry, update_preview=False):
                continue
            targets.append(entry)
        return targets

    def _pg_export_zip(self):
        targets = self._pg_collect_export_targets()
        if not targets:
            messagebox.showinfo("Nothing to export", "Process textures before exporting.")
            return
        path = filedialog.asksaveasfilename(
            title="Create ZIP archive",
            defaultextension=".zip",
            initialfile="spec_gloss_maps.zip",
            filetypes=[("ZIP", "*.zip")],
        )
        if not path:
            return

        include_spec = bool(self.pg_export_vars.get("specular").get()) if "specular" in self.pg_export_vars else True
        include_gloss = bool(self.pg_export_vars.get("gloss").get()) if "gloss" in self.pg_export_vars else True
        include_smdi = bool(self.pg_export_vars.get("smdi").get()) if "smdi" in self.pg_export_vars else True
        include_original = bool(self.pg_export_vars.get("original").get()) if "original" in self.pg_export_vars else False

        try:
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for entry in targets:
                    base = entry['stem']
                    if include_spec:
                        buffer = self._pg_image_to_bytes(entry["results"]["spec"], format="PNG")
                        zf.writestr(f"{base}_spec.png", buffer.getvalue())
                    if include_gloss:
                        buffer = self._pg_image_to_bytes(entry["results"]["gloss"], format="PNG")
                        zf.writestr(f"{base}_gloss.png", buffer.getvalue())
                    if include_smdi:
                        buffer = self._pg_image_to_bytes(entry["results"]["smdi"], format="PNG")
                        zf.writestr(f"{base}_smdi.png", buffer.getvalue())
                    if include_original:
                        try:
                            zf.write(entry["path"], arcname=os.path.basename(entry["path"]))
                        except Exception:
                            pass
        except Exception as exc:
            messagebox.showerror("Export failed", f"Could not write ZIP:\n{exc}")
            return

        messagebox.showinfo("Archive created", os.path.basename(path))

    def _pg_image_to_bytes(self, image, format="PNG"):
        buffer = BytesIO()
        image.save(buffer, format=format)
        buffer.seek(0)
        return buffer

    def _pg_export_separate(self):
        targets = self._pg_collect_export_targets()
        if not targets:
            messagebox.showinfo("Nothing to export", "Process textures before exporting.")
            return
        folder = filedialog.askdirectory(title="Choose export folder")
        if not folder:
            return
        include_spec = bool(self.pg_export_vars.get("specular").get()) if "specular" in self.pg_export_vars else True
        include_gloss = bool(self.pg_export_vars.get("gloss").get()) if "gloss" in self.pg_export_vars else True
        include_smdi = bool(self.pg_export_vars.get("smdi").get()) if "smdi" in self.pg_export_vars else True
        include_original = bool(self.pg_export_vars.get("original").get()) if "original" in self.pg_export_vars else False

        written = 0
        pal2pace_ready = self._pal2pace_available()
        failed_conversions: List[str] = []
        if include_smdi and not pal2pace_ready and hasattr(self, "status_var"):
            self.status_var.set("Saved SMDI PNGs. Configure Pal2PacE to auto-create .paa copies.")
        for entry in targets:
            base = os.path.join(folder, entry['stem'])
            try:
                if include_spec:
                    entry["results"]["spec"].save(f"{base}_spec.png")
                if include_gloss:
                    entry["results"]["gloss"].save(f"{base}_gloss.png")
                if include_smdi:
                    smdi_path = f"{base}_smdi.png"
                    entry["results"]["smdi"].save(smdi_path)
                    if pal2pace_ready:
                        paa_path = os.path.splitext(smdi_path)[0] + ".paa"
                        if not self._convert_png_to_paa(smdi_path, paa_path):
                            failed_conversions.append(entry['name'])
                if include_original:
                    shutil.copy2(entry["path"], os.path.join(folder, os.path.basename(entry["path"])))
            except Exception as exc:
                messagebox.showwarning("Export warning", f"Failed to save files for {entry['name']}\n{exc}")
                continue
            written += 1

        messagebox.showinfo("Export complete", f"Wrote assets for {written} texture(s).")
        if failed_conversions:
            sample = ", ".join(failed_conversions[:5])
            if len(failed_conversions) > 5:
                sample += ", ..."
            messagebox.showwarning(
                "PAA conversions failed",
                f"Saved PNGs but could not convert the following to .paa:\n{sample}\nInspect the status bar for details.",
            )

    def _on_theme_toggle(self):
        self._apply_theme()
        self.settings["dark"] = bool(self.dark_mode.get()); save_settings(self.settings)

    def _on_font_size_change(self, val):
        try:
            self.ui_font_size.set(int(float(val)))
        except Exception:
            return
        self.uifont.configure(size=self.ui_font_size.get())
        self.monofont.configure(size=max(9, self.ui_font_size.get()))
        self.smallfont.configure(size=max(8, self.ui_font_size.get() - 1))
        for w in (self.entry, self.entry_selected, self.global_entry):
            w.configure(font=self.uifont)
        self._apply_theme()
        self.settings["font_size"] = int(self.ui_font_size.get()); save_settings(self.settings)

    # -------- Context Menus --------
    def _make_context_menu(self):
        self.menu_generic = tk.Menu(self, tearoff=0)
        self.menu_generic.add_command(label="Open", command=lambda: self._ctx_do("open"))
        self.menu_generic.add_command(label="Reveal in Explorer", command=lambda: self._ctx_do("reveal"))
        self.menu_generic.add_command(label="RVMat from this texture…", command=lambda: self._ctx_do("mk_from_texture"))
        self._ctx_idx_mk = self.menu_generic.index("end")
        self.menu_generic.add_separator()
        self.menu_generic.add_command(label="Copy path", command=lambda: self._ctx_do("copy"))
        self.menu_generic.add_command(label="Add to Favorites", command=lambda: self._ctx_do("fav_add"))
        self.menu_generic.add_command(label="Remove Favorite", command=lambda: self._ctx_do("fav_remove"))
        self._ctx_path = None

    def _ctx_do(self, action):
        p = self._ctx_path
        if not p: return
        if action == "open":
            if os.path.exists(p): self._open_path(p)
        elif action == "reveal":
            folder = p if os.path.isdir(p) else os.path.dirname(p)
            if sys.platform.startswith('win'):
                try:
                    import subprocess
                    if os.path.isfile(p):
                        subprocess.run(['explorer', '/select,', p.replace('/', '\\')], check=False)
                    else:
                        os.startfile(folder)  # type: ignore
                except Exception:
                    os.startfile(folder)  # type: ignore
            elif sys.platform == 'darwin':
                import subprocess
                subprocess.run(['open', '-R', p] if os.path.isfile(p) else ['open', folder], check=False)
            else:
                import subprocess
                subprocess.run(['xdg-open', folder], check=False)
        elif action == "copy":
            try:
                win_path = p.replace('/', '\\') if sys.platform.startswith('win') else p
                self.clipboard_clear(); self.clipboard_append(win_path); self.status_var.set("Copied path.")
            except Exception: pass
        elif action == "mk_from_texture":
            norm = p.replace('/', '\\') if sys.platform.startswith('win') else p
            self.selected_path_var.set(norm)
            try:
                self.left_notebook.select(self.tab_maker)
            except Exception:
                pass
            self._mk_fill_from_selected()
        elif action == "fav_add":
            self.selected_path_var.set(p); self.add_favorite()
        elif action == "fav_remove":
            try:
                self.favorites.remove(p); self._save_favorites(); self._rebuild_favorites_list()
            except ValueError: pass

    def _popup_menu(self, path: Optional[str], event):
        if not path: return
        self._ctx_path = path
        if self._ctx_idx_mk is not None:
            ext = os.path.splitext(path)[1].lower()
            allowed = ext in (".paa", ".rvmat")
            try:
                self.menu_generic.entryconfigure(self._ctx_idx_mk, state=tk.NORMAL if allowed else tk.DISABLED)
            except Exception:
                pass
        try:
            self.menu_generic.tk_popup(event.x_root, event.y_root)
        finally:
            self.menu_generic.grab_release()

    def _on_right_click_tree(self, event):
        item = self.paa_tree.identify_row(event.y)
        path = self._paa_tree_paths.get(item) if item else None
        self._popup_menu(path, event)

    def _on_right_click_rvlist(self, event):
        idx = self.list_rvmat.nearest(event.y)
        name = self.list_rvmat.get(idx) if idx >= 0 else None
        path = self._resolve_basename(name, self.rvmat_map) if name else None
        self._popup_menu(path, event)

    def _on_right_click_fav(self, event):
        item = self.fav_tree.identify_row(event.y)
        path = self._favorite_items.get(item)
        if item:
            self.fav_tree.selection_set(item)
        self._popup_menu(path, event)

    def _on_right_click_rvref(self, event):
        idx = self.list_rvmat_refs.nearest(event.y)
        ref = self.list_rvmat_refs.get(idx) if idx >= 0 else None
        path = self._resolve_basename(os.path.basename(ref), self.paa_map) if ref else None
        self._popup_menu(path, event)

    # -------- Actions --------
    def choose_folder(self):
        path = filedialog.askdirectory(title="Choose root folder")
        if path: self.folder_var.set(path)

    def _mk_browse_dir(self, var):
        d = filedialog.askdirectory(title="Choose texture folder")
        if d:
            var.set(d)

    def _mk_browse_file(self, var):
        f = filedialog.asksaveasfilename(
            title="Save RVMat As",
            defaultextension=".rvmat",
            filetypes=[("RVMat", "*.rvmat"), ("All Files", "*.*")]
        )
        if f:
            var.set(f)

    def _mk_fill_from_selected(self):
        """Populate fields using currently selected item (PAA or RVMAT)."""
        sel = self.selected_path_var.get().strip()
        if not sel:
            self.status_var.set("No selected file to learn from."); return
        if sel.lower().endswith(".paa"):
            tex_dir, base = guess_base_from_paa(sel)
            self.mk_texdir.set(tex_dir); self.mk_basename.set(base)
            self.mk_out.set(os.path.join(tex_dir, f"{base}.rvmat"))
        elif sel.lower().endswith(".rvmat"):
            txt = read_text_safely(sel)
            m = re.search(r'texture\s*=\s*"(.*?)";', txt, re.IGNORECASE)
            if m:
                tex_path = m.group(1).replace("\\", "/")
                tex_dir = os.path.dirname(tex_path)
                base = os.path.basename(tex_path)
                for suf in ("_nohq", "_as", "_smdi"):
                    if base.lower().endswith(suf + ".paa"):
                        base = base[:-(len(suf) + 4)]
                        break
                self.mk_texdir.set(tex_dir); self.mk_basename.set(base)
            self.mk_out.set(sel)
            self.mk_preview.delete("1.0", tk.END)
            self.mk_preview.insert(tk.END, txt)
        else:
            self.status_var.set("Select a .paa or .rvmat first.")

    def _mk_check_maps(self):
        d = self.mk_texdir.get().strip(); b = self.mk_basename.get().strip()
        if not d or not b:
            messagebox.showerror("Check maps", "Set Texture dir and Base name."); return
        exists = validate_maps_exist(d, b)
        labels = {
            "co": "_co",
            "co_em": "_co.em",
            "nohq": "_nohq",
            "as": "_as",
            "smdi": "_smdi",
        }
        ok = [labels[k] for k, v in exists.items() if v and k in labels]
        miss = [labels[k] for k, v in exists.items() if not v and k in labels]
        msg = []
        if ok: msg.append("Found: " + ", ".join(ok))
        if miss: msg.append("Missing: " + ", ".join(miss))
        self.status_var.set(" | ".join(msg) if msg else "No maps detected.")
        try:
            txt = make_rvmat_text(d, b, self.mk_preset.get(), map_info=exists, options=self._mk_current_options())
            self.mk_preview.delete("1.0", tk.END)
            self.mk_preview.insert(tk.END, txt)
        except Exception as e:
            messagebox.showerror("RVMat", str(e))

    def _mk_generate(self):
        d = self.mk_texdir.get().strip()
        b = self.mk_basename.get().strip()
        out = self.mk_out.get().strip() or os.path.join(d, f"{b}.rvmat")
        if not d or not b:
            messagebox.showerror("Generate", "Set Texture dir and Base name."); return
        maps = validate_maps_exist(d, b)
        txt = self.mk_preview.get("1.0", tk.END).strip()
        if not txt:
            try:
                txt = make_rvmat_text(d, b, self.mk_preset.get(), map_info=maps, options=self._mk_current_options())
            except Exception as e:
                messagebox.showerror("RVMat", str(e)); return
        try:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                f.write(txt + ("\n" if not txt.endswith("\n") else ""))
            self.status_var.set(f"Wrote {out}")
            sel_path = out.replace('/', '\\') if sys.platform.startswith('win') else out
            self.selected_path_var.set(sel_path)
            self.text_rvmat.delete('1.0', tk.END); self.text_rvmat.insert(tk.END, txt)
            self.list_rvmat_refs.delete(0, tk.END)
            for r in sorted(set(m.group(1) for m in PAA_REF_RE.finditer(txt))):
                self.list_rvmat_refs.insert(tk.END, r)
        except Exception as e:
            messagebox.showerror("Generate", f"Failed to write file:\n{e}")

    def _mk_on_ior_change(self):
        """Parse IOR entry and push value to self.mk_ior; update preview."""
        if not hasattr(self, 'mk_ior'):
            return
        try:
            val_s = self.mk_ior_entry.get().strip()
            if val_s:
                self.mk_ior.set(float(val_s))
        except Exception:
            # ignore parse errors; keep last valid
            pass
        self._mk_live_update()

    def _mk_reset_to_preset(self):
        try:
            preset = RV_PRESETS.get(self.mk_preset.get(), {})
            if 'roughness' in preset:
                self.mk_rough.set(float(preset['roughness']))
            if 'metalness' in preset:
                self.mk_metal.set(float(preset['metalness']))
            if 'ior' in preset:
                self.mk_ior.set(float(preset['ior']))
                try:
                    self.mk_ior_entry.delete(0, tk.END)
                    self.mk_ior_entry.insert(0, str(preset['ior']))
                except Exception:
                    pass
            if getattr(self, 'mk_live', None) and self.mk_live.get():
                self._mk_live_update()
        except Exception:
            pass

    def _mk_current_options(self) -> Dict:
        """Collect current RVMat Maker PBR options from the UI."""
        return {
            'use_map_estimates': bool(self.mk_use_est.get()) if hasattr(self, 'mk_use_est') else True,
            'as_uv2': bool(self.mk_as_uv2.get()) if hasattr(self, 'mk_as_uv2') else False,
            'roughness': float(self.mk_rough.get()) if hasattr(self, 'mk_rough') else 0.5,
            'metalness': float(self.mk_metal.get()) if hasattr(self, 'mk_metal') else 0.0,
            'ior': float(self.mk_ior.get()) if hasattr(self, 'mk_ior') else 1.5,
        }

    def _mk_update_readouts(self):
        try:
            if hasattr(self, 'mk_rough_readout'):
                self.mk_rough_readout.configure(text=f"{float(self.mk_rough.get()):.2f}")
            if hasattr(self, 'mk_metal_readout'):
                self.mk_metal_readout.configure(text=f"{float(self.mk_metal.get()):.2f}")
        except Exception:
            pass

    def _mk_live_update(self):
        """Regenerate preview text using current UI values and options."""
        try:
            d = self.mk_texdir.get().strip(); b = self.mk_basename.get().strip()
            if not d or not b:
                return
            maps = validate_maps_exist(d, b)
            txt = make_rvmat_text(d, b, self.mk_preset.get(), map_info=maps, options=self._mk_current_options())
            self.mk_preview.delete("1.0", tk.END)
            self.mk_preview.insert(tk.END, txt)
        except Exception:
            # Keep silent in live updates; user can check maps or generate for errors
            pass

    def scan_now(self):
        root = self.folder_var.get().strip()
        if not root or not os.path.isdir(root):
            messagebox.showerror("Error", "Choose a valid folder"); return
        # Clear UI
        for item in self.paa_tree.get_children(): self.paa_tree.delete(item)
        self._paa_tree_paths.clear()
        self.list_rvmat.delete(0, tk.END); self.list_rvmat_refs.delete(0, tk.END)
        self.text_rvmat.delete('1.0', tk.END); self._clear_canvas()
        self.selected_path_var.set(""); self.status_var.set("Indexing…"); self.btn_scan.config(state=tk.DISABLED)

        def run():
            try:
                paa_map, rvmat_map = index_files(root)
                self.paa_map = paa_map; self.rvmat_map = rvmat_map
                self._all_paa_paths = sorted({p for paths in paa_map.values() for p in paths})
                self._all_rvmat_basenames = sorted({os.path.basename(paths[0]) for paths in rvmat_map.values()})
                self.msg_queue.put('__DONE__')
            except Exception as e:
                self.msg_queue.put(f'ERROR: {e}'); self.msg_queue.put('__DONE__')

        threading.Thread(target=run, daemon=True).start()
        # Start/refresh watchdog observer for live folder watching
        if WATCHDOG_OK and root:
            try:
                _start_watch(self, root)
            except Exception:
                pass

    def _poll_queue(self):
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                if msg == '__DONE__':
                    self._populate_lists(); self.btn_scan.config(state=tk.NORMAL)
                elif msg.startswith('ERROR:'):
                    self.status_var.set(msg)
                else:
                    self.status_var.set(msg)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _populate_lists(self):
        self._rebuild_paa_tree(); self._rebuild_rvmat_list(); self._rebuild_favorites_list()
        self._update_counters(); self.status_var.set("Done.")

    # -------- Filters --------
    def _on_global_search_change(self, *args):
        q = self.global_search_var.get()
        self.paa_filter_var.set(q); self.rv_filter_var.set(q)

    def _on_paa_filter_change(self, *args):
        self._rebuild_paa_tree(); self._update_counters()

    def _on_rv_filter_change(self, *args):
        self._rebuild_rvmat_list(); self._update_counters()

    def _match(self, name: str, query: str) -> bool:
        return True if not query else (query.lower() in name.lower())

    def _rebuild_paa_tree(self):
        for item in self.paa_tree.get_children(): self.paa_tree.delete(item)
        self._paa_tree_paths.clear()
        root = self.folder_var.get().strip() or os.getcwd()
        q = self.paa_filter_var.get().strip()
        filtered = [p for p in self._all_paa_paths if self._match(os.path.basename(p), q)]
        folder_nodes: Dict[tuple, str] = {}
        for full in filtered:
            try: rel = os.path.relpath(full, root)
            except Exception: rel = os.path.basename(full)
            parts = rel.split(os.sep); parent_id = ''; path_accum: List[str] = []
            for i, part in enumerate(parts):
                path_accum.append(part); is_file = (i == len(parts)-1); key = tuple(path_accum)
                if is_file:
                    item_id = self.paa_tree.insert(parent_id, 'end', text=part)
                    self._paa_tree_paths[item_id] = full
                else:
                    if key not in folder_nodes:
                        folder_nodes[key] = self.paa_tree.insert(parent_id, 'end', text=part)
                    parent_id = folder_nodes[key]

    def _rebuild_rvmat_list(self):
        self.list_rvmat.delete(0, tk.END)
        q = self.rv_filter_var.get().strip()
        for base in self._all_rvmat_basenames:
            if self._match(base, q): self.list_rvmat.insert(tk.END, base)

    def _rebuild_favorites_list(self):
        if not hasattr(self, "fav_tree"):
            return
        self.fav_tree.delete(*self.fav_tree.get_children())
        self._favorite_items.clear()
        for f in self.favorites:
            typ = "PAA" if f.lower().endswith(".paa") else ("RVMAT" if f.lower().endswith(".rvmat") else "?")
            name = os.path.basename(f)
            folder = os.path.dirname(f)
            iid = self.fav_tree.insert("", "end", values=(typ, name, folder), tags=(typ,))
            self._favorite_items[iid] = f

    def _update_counters(self):
        total_paa = sum(len(v) for v in self.paa_map.values())
        shown_paa = len(self._paa_tree_paths)
        total_rv = sum(len(v) for v in self.rvmat_map.values())
        shown_rv = self.list_rvmat.size()
        self.counters_var.set(f"PAA {total_paa} (shown {shown_paa}) | RVMAT {total_rv} (shown {shown_rv})")

    # -------- Selection Handlers --------
    def _resolve_basename(self, name: Optional[str], mapping: Dict[str, List[str]]) -> Optional[str]:
        if not name: return None
        return mapping.get(name.lower(), [None])[0]

    def on_select_paa_tree(self, event):
        sel_items = self.paa_tree.selection()
        if not sel_items:
            return
        item_id = sel_items[0]
        full = self._paa_tree_paths.get(item_id)
        if not full or os.path.isdir(full):
            return
        norm_full = full.replace('/', '\\') if sys.platform.startswith('win') else full
        self.selected_path_var.set(norm_full)
        self._preview_png_for_paa(full)

    def on_select_rvmat(self, event):
        sel = self._get_selection(self.list_rvmat)
        if not sel:
            return
        full = self._resolve_basename(sel, self.rvmat_map)
        if not full:
            return
        norm_full = full.replace('/', '\\') if sys.platform.startswith('win') else full
        self.selected_path_var.set(norm_full)
        txt = read_text_safely(full)
        self.text_rvmat.delete('1.0', tk.END)
        self.text_rvmat.insert(tk.END, txt)
        self.list_rvmat_refs.delete(0, tk.END)
        refs = sorted(set(m.group(1) for m in PAA_REF_RE.finditer(txt)))
        for r in refs:
            self.list_rvmat_refs.insert(tk.END, r)

   

    def on_select_rvmat_ref(self, event):
        sel = self._get_selection(self.list_rvmat_refs)
        if not sel:
            return
        full = self._resolve_basename(os.path.basename(sel), self.paa_map)
        if full:
            norm_full = full.replace('/', '\\') if sys.platform.startswith('win') else full
            self.selected_path_var.set(norm_full)
            self._preview_png_for_paa(full)

    def on_select_favorite(self, event):
        sel = self.fav_tree.selection()
        if not sel:
            return
        iid = sel[0]
        path = self._favorite_items.get(iid)
        if not path:
            return
        norm_path = path.replace('/', '\\') if sys.platform.startswith('win') else path
        self.selected_path_var.set(norm_path)
        if path.lower().endswith('.rvmat'):
            txt = read_text_safely(path)
            self.text_rvmat.delete('1.0', tk.END)
            self.text_rvmat.insert(tk.END, txt)
            self.list_rvmat_refs.delete(0, tk.END)
            refs = sorted(set(m.group(1) for m in PAA_REF_RE.finditer(txt)))
            for r in refs:
                self.list_rvmat_refs.insert(tk.END, r)
        elif path.lower().endswith('.paa'):
            self._preview_png_for_paa(path)

    # -------- Favorites --------
    def _load_favorites(self):
        try:
            if os.path.isfile(self.fav_file):
                with open(self.fav_file, 'r', encoding='utf-8') as f:
                    self.favorites = json.load(f)
        except Exception:
            self.favorites = []

    def _save_favorites(self):
        try:
            with open(self.fav_file, 'w', encoding='utf-8') as f:
                json.dump(self.favorites, f, indent=2)
        except Exception:
            pass

    def add_favorite(self):
       
        p = self.selected_path_var.get().strip()
        if not p or not os.path.isfile(p): return
        if p not in self.favorites:
            self.favorites.append(p); self._save_favorites(); self._rebuild_favorites_list()

    def remove_favorite(self):
        sel = self.fav_tree.selection()
        if not sel:
            return
        iid = sel[0]
        path = self._favorite_items.get(iid)
        if not path:
            return
        try:
            self.favorites.remove(path)
        except ValueError:
            pass
        self._save_favorites()
        self._rebuild_favorites_list()

    # -------- Preview / Utility --------
    def _pal2pace_available(self) -> bool:
        return bool(self.pal2pace_path and os.path.isfile(self.pal2pace_path))

    def _convert_paa_to_png(self, paa_full: str, png_full: str) -> bool:
        if not self._pal2pace_available():
            if hasattr(self, "status_var"):
                self.status_var.set("Pal2PacE not configured; cannot convert preview.")
            return False
        exe = self.pal2pace_path  # already validated by _pal2pace_available
        try:
            png_dir = os.path.dirname(png_full)
            if png_dir and not os.path.isdir(png_dir):
                os.makedirs(png_dir, exist_ok=True)
            result = subprocess.run(
                [exe, paa_full, png_full],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0 and os.path.isfile(png_full):
                if hasattr(self, "status_var"):
                    self.status_var.set(f"Generated PNG via Pal2PacE for {os.path.basename(paa_full)}")
                return True
            detail = (result.stderr or result.stdout or "").strip()
            message = "Pal2PacE failed"
            if detail:
                message += f": {detail}"
            if hasattr(self, "status_var"):
                self.status_var.set(message)
        except Exception as e:
            if hasattr(self, "status_var"):
                self.status_var.set(f"Pal2PacE error: {e}")
        return False

    def _convert_png_to_paa(self, png_full: str, paa_full: str) -> bool:
        if not self._pal2pace_available():
            if hasattr(self, "status_var"):
                self.status_var.set("Pal2PacE not configured; cannot convert to PAA.")
            return False
        exe = self.pal2pace_path
        try:
            paa_dir = os.path.dirname(paa_full)
            if paa_dir and not os.path.isdir(paa_dir):
                os.makedirs(paa_dir, exist_ok=True)
            result = subprocess.run(
                [exe, png_full, paa_full],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0 and os.path.isfile(paa_full):
                if hasattr(self, "status_var"):
                    self.status_var.set(f"Converted {os.path.basename(png_full)} to PAA")
                return True
            detail = (result.stderr or result.stdout or "").strip()
            message = "Pal2PacE PNG→PAA failed"
            if detail:
                message += f": {detail}"
            if hasattr(self, "status_var"):
                self.status_var.set(message)
        except Exception as e:
            if hasattr(self, "status_var"):
                self.status_var.set(f"Pal2PacE PNG→PAA error: {e}")
        return False

    def _preview_png_for_paa(self, paa_full: str):
        png = os.path.splitext(paa_full)[0] + '.png'
        if os.path.isfile(png):
            self._show_image(png)
        else:
            if self._convert_paa_to_png(paa_full, png) and os.path.isfile(png):
                self._show_image(png)
                return
            message = [f"No PNG companion found for:\n{os.path.basename(paa_full)}"]
            if self._pal2pace_available():
                message.append("Pal2PacE conversion failed or produced no PNG.")
            else:
                message.append("Pal2PacE not configured; unable to auto-convert.")
            self._orig_image = None; self._clear_canvas()
            self._set_canvas_text("\n".join(message))
            self.zoom_label.configure(text="Zoom: —")

    def _show_image(self, path: str):
        if not PIL_OK:
            self._orig_image = None; self._clear_canvas()
            self._set_canvas_text("Install Pillow (pip install pillow) for image preview")
            self.zoom_label.configure(text="Zoom: —"); return
        try:
            self._orig_image = Image.open(path)
            self._zoom_mode = 'fit'; self._scale = 1.0; self._pan_offset = [0,0]
            self._redraw_preview()
        except Exception as e:
            self._orig_image = None; self._clear_canvas()
            self._set_canvas_text(f"Failed to open image:\n{path}\n{e}")
            self.zoom_label.configure(text="Zoom: —")

    def _current_fit_scale(self) -> float:
        cw = max(self.canvas.winfo_width(), 1); ch = max(self.canvas.winfo_height(), 1)
        iw, ih = self._orig_image.size
        return max(0.01, min((cw-8)/iw, (ch-8)/ih))

    def _redraw_preview(self):
        self.canvas.delete('all')
        if not self._orig_image: return
        iw, ih = self._orig_image.size
        scale = self._current_fit_scale() if self._zoom_mode == 'fit' else max(0.05, min(32.0, self._scale))
        new_w = max(1, int(iw*scale)); new_h = max(1, int(ih*scale))
        im = self._orig_image.resize((new_w, new_h), Image.NEAREST)
        self._img_tk = ImageTk.PhotoImage(im)
        cw = max(self.canvas.winfo_width(), 1); ch = max(self.canvas.winfo_height(), 1)
        cx, cy = cw//2 + self._pan_offset[0], ch//2 + self._pan_offset[1]
        self.canvas.create_image(cx, cy, image=self._img_tk)
        self.zoom_label.configure(text=f"Zoom: {int(round(scale*100))}%")

    def _preview_fit(self):
        self._zoom_mode = 'fit'; self._pan_offset = [0, 0]; self._redraw_preview()

    def _preview_one_to_one(self):
        self._zoom_mode = 'scale'; self._scale = 1.0; self._pan_offset = [0, 0]; self._redraw_preview()

    def _on_canvas_press(self, event):
        self._pan_start = (event.x, event.y)

    def _on_canvas_drag(self, event):
        if not self._pan_start: return
        dx = event.x - self._pan_start[0]; dy = event.y - self._pan_start[1]
        self._pan_start = (event.x, event.y)
        self._pan_offset[0] += dx; self._pan_offset[1] += dy
        self._redraw_preview()

    def _on_canvas_scroll(self, event):
        if not self._orig_image: return
        delta = 0
        if hasattr(event, "delta") and event.delta != 0:
            delta = 1 if event.delta > 0 else -1
        else:
            if getattr(event, "num", None) == 4: delta = 1
            elif getattr(event, "num", None) == 5: delta = -1
        if delta == 0: return
        fine = bool(event.state & 0x0004)  # Ctrl modifier
        step = 0.1 if fine else 0.2
        if self._zoom_mode == 'fit':
            self._zoom_mode = 'scale'
            self._scale = self._current_fit_scale()
        self._scale = max(0.05, min(32.0, self._scale * (1.0 + step*delta)))
        self._redraw_preview()

    def _clear_canvas(self):
        self.canvas.delete('all')

    def _set_canvas_text(self, s: str):
        cw = max(self.canvas.winfo_width(), 100); ch = max(self.canvas.winfo_height(), 100)
        self.canvas.create_text(cw//2, ch//2, text=s, fill="#ddd", justify='center', width=cw-40)

    def open_selected_in_explorer(self):
        p = self.selected_path_var.get().strip()
        if not p or not os.path.exists(p):
            messagebox.showinfo("Open", "No valid selected file path"); return
        self._open_path(p)

    def _on_double_click_tree(self, event):
        sel = self.paa_tree.selection()
        if not sel: return
        full = self._paa_tree_paths.get(sel[0])
        if full and os.path.exists(full): self._open_path(full)

    def _on_double_click_rvlist(self, event):
        sel = self._get_selection(self.list_rvmat)
        if not sel: return
        full = self._resolve_basename(sel, self.rvmat_map)
        if full and os.path.exists(full): self._open_path(full)

    def _on_double_click_rvref(self, event):
        sel = self._get_selection(self.list_rvmat_refs)
        if not sel: return
        full = self._resolve_basename(os.path.basename(sel), self.paa_map)
        if full and os.path.exists(full): self._open_path(full)

    def _on_double_click_fav(self, event):
        item = self.fav_tree.identify_row(event.y)
        if not item:
            sel = self.fav_tree.selection()
            item = sel[0] if sel else None
        else:
            self.fav_tree.selection_set(item)
        path = self._favorite_items.get(item) if item else None
        if path and os.path.exists(path):
            self._open_path(path)

    def _open_path(self, path: str):
        if sys.platform.startswith('win'):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == 'darwin':
            import subprocess; subprocess.run(['open', path], check=False)
        else:
            import subprocess; subprocess.run(['xdg-open', path], check=False)

    def copy_selected_to_clipboard(self):
        p = self.selected_path_var.get().strip()
        if not p:
            return
        try:
            win_path = p.replace('/', '\\') if sys.platform.startswith('win') else p
            self.clipboard_clear()
            self.clipboard_append(win_path)
            self.status_var.set("Copied to clipboard.")
        except Exception:
            pass

    def _copy_widget_text(self, widget: tk.Text):
        try:
            data = widget.get("1.0", tk.END).strip()
            if not data:
                self.status_var.set("Nothing to copy.")
                return
            self.clipboard_clear()
            self.clipboard_append(data)
            self.status_var.set("RVMat text copied.")
        except Exception:
            pass

    def _get_selection(self, lb: tk.Listbox) -> Optional[str]:
        # Deprecated: only used for Listbox, not Treeview. Kept for compatibility.
        try:
            sel = lb.curselection()
        except Exception:
            return None
        if not sel:
            return None
        try:
            return lb.get(sel[0])
        except Exception:
            return None

    def _normal_update_readouts(self):
        """Update numeric readouts for sliders"""
        try:
            self.normal_strength_readout.configure(text=f"{self.normal_strength.get():.1f}")
            self.normal_blur_readout.configure(text=f"{self.normal_blur.get():.1f}")
        except:
            pass

    def _normal_browse_file(self, path_var):
        """Browse for input heightmap file"""
        filename = filedialog.askopenfilename(
            title="Select Heightmap",
            filetypes=[("PNG Images", "*.png"), ("All Files", "*.*")]
        )
        if filename:
            path_var.set(filename)
            # Auto-suggest output filename
            base = os.path.splitext(filename)[0]
            self.normal_output_var.set(base + "_nohq.png")

    def _normal_use_selected(self, path_var):
        """Use the PNG companion of the selected PAA file"""
        sel_path = self.selected_path_var.get().strip()
        if not sel_path:
            messagebox.showinfo("No Selection", "Please select a .paa file first.")
            return
        if not sel_path.lower().endswith('.paa'):
            messagebox.showinfo("Invalid Selection", "Please select a .paa file.")
            return
        
        png_path = sel_path[:-4] + '.png'
        if os.path.exists(png_path):
            path_var.set(png_path)
            # Auto-suggest output path
            base_name = os.path.splitext(png_path)[0]
            self.normal_output_var.set(base_name + '_nohq.png')
            self.status_var.set(f"Using companion PNG: {os.path.basename(png_path)}")
        else:
            messagebox.showinfo("Not Found", f"Companion PNG not found: {os.path.basename(png_path)}")

    def _normal_browse_output(self):
        """Browse for output file location"""
        filename = filedialog.asksaveasfilename(
            title="Save Normal Map As",
            defaultextension=".png",
            filetypes=[("PNG Images", "*.png")]
        )
        if filename:
            self.normal_output_var.set(filename)

    def _normal_update_preview(self):
        """Update the normal map preview"""
        self._normal_update_readouts()
        
        try:
            input_path = self.normal_path_var.get().strip()
            if not input_path or not os.path.exists(input_path):
                # Clear preview if no valid input
                self.normal_preview_canvas.delete("all")
                self.normal_preview_canvas.create_text(
                    200, 150, text="No input image", fill="white", 
                    font=("Segoe UI", 12), anchor="center"
                )
                return
            
            # Load and generate preview normal map
            with Image.open(input_path) as img:
                # Convert to grayscale for heightmap
                if img.mode != 'L':
                    img = img.convert('L')
                
                # Apply blur if specified
                if self.normal_blur.get() > 0:
                    img = img.filter(ImageFilter.GaussianBlur(radius=self.normal_blur.get()))
                
                # Generate normal map with selected algorithm
                algorithm = self.normal_algorithm.get()
                strength = self.normal_strength.get()
                
                if algorithm == "Sobel":
                    normal = self._generate_normal_sobel(img, strength)
                elif algorithm == "Scharr":
                    normal = self._generate_normal_scharr(img, strength)
                elif algorithm == "Prewitt":
                    normal = self._generate_normal_prewitt(img, strength)
                else:  # Central Difference
                    normal = self._generate_normal_central_diff(img, strength)
                
                # Apply modifications
                if self.normal_invert_x.get() or self.normal_invert_y.get():
                    normal = self._invert_normal_channels(normal)
                
                if self.normal_detail_blend.get():
                    normal = self._blend_with_flat_normal(normal)
                
                # Resize for preview (max 400x400)
                preview_size = (400, 400)
                if normal.size[0] > preview_size[0] or normal.size[1] > preview_size[1]:
                    normal.thumbnail(preview_size, Image.Resampling.LANCZOS)
                
                # Convert to PhotoImage
                self.normal_preview_image = ImageTk.PhotoImage(normal)
                
                # Display in canvas
                self.normal_preview_canvas.delete("all")
                canvas_width = self.normal_preview_canvas.winfo_width() or 400
                canvas_height = self.normal_preview_canvas.winfo_height() or 300
                
                x = (canvas_width - normal.size[0]) // 2
                y = (canvas_height - normal.size[1]) // 2
                
                self.normal_preview_canvas.create_image(x, y, anchor=tk.NW, image=self.normal_preview_image)
                
        except Exception as e:
            # Show error in canvas
            self.normal_preview_canvas.delete("all")
            self.normal_preview_canvas.create_text(
                200, 150, text=f"Preview Error:\n{str(e)}", fill="red",
                font=("Segoe UI", 10), anchor="center", justify="center"
            )

    def _generate_normal_sobel(self, heightmap, strength):
        """Generate normal map using Sobel operator"""
        import numpy as np
        
        # Convert to numpy array
        height_array = np.array(heightmap, dtype=np.float32) / 255.0
        
        # Sobel kernels
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
        
        # Apply convolution
        try:
            from scipy import ndimage
            dx = ndimage.convolve(height_array, sobel_x, mode='wrap' if self.normal_wrap_edges.get() else 'reflect')
            dy = ndimage.convolve(height_array, sobel_y, mode='wrap' if self.normal_wrap_edges.get() else 'reflect')
        except ImportError:
            # Fallback without scipy
            dx, dy = self._manual_sobel_convolution(height_array, strength)
        
        return self._create_normal_from_gradients(dx, dy, strength)

    def _manual_sobel_convolution(self, height_array, strength):
        """Manual Sobel convolution without scipy"""
        import numpy as np
        
        h, w = height_array.shape
        dx = np.zeros_like(height_array)
        dy = np.zeros_like(height_array)
        
        # Simple gradient calculation
        for y in range(1, h-1):
            for x in range(1, w-1):
                dx[y, x] = (height_array[y, x+1] - height_array[y, x-1]) * 0.5
                dy[y, x] = (height_array[y+1, x] - height_array[y-1, x]) * 0.5
        
        return dx, dy

    def _generate_normal_scharr(self, heightmap, strength):
        """Generate normal map using Scharr operator"""
        import numpy as np
        
        height_array = np.array(heightmap, dtype=np.float32) / 255.0
        
        try:
            from scipy import ndimage
            # Scharr kernels (more accurate than Sobel)
            scharr_x = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float32)
            scharr_y = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=np.float32)
            
            dx = ndimage.convolve(height_array, scharr_x, mode='wrap' if self.normal_wrap_edges.get() else 'reflect')
            dy = ndimage.convolve(height_array, scharr_y, mode='wrap' if self.normal_wrap_edges.get() else 'reflect')
        except ImportError:
            # Fallback to simple gradient
            dx, dy = self._manual_sobel_convolution(height_array, strength)
        
        return self._create_normal_from_gradients(dx, dy, strength)

    def _generate_normal_prewitt(self, heightmap, strength):
        """Generate normal map using Prewitt operator"""
        import numpy as np
        
        height_array = np.array(heightmap, dtype=np.float32) / 255.0
        
        try:
            from scipy import ndimage
            # Prewitt kernels
            prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
            prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
            
            dx = ndimage.convolve(height_array, prewitt_x, mode='wrap' if self.normal_wrap_edges.get() else 'reflect')
            dy = ndimage.convolve(height_array, prewitt_y, mode='wrap' if self.normal_wrap_edges.get() else 'reflect')
        except ImportError:
            # Fallback to simple gradient
            dx, dy = self._manual_sobel_convolution(height_array, strength)
        
        return self._create_normal_from_gradients(dx, dy, strength)

    def _generate_normal_central_diff(self, heightmap, strength):
        """Generate normal map using central difference"""
        import numpy as np
        
        height_array = np.array(heightmap, dtype=np.float32) / 255.0
        h, w = height_array.shape
        
        # Central difference approximation
        dx = np.zeros_like(height_array)
        dy = np.zeros_like(height_array)
        
        if self.normal_wrap_edges.get():
            # Wrap around edges
            dx[:, 1:-1] = (height_array[:, 2:] - height_array[:, :-2]) * 0.5
            dx[:, 0] = (height_array[:, 1] - height_array[:, -1]) * 0.5
            dx[:, -1] = (height_array[:, 0] - height_array[:, -2]) * 0.5
            
            dy[1:-1, :] = (height_array[2:, :] - height_array[:-2, :]) * 0.5
            dy[0, :] = (height_array[1, :] - height_array[-1, :]) * 0.5
            dy[-1, :] = (height_array[0, :] - height_array[-2, :]) * 0.5
        else:
            # Clamp edges
            dx[:, 1:-1] = (height_array[:, 2:] - height_array[:, :-2]) * 0.5
            dx[:, 0] = height_array[:, 1] - height_array[:, 0]
            dx[:, -1] = height_array[:, -1] - height_array[:, -2]
            
            dy[1:-1, :] = (height_array[2:, :] - height_array[:-2, :]) * 0.5
            dy[0, :] = height_array[1, :] - height_array[0, :]
            dy[-1, :] = height_array[-1, :] - height_array[-2, :]
        
        return self._create_normal_from_gradients(dx, dy, strength)

    def _create_normal_from_gradients(self, dx, dy, strength):
        """Create normal map from gradient arrays"""
        import numpy as np
        
        dx *= strength
        dy *= strength
        
        # Calculate normals
        length = np.sqrt(dx*dx + dy*dy + 1.0)
        normal_x = dx / length
        normal_y = dy / length
        normal_z = 1.0 / length
        
        # Convert to 0-255 range
        r = ((normal_x + 1.0) * 127.5).astype(np.uint8)
        g = ((normal_y + 1.0) * 127.5).astype(np.uint8)
        b = ((normal_z + 1.0) * 127.5).astype(np.uint8)
        
        normal_array = np.stack([r, g, b], axis=2)
        return Image.fromarray(normal_array, 'RGB')

    def _invert_normal_channels(self, normal_img):
        """Invert X and/or Y channels of normal map"""
        import numpy as np
        
        normal_array = np.array(normal_img)
        
        if self.normal_invert_x.get():
            # Invert red channel (X)
            normal_array[:, :, 0] = 255 - normal_array[:, :, 0]
        
        if self.normal_invert_y.get():
            # Invert green channel (Y)
            normal_array[:, :, 1] = 255 - normal_array[:, :, 1]
        
        return Image.fromarray(normal_array, 'RGB')

    def _blend_with_flat_normal(self, normal_img):
        """Blend normal map with flat normal (128,128,255) for detail-only effect"""
        import numpy as np
        
        normal_array = np.array(normal_img, dtype=np.float32)
        flat_normal = np.full_like(normal_array, [128, 128, 255], dtype=np.float32)
        
        # Blend 50/50 with flat normal
        blended = (normal_array + flat_normal) * 0.5
        
        return Image.fromarray(blended.astype(np.uint8), 'RGB')

    def _normal_generate(self):
        """Generate and save the final normal map"""
        try:
            input_path = self.normal_path_var.get().strip()
            output_path = self.normal_output_var.get().strip()
            
            if not input_path:
                messagebox.showerror("Error", "Please select an input heightmap file.")
                return
            
            if not output_path:
                messagebox.showerror("Error", "Please specify an output file path.")
                return
            
            if not os.path.exists(input_path):
                messagebox.showerror("Error", "Input file does not exist.")
                return
            
            # Generate normal map at full resolution
            with Image.open(input_path) as img:
                if img.mode != 'L':
                    img = img.convert('L')
                
                # Apply blur if specified
                if self.normal_blur.get() > 0:
                    img = img.filter(ImageFilter.GaussianBlur(radius=self.normal_blur.get()))
                
                # Generate normal map with selected algorithm
                algorithm = self.normal_algorithm.get()
                strength = self.normal_strength.get()
                
                if algorithm == "Sobel":
                    normal = self._generate_normal_sobel(img, strength)
                elif algorithm == "Scharr":
                    normal = self._generate_normal_scharr(img, strength)
                elif algorithm == "Prewitt":
                    normal = self._generate_normal_prewitt(img, strength)
                else:  # Central Difference
                    normal = self._generate_normal_central_diff(img, strength)
                
                # Apply modifications
                if self.normal_invert_x.get() or self.normal_invert_y.get():
                    normal = self._invert_normal_channels(normal)
                
                if self.normal_detail_blend.get():
                    normal = self._blend_with_flat_normal(normal)
                
                # Save the normal map
                normal.save(output_path)
                
                # Convert to PAA
                paa_path = output_path.rsplit('.', 1)[0] + '.paa'
                try:
                    self.status_var.set("Converting to PAA...")
                    self.update()  # Force UI update to show status
                    
                    success = self._convert_png_to_paa(output_path, paa_path)
                    if success:
                        self.status_var.set(f"Normal map generated: {os.path.basename(output_path)} & {os.path.basename(paa_path)}")
                        messagebox.showinfo("Success", f"Normal map generated:\n• PNG: {output_path}\n• PAA: {paa_path}")
                    else:
                        self.status_var.set(f"Normal map saved as PNG only: {os.path.basename(output_path)}")
                        messagebox.showwarning("Partial Success", f"Normal map PNG saved successfully:\n{output_path}\n\nPAA conversion failed. Please convert manually using TexView or similar tool.")
                except Exception as paa_error:
                    self.status_var.set(f"Normal map saved as PNG only: {os.path.basename(output_path)}")
                    messagebox.showwarning("Partial Success", f"Normal map PNG saved successfully:\n{output_path}\n\nPAA conversion failed: {str(paa_error)}")
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate normal map:\n{str(e)}")
            self.status_var.set("Error generating normal map")

    # persist geometry and sash positions
    def _on_close(self):
        try:
            self.settings["geometry"] = self.wm_geometry()
            try:
                if hasattr(self, "paa_split"):
                    pos = self.paa_split.sashpos(0)
                    # Only save if not collapsed
                    if pos > 100:
                        self.settings["paa_split"] = pos
                    else:
                        self.settings["paa_split"] = None
            except Exception:
                pass
            # Clean up old splitter settings
            self.settings.pop("rv_split", None)
            self.settings.pop("rv_stack_sashes", None)
            self.settings.pop("rv_detail_split", None)
            save_settings(self.settings)
        finally:
            self.destroy()

def main():
    app = App(); app.mainloop()

if __name__ == '__main__':
    main()
