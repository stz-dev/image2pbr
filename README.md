<div align="center">

# Image2PBR

**Turn any texture photo into a full PBR material for Blender: roughness, metallic, normal, height and AO.**
The AI picks the settings, the maps are computed from your own pixels.

[![Tests](https://github.com/stz-dev/image2pbr/actions/workflows/tests.yml/badge.svg)](https://github.com/stz-dev/image2pbr/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Blender](https://img.shields.io/badge/Blender-4.x%20%7C%205.x-orange)
![AI](https://img.shields.io/badge/AI-Gemini%20%2B%20Qwen%20(free%20tiers)-8A2BE2)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Quick start](#-quick-start) ·
[Features](#-features) ·
[How it works](#-how-it-works) ·
[Blender](#-using-the-maps-in-blender) ·
[FAQ](#-faq--troubleshooting)

<img src="docs/main.png" alt="Image2PBR: source texture, generated map, parameters" width="900">

</div>

```
texture photo ──► roughness · metallic · normal · height · ambient occlusion
               ──► basecolor.png (with baked light removed)
               ──► blender_setup.py (builds the whole material in one click)
```

## ✨ Why Image2PBR?

Most "image → PBR" tools either **paint the maps with a neural network** (fast, but they often invent
details that are not in your texture) or make you **tune every map by hand**. Image2PBR sits in between:

|                                   | Neural "paint the map" tools | Manual tools | **Image2PBR** |
|-----------------------------------|:---:|:---:|:---:|
| Maps line up exactly with the photo | ⚠️ not always | ✅ | ✅ computed from your pixels |
| Understands *what* the material is | ✅ | ❌ you decide | ✅ Qwen / Gemini describe it |
| Every value can be fine-tuned     | ❌ | ✅ | ✅ ~20 sliders per map |
| Ready Blender material            | varies | ❌ | ✅ one script |
| Needs a GPU                       | often | ❌ | ❌ runs on any PC |

The AI only **chooses parameters** ("the orange-brown patches are rust → rough, not metallic; the dark lines
are recessed"). Every map is then calculated from the image itself, so nothing random appears.

## 🚀 Quick start

1. **Download** the project (`Code → Download ZIP`) or `git clone https://github.com/stz-dev/image2pbr`.
2. **Run** it: Windows – double-click `run.bat`; Linux / macOS – `./run.sh`.
   The first start creates a virtual environment and installs everything (Python 3.10+ required).
3. **Open** <http://127.0.0.1:7860>, upload a texture and press **⚡ Generate ALL**.

<details>
<summary>Manual install</summary>

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
</details>

### Free API keys (optional)

The AI part uses two free keys. Paste them in the app: **Settings → Save & test keys**. Without keys
the presets and all sliders still work.

| Service | Role | Get a key |
|---|---|---|
| Google **Gemini** | chooses the generator settings | <https://aistudio.google.com/apikey> |
| **Groq** (Qwen vision) | describes the texture | <https://console.groq.com/keys> |

Prefer one service? Switch to **Gemini-only mode** in Settings: no Groq key needed, 1 request per image.

## 📦 Features

**Maps & quality**
- 5 maps: roughness, metallic, normal (OpenGL / Blender), height, ambient occlusion.
- **16-bit PNG** for height and normal, so there is no banding in Blender.
- **Base colour clean-up** removes baked light and shadow, tames glare and lifts deep shadows.
- **Make seamless** turns a photo into a tileable texture (variance-preserving blend, no washed-out seam).
- Borders are handled correctly: edges wrap around only when the image really tiles, so plain photos get no bands along the edges.
- Reads 16-bit PNG/TIFF, images with transparency, greyscale images and phone photos with EXIF rotation.

**Control**
- ~20 parameters per map: source channel, blur, baked-light removal, CLAHE, levels, gamma, contrast,
  sharpening, per-colour values, metallic mask clean-up, multi-scale normal detail, AO radius and more.
- **Material of each colour**: a table with one row per palette colour, where you set roughness, metallic
  and height and add a label (*rust*, *bare steel*). The AI reads your labels too.
- **Your own palette**: add colours with an eyedropper (click the image) or a colour picker, change a
  colour's hex, remove colours, or go back to the automatic palette (up to 12 colours).
- Built-in presets (metal, rusty metal, wood, stone, fabric, plastic) and **your own named presets**.
- **Undo** per map, a gallery of all generated maps, dark theme.

**Preview & export**
- **Real-time 3D viewer** (WebGL, in the browser): sphere / plane / cube, orbit and zoom, a strength
  slider for every map, height as bump or real displacement, light controls, PNG screenshot,
  standalone `viewer.html`.
- **ZIP export**: all maps, `basecolor.png`, `params.json` and `blender_setup.py`.
- **Batch mode**: a whole folder of textures into one ZIP (AI, preset or current sliders).

**Fast and light on AI limits**
- All 5 maps at 2048 px render in **under a second** on a laptop CPU (shared height field, parallel
  rendering, large blurs on a downscaled copy).
- **One Gemini request returns the settings of all 5 maps.**
- Every AI answer is cached on disk: the same image + hint + model is never sent twice, even after a restart.
- Changing the palette size or the seamless option does not trigger a new Qwen request.
- No retries when the daily quota is used up. A counter in Settings shows requests sent vs. answers taken from the cache.

<p align="center">
  <img src="docs/maps.png" alt="Source texture and the generated roughness, metallic, normal, height and AO maps" width="900">
</p>

## 🧠 How it works

```
 image ──► k-means colour palette
   │
   ├──► Qwen (Groq): "orange-brown patches = rust, matte, slightly raised;
   │                  grey areas = bare steel, glossy; dark lines = scratches"
   │                        │
   │                        ▼
   │     Gemini: one JSON with the settings of all maps
   │     (per-colour values + channel / contrast / blur / threshold / ...)
   │                        │
   ▼                        ▼
 pixels of YOUR image ──► roughness · metallic · normal · height · AO
```

- **Detail** comes from the image (the chosen channel, cleaned of baked lighting and tone-mapped).
- **Regions** come from the palette: each colour gets its own value, with soft borders between regions.
- Pixel sizes are defined for a 1024 px image and scale automatically, so the preview matches the full-size export.

## 🎨 3D preview

<p align="center">
  <img src="docs/preview.png" alt="Interactive 3D viewer with strength sliders for every map" width="900">
</p>

Maps you have not generated yet are rendered from the current sliders, so the viewer always shows the full material.

## 🟠 Using the maps in Blender

1. Extract the ZIP, **all files into one folder**.
2. Blender → **Scripting** tab → **Open** `blender_setup.py` → **Run Script**.
3. The material `Image2PBR` is created and assigned to the active object.
   Change `TILING`, `DISPLACEMENT` or `AO_STRENGTH` at the top of the script if needed.

Works in Blender 4.x and 5.x. Prefer to wire it yourself? Load every map except base colour with
**Color Space = Non-Color** and connect the normal map through a **Normal Map** node (OpenGL format).

<p align="center">
  <img src="docs/blender.png" alt="Material created in Blender by blender_setup.py" width="800">
</p>

## 💡 Tips

- Shadows or a light spot baked into the photo? Raise **Remove baked lighting** (maps) and the **Base colour clean-up** slider.
- Metallic should usually be a clean mask: set *Binarize* close to 1.
- Is the AI wrong about a colour? Edit the description text and press *Generate* again. Your text is used as-is.
- Want a fresh AI answer instead of the cached one? Tick **Ask the AI again**.

## ❓ FAQ / Troubleshooting

<details>
<summary><b>"Rate limit (429)" or "DAILY quota"</b></summary>

Free tiers have per-minute and per-day limits that change over time. For the per-minute limit, wait a
minute. For the daily limit, pick another model in Settings, use another key/project or wait for the
reset. Your limits: [Gemini](https://aistudio.google.com/rate-limit) ·
[Groq](https://console.groq.com/settings/limits). Results you already generated are cached and cost nothing.
</details>

<details>
<summary><b>"Model not found"</b></summary>

Settings → *Refresh model lists* → pick another model. The app also switches to the newest Qwen model automatically.
</details>

<details>
<summary><b>Blender: <code>Cannot read '...png'</code></b></summary>

The script could not find the maps. Extract the **whole ZIP** (do not run the script from inside the
archive) and keep `blender_setup.py` next to the PNG files, or set `TEXTURE_DIR` at the top of the script.
The error message lists every folder it searched.
</details>

<details>
<summary><b>"Cannot reach the server"</b></summary>

Check your internet / VPN. Groq or Google may be blocked in some regions.
</details>

<details>
<summary><b>The normal map is too noisy or too flat</b></summary>

Change *Blur*, *Bump strength* and the fine / medium / coarse weights. For photos, raise *Remove baked lighting*.
</details>

## 🔒 Privacy

Everything runs on your computer. Only the AI requests leave it: the image (downscaled to 768 px) goes to
Groq for the description in the default mode, and to Gemini only in Gemini-only mode or when *Also send
the image to Gemini* is ticked. On free tiers the providers may use requests to improve their products. API keys are stored
only in your local, git-ignored `.env` file.

## 🛠 Development

```bash
pip install -r requirements.txt pytest
python -m pytest              # offline test suite, no keys needed
python selftest.py            # with your keys: real end-to-end check
```

<details>
<summary>Project layout</summary>

```
app.py                  entry point
image2pbr/
  pbr.py                map generation (palette, tone, maps, seamless, base colour clean-up)
  ai.py                 Groq/Qwen + Gemini clients, cache, request saving, error handling
  ui.py                 Gradio interface
  viewer.py             WebGL 3D viewer
  presets.py            built-in + user presets
  export.py             PNG/ZIP export and the Blender script
  settings.py           .env handling, models, AI mode
  samples.py            procedural test textures
tests/                  pytest suite
selftest.py             key check + full pipeline run
run.bat / run.sh        one-click launchers
```
</details>

Issues and pull requests are welcome.

## 🔗 Similar projects

- [DeepBump](https://github.com/HugoTini/DeepBump): machine-learning normal and height maps, as a Blender add-on.
- [Materialize](https://github.com/BoundingBoxSoftware/Materialize): standalone tool that converts photos to PBR maps (Windows).
- [Material Maker](https://github.com/RodZill4/material-maker): node-based procedural material editor.

## 📄 License

[MIT](LICENSE)
