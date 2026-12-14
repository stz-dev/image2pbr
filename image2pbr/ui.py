"""Gradio interface for Image2PBR."""
from __future__ import annotations

import copy
import functools
import io
import os
import tempfile
import time
import traceback
import zipfile

import gradio as gr
import numpy as np

from . import ai, export, pbr, presets, settings, viewer

OUT_DIR = str(settings.ROOT / "output")
PREVIEW_SIDE = 1024
SIZE_CHOICES = ["1024", "2048", "4096", "Original"]
HIST_LIMIT = 40
DEFAULT_MAPS = ["roughness", "metallic", "normal"]

# flat list of every parameter widget: (map, spec)
FLAT = [(m, sp) for m in pbr.MAPS for sp in pbr.spec(m)]

_last_error: dict = {"err": None}


# --------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------
def keys_help_md() -> str:
    return (
        "**How to get the free API keys**\n\n"
        f"1. **Gemini** (chooses the parameters) - [create a key in Google AI Studio]({settings.KEY_LINKS['gemini']})"
        " (sign in with a Google account, press *Create API key*).\n"
        f"2. **Groq / Qwen** (describes the texture) - [create a key in the Groq console]({settings.KEY_LINKS['groq']})"
        " (sign up, press *Create API Key*).\n"
        "3. Paste both keys in the **Settings** tab and press **Save & test keys**.\n\n"
        "Both services have a free tier. Without keys you can still use the presets and every slider.")


def status_md(results: dict | None = None) -> str:
    """Banner text: what works, what is missing."""
    if results is None:
        results = {s: ai.check_service(s) for s in ("gemini", "groq")}
    missing = [s for s, r in results.items() if r.get("missing")]
    lines = []
    for s, r in results.items():
        name = ai.SERVICE_NAMES[s]
        if r.get("missing"):
            lines.append(f"- ⚠️ **{name}**: no API key")
        elif r["ok"]:
            lines.append(f"- ✅ **{name}**: {r['message']}")
        else:
            lines.append(f"- ❌ **{name}**: {r['message']}")
    head = ""
    if len(missing) == 2:
        head = ("### 👋 Welcome! Two free API keys are needed for the AI features\n"
                + keys_help_md() + "\n\n")
    elif missing or any(not r["ok"] for r in results.values()):
        head = "### ⚠️ Some AI services are not working\nOpen the **Settings** tab to fix the keys.\n\n"
    return head + "\n".join(lines)


def explain_error(e: ai.AIError | Exception) -> str:
    if not isinstance(e, ai.AIError):
        return f"❌ **Unexpected error:** {e}\n\nDetails are in the console. You can still use presets and sliders."
    svc = ai.SERVICE_NAMES.get(e.service or "", "AI service")
    advice = {
        "key": f"Open **Settings** and paste a valid key. Create one: "
               f"{settings.KEY_LINKS.get(e.service or '', '')}",
        "limit": "Free-tier limit. Per-minute: wait a minute. Daily: pick another model in Settings or "
                 "use another key. Already generated results are cached.",
        "model": "Pick another model in **Settings** (press *Refresh model lists*).",
        "network": "Check your internet connection or VPN. Presets and sliders still work offline.",
        "response": "Try again. If it keeps happening, try another model in Settings.",
    }.get(e.kind, "Try again in a moment.")
    return f"❌ **{svc} failed.** {e}\n\n➡️ {advice}"


def guarded(fn):
    """Convert errors into a toast and remember the message for the persistent error box."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except gr.Error:
            raise
        except Exception as e:                      # noqa: BLE001 - UI boundary
            if not isinstance(e, ai.AIError):
                traceback.print_exc()
            _last_error["err"] = e
            raise gr.Error(str(e), print_exception=False)
    return wrapper


def show_error():
    e, _last_error["err"] = _last_error["err"], None
    return explain_error(e) if e else ""


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _to_rgb(src) -> np.ndarray:
    if src is None:
        raise gr.Error("Upload an image first.")
    return pbr.to_rgb8(src)


def _prep(src, seamless, blend, max_side=None) -> np.ndarray:
    """Source image (optionally downscaled first, which makes previews fast) + optional seamless."""
    rgb = pbr.fit(_to_rgb(src), max_side)
    return pbr.make_seamless(rgb, blend) if seamless else rgb


def _albedo(vals) -> dict:
    return pbr.sanitize_albedo({sp["key"]: v for sp, v in zip(pbr.ALBEDO, vals)})


def _gallery(maps: dict) -> list:
    return [(_show(_to_u8(maps[m])), m) for m in pbr.MAPS if m in (maps or {})]


def _ensure_pal(rgb, pal, k):
    if pal is not None and pal.get("custom"):        # the user's own palette is never replaced silently
        return pal
    k = int(k)
    if pal is None or len(pal["share"]) != k:
        pal = pbr.extract_palette(rgb, k)
    return pal


def _kk(pal, k) -> int:
    return len(pal["share"]) if pal else int(k)


# ---------------- per-colour material table
TABLE_HEADERS = ["#", "Colour (hex)", "Area %", "What it is (your label)", "Roughness 0..1", "Metallic 0..1",
                 "Height -1..1"]
# which list widget each value column writes to
TABLE_TARGETS = {4: [("roughness", "palette_values")], 5: [("metallic", "palette_values")],
                 6: [("height", "palette_heights"), ("normal", "palette_heights"), ("ao", "palette_heights")]}


def _parse_list(v) -> list:
    try:
        return [float(x) for x in str(v or "").replace(";", ",").split(",") if x.strip()]
    except ValueError:
        return []


def _widget_value(vals, map_name, key):
    for (m, sp), v in zip(FLAT, vals):
        if m == map_name and sp["key"] == key:
            return v
    return None


def _fmt(x) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".") if x is not None else ""


def _table(pal, vals) -> list:
    """One row per palette colour with the per-colour values currently in the sliders."""
    if not pal:
        return []
    cols = {c: _parse_list(_widget_value(vals, *TABLE_TARGETS[c][0])) for c in TABLE_TARGETS}
    rows = []
    for it in pbr.palette_info(pal):
        i = it["index"]
        rows.append([i, it["hex"], it["share_percent"], it["name"]]
                    + [_fmt(cols[c][i]) if i < len(cols[c]) else "" for c in (4, 5, 6)])
    return rows


def _table_rows(table) -> list:
    if table is None:
        return []
    if hasattr(table, "values"):                     # pandas DataFrame
        table = table.values.tolist()
    return [list(r) for r in table if r is not None and len(r) >= 7]


def _cell_float(v, lo, hi, label, row):
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
        return None
    try:
        x = float(str(v).replace(",", "."))
    except ValueError:
        raise gr.Error(f"Row #{row}, {label}: '{v}' is not a number.")
    return min(max(x, lo), hi)


def _list_updates(new_lists: dict, vals, amount_on: bool = False) -> list:
    """Widget updates that only touch the per-colour list boxes (and switch palette height on if needed)."""
    ups = []
    for (m, sp), v in zip(FLAT, vals):
        key = (m, sp["key"])
        if key in new_lists:
            ups.append(gr.update(value=", ".join(_fmt(x) for x in new_lists[key])))
        elif amount_on and sp["key"] == "palette_height_amount" and m in ("height", "normal", "ao") \
                and abs(float(v or 0)) < 1e-6:
            ups.append(gr.update(value=0.5 if m != "ao" else 0.3))
        else:
            ups.append(gr.update())
    return ups


def do_table_edit(table, src, pal, k, *vals):
    """Apply the edited table: colours/labels -> palette, values -> per-colour list boxes."""
    rows = _table_rows(table)
    if src is None or not pal or not rows:
        return [pal, gr.update()] + [gr.update()] * len(FLAT)
    rgb = _to_rgb(src)
    n = len(pal["share"])
    rows = rows[:n]
    old = pbr.palette_info(pal)
    colors, names, changed = [], [], False
    for r, it in zip(rows, old):
        try:
            c = pbr.hex_to_rgb(r[1]) if str(r[1] or "").strip() else pbr.hex_to_rgb(it["hex"])
        except ValueError as e:
            raise gr.Error(f"Row #{it['index']}: {e}")
        name = str(r[3] or "").strip()
        if name.lower() == "nan":
            name = ""
        changed |= ("#%02x%02x%02x" % c) != it["hex"] or name != it["name"]
        colors.append(c)
        names.append(name)
    if changed:
        pal = pbr.palette_edit(rgb, pal, colors=colors, names=names)

    limits = {4: (0, 1, "roughness"), 5: (0, 1, "metallic"), 6: (-1, 1, "height")}
    new_lists, heights_set = {}, False
    for c, targets in TABLE_TARGETS.items():
        lo, hi, label = limits[c]
        cells = [_cell_float(r[c], lo, hi, label, r[0]) for r in rows]
        if all(x is None for x in cells):
            values = []                               # column empty = no per-colour values
        else:
            default = 0.6 if c == 4 else 0.0          # neutral value for empty cells
            values = [default if x is None else x for x in cells]
            heights_set |= c == 6 and any(abs(x) > 1e-6 for x in values)
        for t in targets:
            new_lists[t] = values
    return [pal, pbr.palette_html(pal)] + _list_updates(new_lists, vals, heights_set)


def _fixed_columns(n: int) -> dict:
    """Gradio 6 renamed col_count -> column_count; support both."""
    import inspect
    params = inspect.signature(gr.Dataframe.__init__).parameters
    return {"column_count": (n, "fixed")} if "column_count" in params else {"col_count": (n, "fixed")}


def do_table_refresh(pal, *vals):
    return _table(pal, vals)


def _shift_lists(vals, remove: int) -> dict:
    """Remove one colour's value from every per-colour list (indices after it move up)."""
    out = {}
    for (m, sp), v in zip(FLAT, vals):
        if sp["kind"] == "list":
            lst = _parse_list(v)
            if remove < len(lst):
                del lst[remove]
            out[(m, sp["key"])] = lst
    return out


def _clear_lists(vals) -> dict:
    return {(m, sp["key"]): [] for (m, sp) in FLAT if sp["kind"] == "list"}


def do_pick_color(src, pal, k, pick_on, evt: gr.SelectData):
    """Eyedropper: clicking the source image adds the colour under the cursor to the palette."""
    if not pick_on or src is None or evt is None or evt.index is None:
        return gr.update(), gr.update()
    rgb = _to_rgb(src)
    x, y = evt.index[0], evt.index[1]
    pal = _ensure_pal(rgb, pal, k)
    try:
        pal = pbr.palette_edit(rgb, pal, add=pbr.sample_color(rgb, x, y))
    except ValueError as e:
        raise gr.Error(str(e))
    gr.Info(f"Colour {pbr.palette_info(pal)[-1]['hex']} added as #{len(pal['share']) - 1}.")
    return pal, pbr.palette_html(pal)


def do_add_color(src, pal, k, color):
    if src is None:
        raise gr.Error("Upload an image first.")
    rgb = _to_rgb(src)
    pal = _ensure_pal(rgb, pal, k)
    try:
        c = color if isinstance(color, (list, tuple)) else _color_value(color)
        pal = pbr.palette_edit(rgb, pal, add=c)
    except ValueError as e:
        raise gr.Error(str(e))
    return pal, pbr.palette_html(pal)


def _color_value(v):
    """gr.ColorPicker gives '#rrggbb' or 'rgba(r, g, b, a)'."""
    s = str(v or "").strip()
    if s.startswith("rgb"):
        nums = [float(x) for x in s[s.index("(") + 1:s.index(")")].split(",")[:3]]
        return tuple(int(round(x)) for x in nums)
    return pbr.hex_to_rgb(s)


def do_remove_color(src, pal, k, idx, *vals):
    if src is None or not pal:
        raise gr.Error("Upload an image first.")
    try:
        i = int(idx)
        pal = pbr.palette_edit(_to_rgb(src), pal, remove=i)
    except (TypeError, ValueError) as e:
        raise gr.Error(str(e))
    return [pal, pbr.palette_html(pal)] + _list_updates(_shift_lists(vals, i), vals)


def do_auto_palette(src, k, *vals):
    """Back to the automatic k-means palette. Per-colour values belong to the old colours, so they are cleared."""
    if src is None:
        return [None, ""] + [gr.update()] * len(FLAT)
    pal = pbr.extract_palette(_to_rgb(src), int(k))
    return [pal, pbr.palette_html(pal)] + _list_updates(_clear_lists(vals), vals)



def _size(choice) -> int | None:
    return None if choice == "Original" else int(choice)


def _show(arr: np.ndarray) -> np.ndarray:
    arr = _to_u8(arr)
    return np.stack([arr] * 3, -1) if arr.ndim == 2 else arr


def _to_u8(arr: np.ndarray) -> np.ndarray:
    return (arr >> 8).astype(np.uint8) if arr.dtype == np.uint16 else arr


def _params_from_widgets(map_name: str, vals) -> dict:
    p = {}
    for (m, sp), v in zip(FLAT, vals):
        if m != map_name:
            continue
        if sp["kind"] == "list":
            try:
                p[sp["key"]] = [float(x) for x in str(v or "").replace(";", ",").split(",") if x.strip()]
            except ValueError:
                raise gr.Error(f"Could not read the list '{sp['label']}'. Use numbers separated by commas.")
        else:
            p[sp["key"]] = v
    return p


def _all_params(vals, maps, strip_lists=False) -> dict:
    out = {}
    for m in maps:
        p = _params_from_widgets(m, vals)
        if strip_lists:
            p = {k: v for k, v in p.items() if not isinstance(v, list)}
            p["palette_values" if m in ("roughness", "metallic") else "palette_heights"] = []
        out[m] = pbr.sanitize(m, p, 0) if strip_lists else p
    return out


def _widget_updates(params_by_map: dict) -> list:
    ups = []
    for m, sp in FLAT:
        if m not in params_by_map:
            ups.append(gr.update())
            continue
        v = params_by_map[m].get(sp["key"], sp["default"])
        if sp["kind"] == "list":
            v = ", ".join(f"{x:.2f}" for x in v)
        ups.append(gr.update(value=v))
    return ups


def _push(hist, map_name, params):
    hist = dict(hist or {})
    lst = list(hist.get(map_name, []))
    if not lst or lst[-1] != params:
        lst.append(copy.deepcopy(params))
    hist[map_name] = lst[-HIST_LIMIT:]
    return hist


# --------------------------------------------------------------------------
# Handlers: image, palette, rendering
# --------------------------------------------------------------------------
def on_upload(path, k):
    """Decode the file ONCE (16-bit, alpha, EXIF rotation handled) and keep it in memory."""
    empty = (None, None, "", {}, {}, None, "", "", "", [], [])
    if not path:
        return empty
    try:
        rgb = pbr.load_image(path)
    except Exception as e:                          # noqa: BLE001
        raise gr.Error(f"Could not read this image: {e}")
    pal = pbr.extract_palette(rgb, int(k))
    h, w = rgb.shape[:2]
    info = f"**{w} × {h} px**" + ("  ·  large image: previews use 1024 px, exports use the chosen size"
                                   if max(h, w) > PREVIEW_SIDE else "")
    return rgb, pal, pbr.palette_html(pal), {}, {}, None, "", "", info, [], _table(pal, [])


def on_k_change(src, k, *vals):
    """New automatic palette with k colours; old per-colour values no longer match, so they are cleared."""
    return do_auto_palette(src, k, *vals)


def on_keep_palette(src, pal, k):
    """Used before AI steps: keep the current (maybe custom) palette, create one only if missing."""
    if src is None:
        return pal, gr.update()
    pal = _ensure_pal(_to_rgb(src), pal, k)
    return pal, pbr.palette_html(pal)


def _render_impl(img, pal, k, seamless, blend, map_name, maps, hist, vals, push):
    if img is None:
        return None, maps, hist, gr.update(), gr.update()
    rgb = _prep(img, seamless, blend, PREVIEW_SIDE)
    pal = _ensure_pal(_to_rgb(img), pal, k)
    params = _params_from_widgets(map_name, vals)
    out = pbr.render(rgb, map_name, params, pal)
    maps = dict(maps or {})
    maps[map_name] = out
    if push:
        hist = _push(hist, map_name, params)
    return _show(out), maps, hist, _gallery(maps), _table(pal, vals)


def do_render(img, pal, k, seamless, blend, map_name, maps, hist, *vals):
    return _render_impl(img, pal, k, seamless, blend, map_name, maps, hist, vals, True)


def do_render_nopush(img, pal, k, seamless, blend, map_name, maps, hist, *vals):
    return _render_impl(img, pal, k, seamless, blend, map_name, maps, hist, vals, False)


def do_undo(map_name, hist):
    lst = list((hist or {}).get(map_name, []))
    if len(lst) < 2:
        gr.Info("Nothing to undo for this map.")
        return [hist] + [gr.update()] * len(FLAT)
    lst.pop()
    hist = dict(hist)
    hist[map_name] = lst
    return [hist] + _widget_updates({map_name: lst[-1]})


def do_reset(map_name):
    return _widget_updates({map_name: pbr.defaults(map_name)})


def do_albedo_preview(src, seamless, blend, *avals):
    if src is None:
        return None
    return pbr.render_basecolor(_prep(src, seamless, blend, PREVIEW_SIDE), _albedo(avals))


def do_preset(img, k, map_name, preset, pal=None):
    if not preset:
        return [gr.update()] * len(FLAT)
    return _widget_updates({map_name: presets.get_params(preset, map_name, _kk(pal, k))})


def do_preset_all(k, preset, pal=None):
    if not preset:
        return [gr.update()] * len(FLAT)
    return _widget_updates({m: presets.get_params(preset, m, _kk(pal, k)) for m in pbr.MAPS})


def do_save_preset(name, include_lists, *vals):
    """Save the current slider values of ALL maps as a named user preset."""
    try:
        label = presets.save_user(name, {m: _params_from_widgets(m, vals) for m in pbr.MAPS}, include_lists)
    except ValueError as e:
        raise gr.Error(str(e))
    gr.Info(f"Preset saved: {label}")
    choices = presets.names()
    return gr.update(choices=choices, value=label), gr.update(choices=choices), ""


def do_delete_preset(label):
    if not presets.is_user(label):
        raise gr.Error("Select one of YOUR presets (they start with 'My: '). Built-in presets cannot be deleted.")
    presets.delete_user(label)
    gr.Info(f"Preset deleted: {label}")
    choices = presets.names()
    return gr.update(choices=choices, value=None), gr.update(choices=choices, value=None)


def do_switch(map_name):
    return [gr.update(visible=(m == map_name)) for m in pbr.MAPS]


# --------------------------------------------------------------------------
# Handlers: AI
# --------------------------------------------------------------------------
def _ai_image(img) -> np.ndarray:
    """What the AI looks at: the ORIGINAL picture at 1024 px. The seamless option and the palette size
    do not change the material, so they must not trigger new (paid / rate-limited) requests."""
    return pbr.fit(_to_rgb(img), PREVIEW_SIDE)


def _ask_ai(maps_wanted, rgb, pal, hint, desc, send_img, fresh):
    """Returns (description, {map: (params, notes)}) with the fewest possible requests."""
    if settings.ai_mode() == "gemini":
        user_desc = ai.user_description(desc)
        res = ai.params_for_maps(maps_wanted, user_desc, pal, hint, rgb, fresh=fresh)   # 1 request
        return (desc if user_desc else res.pop("_description", desc)), res
    if not (desc or "").strip():
        desc = ai.describe_with_qwen(rgb, pal, hint, fresh=fresh)                         # cached per image
    res = ai.params_for_maps(maps_wanted, desc, pal, hint, rgb if send_img else None, fresh=fresh)
    return desc, res


@guarded
def do_describe(img, pal, k, seamless, blend, hint, fresh=False):
    rgb = _ai_image(img)
    pal = _ensure_pal(_to_rgb(img), pal, k)
    if settings.ai_mode() == "gemini":                 # the description comes with the settings: 1 request
        desc, _ = _ask_ai(pbr.MAPS, rgb, pal, hint, "", True, fresh)
        return desc, ""
    return ai.describe_with_qwen(rgb, pal, hint, fresh=bool(fresh)), ""


@guarded
def do_params(img, pal, k, seamless, blend, map_name, desc, hint, send_img, fresh=False):
    rgb = _ai_image(img)
    pal = _ensure_pal(_to_rgb(img), pal, k)
    if settings.ai_mode() != "gemini" and not (desc or "").strip():
        raise gr.Error("The description is empty: press 'Describe (Qwen)' first or type a description.")
    _, res = _ask_ai([map_name], rgb, pal, hint, desc, send_img, False)   # fresh was applied when describing
    if map_name not in res:
        raise gr.Error(f"Gemini did not return settings for '{map_name}'. Try again.")
    params, notes = res[map_name]
    return [notes + "\n\n" + ai.stats_text(), ""] + _widget_updates({map_name: params})


@guarded
def do_all(img, pal, k, seamless, blend, hint, send_img, desc, sel_maps, size, map_choice, maps, hist,
           bit16, fresh, *avals):
    """Describe once (cached), ONE Gemini request for every map, render everything and build the ZIP."""
    if not sel_maps:
        raise gr.Error("Select at least one map to generate.")
    t0 = time.time()
    full = _prep(img, seamless, blend)
    rgb = pbr.fit(full, PREVIEW_SIDE)
    pal = _ensure_pal(_to_rgb(img), pal, k)
    wanted = [x for x in pbr.MAPS if x in sel_maps]
    desc, results = _ask_ai(wanted, _ai_image(img), pal, hint, desc, send_img, bool(fresh))

    params_by_map, notes, warnings = {}, [], []
    for m in wanted:
        if m in results:
            params, note = results[m]
            notes.append(f"**{m}:** {note}")
        else:
            params = pbr.sanitize(m, {}, len(pal["share"]))
            warnings.append(f"{m}: not in the AI answer - default parameters used")
        params_by_map[m] = params
        hist = _push(hist, m, params)
    maps = dict(maps or {})
    maps.update(pbr.render_set(rgb, params_by_map, pal))

    zip_path = _make_zip(full, pal, params_by_map, _size(size), "image2pbr", _albedo(avals), bit16)
    shown = map_choice if map_choice in maps else next(iter(params_by_map))
    notes.append(f"_Done in {time.time() - t0:.1f} s._  " + ai.stats_text())
    err = ("⚠️ " + "; ".join(warnings)) if warnings else ""
    return ([desc, "\n\n".join(notes), err, _show(maps[shown]), maps, hist, zip_path, _gallery(maps)]
            + _widget_updates(params_by_map))


def _make_zip(rgb, pal, params_by_map, max_side, name, albedo=None, bit16=True) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        export.write_bundle(zf, "", rgb, pal, params_by_map, max_side, albedo, bit16)
    return path


def do_save(img, pal, k, seamless, blend, map_name, size, bit16, *vals):
    rgb = _prep(img, seamless, blend)
    pal = _ensure_pal(_to_rgb(img), pal, k)
    params = _params_from_widgets(map_name, vals)
    arr = pbr.render(rgb, map_name, params, pal, max_side=_size(size), bit16=bool(bit16))
    path = os.path.join(OUT_DIR, f"texture_{map_name}_{time.strftime('%Y%m%d_%H%M%S')}.png")
    return export.save_png(path, arr)


def do_zip_current(img, pal, k, seamless, blend, sel_maps, size, bit16, *vals):
    """ZIP with the CURRENT slider settings of every selected map (no AI calls)."""
    if not sel_maps:
        raise gr.Error("Select at least one map.")
    n = len(pbr.ALBEDO)
    avals, vals = vals[:n], vals[n:]
    rgb = _prep(img, seamless, blend)
    pal = _ensure_pal(_to_rgb(img), pal, k)
    params = {m: _params_from_widgets(m, vals) for m in pbr.MAPS if m in sel_maps}
    return _make_zip(rgb, pal, params, _size(size), "image2pbr", _albedo(avals), bit16)


# --------------------------------------------------------------------------
# 3D preview
# --------------------------------------------------------------------------
VIEWER_SIDE = 1024


def do_preview(img, seamless, blend, maps, pal=None, k=6, *vals):
    """Build the interactive WebGL viewer. Maps not generated yet are rendered from the current sliders."""
    if img is None:
        return "", "Upload an image first.", None, maps, gr.update()
    n = len(pbr.ALBEDO)
    avals, wvals = vals[:n], vals[n:]
    maps = dict(maps or {})
    filled = []
    if wvals:
        missing = [m for m in pbr.MAPS if m not in maps]
        if missing:
            rgb = _prep(img, seamless, blend, PREVIEW_SIDE)
            pal = _ensure_pal(_to_rgb(img), pal, k)
            maps.update(pbr.render_set(rgb, {m: _params_from_widgets(m, wvals) for m in missing}, pal))
            filled = missing
    albedo = pbr.render_basecolor(_prep(img, seamless, blend, VIEWER_SIDE), _albedo(avals))
    doc = viewer.build_document(albedo, maps, VIEWER_SIDE)
    have = [m for m in pbr.MAPS if m in maps]
    info = "**Maps in the viewer:** base colour" + "".join(f", {m}" for m in have)
    if filled:
        info += f"  \n_Rendered from the current slider settings:_ {', '.join(filled)}."
    missing = [m for m in pbr.MAPS if m not in maps]
    if missing:
        info += f"  \n**Not generated yet:** {', '.join(missing)} (their sliders are disabled)."
    if not pbr.is_tileable(albedo):
        info += "  \n💡 The image is not seamless, so seams are visible when it repeats. Tick *Make seamless*."
    path = os.path.join(OUT_DIR, "viewer.html")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
    return viewer.iframe(doc, 720), info, path, maps, _gallery(maps)


# --------------------------------------------------------------------------
# Batch
# --------------------------------------------------------------------------
def do_batch(files, sel_maps, mode, preset, k, seamless, blend, size, hint, send_img, bit16, *vals):
    if not files:
        raise gr.Error("Add some images first.")
    if not sel_maps:
        raise gr.Error("Select at least one map.")
    if mode == "Preset (no AI)" and not preset:
        raise gr.Error("Choose a preset for the batch.")
    maps_sel = [m for m in pbr.MAPS if m in sel_maps]
    n = len(pbr.ALBEDO)
    albedo, vals = _albedo(vals[:n]), vals[n:]
    os.makedirs(OUT_DIR, exist_ok=True)
    zpath = os.path.join(OUT_DIR, f"batch_{time.strftime('%Y%m%d_%H%M%S')}.zip")
    log, fatal = [], False
    paths = [f if isinstance(f, str) else getattr(f, "name", str(f)) for f in files]
    used = {}
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, path in enumerate(paths, 1):
            name = os.path.splitext(os.path.basename(path))[0]
            used[name] = used.get(name, 0) + 1
            if used[name] > 1:                      # two files with the same name -> separate folders
                name = f"{name}_{used[name]}"
            log.append(f"[{i}/{len(paths)}] {name} ...")
            yield "\n".join(log), None
            try:
                rgb = pbr.load_image(path)
                if seamless:
                    rgb = pbr.make_seamless(rgb, blend)
                pal = pbr.extract_palette(rgb, int(k))
                kk = len(pal["share"])
                if mode == "Preset (no AI)":
                    params = {m: presets.get_params(preset, m, kk) for m in maps_sel}
                elif mode == "Current slider settings":
                    params = _all_params(vals, maps_sel, strip_lists=True)
                else:
                    if fatal:
                        raise ai.AIError("AI skipped (key/network problem earlier)", None, "other")
                    _, res = _ask_ai(maps_sel, pbr.fit(rgb, PREVIEW_SIDE), pal, hint, "", send_img, False)
                    params = {}
                    for m in maps_sel:
                        if m in res:
                            params[m] = res[m][0]
                        else:
                            params[m] = pbr.sanitize(m, {}, kk)
                            log.append(f"    {m}: not in the AI answer, defaults used")
                export.write_bundle(zf, f"{name}/", rgb, pal, params, _size(size), albedo, bit16)
                log[-1] += " done"
            except ai.AIError as e:
                if e.kind in ("key", "network") or (e.kind == "limit" and "DAILY" in str(e)):
                    fatal = True                    # do not burn time/requests on the remaining images
                log[-1] += f" FAILED: {e}"
            except Exception as e:                  # noqa: BLE001
                log[-1] += f" FAILED: {e}"
    if mode.startswith("AI"):
        log.append(ai.stats_text().replace("**", ""))
    log.append(f"Finished. ZIP: {zpath}")
    yield "\n".join(log), zpath


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
def _model_updates(results):
    q = results["groq"].get("models") or []
    g = results["gemini"].get("models") or []
    qv, gv = settings.qwen_model(), settings.gemini_model()
    return (gr.update(choices=list(dict.fromkeys(q + [qv])), value=qv),
            gr.update(choices=list(dict.fromkeys(g + [gv])), value=gv))


def do_startup():
    results = {s: ai.check_service(s) for s in ("gemini", "groq")}
    q, g = _model_updates(results)
    return status_md(results), q, g


def do_save_keys(gem, groq, remember):
    updates = {}
    if gem and gem.strip():
        settings.set_key("gemini", gem)
        updates[settings.ENV_KEYS["gemini"]] = gem.strip()
    if groq and groq.strip():
        settings.set_key("groq", groq)
        updates[settings.ENV_KEYS["groq"]] = groq.strip()
    saved = ""
    if updates and remember:
        try:
            settings.save_env(updates)
            saved = f"\n\n💾 Saved to `{settings.ENV_PATH.name}` (stays on this computer, ignored by git)."
        except OSError as e:
            saved = f"\n\n⚠️ Could not write {settings.ENV_PATH}: {e}"
    results = {s: ai.check_service(s) for s in ("gemini", "groq")}
    q, g = _model_updates(results)
    banner = status_md(results)
    return banner + saved, banner, q, g, "", ""


def do_refresh_models():
    results = {s: ai.check_service(s) for s in ("gemini", "groq")}
    q, g = _model_updates(results)
    return status_md(results), q, g


def do_models_changed(qwen, gem, remember):
    if qwen:
        os.environ["QWEN_MODEL"] = qwen
    if gem:
        os.environ["GEMINI_MODEL"] = gem
    if remember:
        try:
            settings.save_env({"QWEN_MODEL": qwen or None, "GEMINI_MODEL": gem or None})
        except OSError:
            pass


def do_ai_mode(label, remember):
    mode = next((k for k, v in settings.AI_MODES.items() if v == label), "qwen")
    os.environ["IMAGE2PBR_AI_MODE"] = mode
    if remember:
        try:
            settings.save_env({"IMAGE2PBR_AI_MODE": mode})
        except OSError:
            pass
    return ai.stats_text()


def do_refresh_models_force():
    results = {s: ai.check_service(s, force=True) for s in ("gemini", "groq")}
    q, g = _model_updates(results)
    return status_md(results), q, g


def do_cache_toggle(on):
    os.environ["IMAGE2PBR_CACHE"] = "1" if on else "0"


def do_cache_clear():
    n = ai.cache_clear()
    gr.Info(f"Cache cleared ({n} entries).")
    return ai.stats_text()


DARK_JS = """() => {
  const d = document.body.classList.toggle('dark');
  try { localStorage.setItem('image2pbr_dark', d ? '1' : '0'); } catch (e) {}
}"""
DARK_LOAD_JS = """() => {
  try { if (localStorage.getItem('image2pbr_dark') === '1') document.body.classList.add('dark'); } catch (e) {}
}"""


# --------------------------------------------------------------------------
# UI construction
# --------------------------------------------------------------------------
def make_widget(sp):
    if sp["kind"] == "float":
        lo, hi, st = sp["rng"]
        return gr.Slider(lo, hi, value=sp["default"], step=st, label=sp["label"])
    if sp["kind"] == "bool":
        return gr.Checkbox(value=sp["default"], label=sp["label"])
    if sp["kind"] == "choice":
        return gr.Dropdown(sp["choices"], value=sp["default"], label=sp["label"])
    return gr.Textbox(value="", label=sp["label"], placeholder="e.g. 0.9, 0.3, 0.6, ...")


def build() -> gr.Blocks:
    with gr.Blocks(title="Image2PBR") as demo:
        gr.Markdown("# Image2PBR\n"
                    "AI-assisted **PBR map generator for Blender**: texture image → roughness, metallic, normal, "
                    "height and AO maps. Qwen describes the material, Gemini chooses the settings, the maps are "
                    "computed from your image's pixels.")
        banner = gr.Markdown("Checking API keys...")
        pal_state, maps_state, hist_state = gr.State(None), gr.State({}), gr.State({})
        src = gr.State(None)                    # decoded source image (decoded once, not on every slider move)

        with gr.Tabs():
            # ------------------------------------------------------------------ Generate
            with gr.Tab("Generate"):
                with gr.Row():
                    with gr.Column(scale=1):
                        img = gr.Image(label="Source texture", type="filepath", height=300)
                        img_info = gr.Markdown("")
                        map_choice = gr.Radio(pbr.MAPS, value="roughness", label="Map to edit / preview")
                        sel_maps = gr.CheckboxGroup(pbr.MAPS, value=DEFAULT_MAPS,
                                                    label="Maps for “Generate all + ZIP”")
                        hint = gr.Textbox(label="Material hint (optional)",
                                          placeholder="e.g. rusty painted steel plate")
                        with gr.Row():
                            k_slider = gr.Slider(2, 10, value=6, step=1, label="Palette colours")
                            size_dd = gr.Dropdown(SIZE_CHOICES, value="2048", label="Output size (px)")
                        bit16 = gr.Checkbox(value=True, label="16-bit height & normal (smoother, no banding in Blender)")
                        with gr.Row():
                            seamless = gr.Checkbox(value=False, label="Make seamless (tileable)")
                            blend = gr.Slider(0.05, 1.0, value=0.5, step=0.05, label="Seamless blend width")
                        send_img = gr.Checkbox(value=False, label="Also send the image to Gemini (more accurate; "
                                               "free-tier data may be used by Google)")
                        fresh = gr.Checkbox(value=False, label="Ask the AI again (ignore the saved answer for this "
                                                              "image; uses requests)")
                        btn_all = gr.Button("⚡ Generate ALL selected maps (Qwen + Gemini) + ZIP", variant="primary")
                        with gr.Row():
                            btn_auto = gr.Button("Auto for this map")
                            btn_desc = gr.Button("1. Describe (Qwen)")
                            btn_gem = gr.Button("2. Settings (Gemini)")
                        with gr.Row():
                            preset = gr.Dropdown(presets.names(), value=None, label="Preset (no AI)")
                            btn_preset_all = gr.Button("Apply preset to ALL maps")
                        with gr.Accordion("Save / delete my presets", open=False):
                            gr.Markdown("Saves the current slider values of **all** maps under a name. "
                                        "Your presets appear in the dropdown above as *My: name* "
                                        "(stored in `user_presets.json` next to the app).")
                            with gr.Row():
                                preset_name = gr.Textbox(label="Preset name", placeholder="e.g. Brushed steel",
                                                         scale=2)
                                preset_lists = gr.Checkbox(value=False, scale=1,
                                                           label="Include per-colour values (only useful for "
                                                                 "images with the same colours)")
                            with gr.Row():
                                btn_psave = gr.Button("💾 Save preset")
                                btn_pdel = gr.Button("🗑 Delete selected preset")
                        err_box = gr.Markdown("")
                        palette_html = gr.HTML()
                        with gr.Accordion("🎨 Material of each colour (edit the table)", open=True):
                            gr.Markdown("Type values for any colour and press **Enter** / click outside the cell. "
                                        "Empty column = not used. Change *Colour (hex)* to move a palette colour, "
                                        "and give colours a label (e.g. *rust*, *bare steel*): the AI uses your "
                                        "labels too. Height also shapes the normal and AO maps.")
                            pal_table = gr.Dataframe(headers=TABLE_HEADERS, value=[], type="array",
                                                     datatype=["number", "str", "number", "str", "str", "str", "str"],
                                                     **_fixed_columns(len(TABLE_HEADERS)), interactive=True,
                                                     wrap=True)
                        with gr.Accordion("✏️ Edit the palette", open=False):
                            pick_on = gr.Checkbox(value=False, label="🎯 Eyedropper: click the source image to add "
                                                                     "the colour under the cursor")
                            with gr.Row():
                                new_color = gr.ColorPicker(value="#808080", label="Colour", scale=1)
                                btn_add_col = gr.Button("➕ Add colour", scale=1)
                            with gr.Row():
                                del_idx = gr.Number(value=0, precision=0, minimum=0, label="Colour #", scale=1)
                                btn_del_col = gr.Button("🗑 Remove colour", scale=1)
                            btn_auto_pal = gr.Button("↺ Back to the automatic palette (uses 'Palette colours')")
                        desc = gr.Textbox(label="Texture description (editable)", lines=8)
                        notes = gr.Textbox(label="Gemini notes", lines=3, interactive=False)

                    with gr.Column(scale=1):
                        result = gr.Image(label="Preview of the selected map", interactive=False, height=420)
                        with gr.Row():
                            btn_render = gr.Button("🖼 Refresh")
                            btn_undo = gr.Button("↩ Undo")
                            btn_reset = gr.Button("Reset map")
                        with gr.Row():
                            btn_save = gr.Button("💾 Save this map (PNG)")
                            btn_zip = gr.Button("📦 ZIP with current settings")
                        comps = []
                        groups = {}
                        with gr.Accordion("Parameters of the selected map (changes update the preview)", open=True):
                            for m in pbr.MAPS:
                                with gr.Group(visible=(m == "roughness")) as grp:
                                    for mm, sp in FLAT:
                                        if mm == m:
                                            comps.append(make_widget(sp))
                                groups[m] = grp
                        gallery = gr.Gallery(label="All generated maps (click to enlarge)", columns=5, height=170,
                                             object_fit="contain", allow_preview=True)
                        with gr.Accordion("Base colour clean-up (basecolor.png + 3D viewer)", open=False):
                            gr.Markdown("Photos often contain baked light, shadows and glare. Removing them gives a "
                                        "more correct base colour. 0 = keep the photo unchanged.")
                            albedo_comps = [make_widget(sp) for sp in pbr.ALBEDO]
                        with gr.Row():
                            saved_file = gr.File(label="Saved PNG", height=90)
                            zip_file = gr.File(label="ZIP bundle (maps + Blender script)", height=90)
                        gr.Markdown("**In Blender:** run `blender_setup.py` from the ZIP (Scripting tab → Open → "
                                    "Run Script), or load the maps manually: *Non-Color* for everything except the "
                                    "base colour; normal map through a *Normal Map* node (OpenGL).")


            # ------------------------------------------------------------------ 3D preview
            with gr.Tab("3D preview") as tab_prev:
                gr.Markdown("**Real-time 3D viewer** (WebGL, runs in your browser). Drag to rotate, wheel to zoom. "
                            "Every map has its own **strength slider** inside the viewer (0 = off); height can act "
                            "as bump and as real displacement. It refreshes after **Generate ALL**, when you open "
                            "this tab, or with the button.")
                with gr.Row():
                    btn_prev = gr.Button("Refresh viewer", variant="primary", scale=1)
                    prev_file = gr.File(label="Standalone viewer (open in any browser)", interactive=False, scale=2)
                prev_info = gr.Markdown("")
                prev_html = gr.HTML()

            # ------------------------------------------------------------------ Batch
            with gr.Tab("Batch"):
                gr.Markdown("Process many images at once. Result: one ZIP with a folder per image "
                            "(maps + Blender script). AI mode uses 1 Qwen + 1 Gemini request per image (or 1 Gemini request in Gemini-only mode, see Settings), "
                            "so mind the free-tier limits (the cache helps when you re-run).")
                b_files = gr.File(label="Images", file_count="multiple", file_types=["image"])
                with gr.Row():
                    b_maps = gr.CheckboxGroup(pbr.MAPS, value=DEFAULT_MAPS, label="Maps")
                    b_mode = gr.Radio(["AI for every image", "Preset (no AI)", "Current slider settings"],
                                      value="AI for every image", label="Settings source")
                    b_preset = gr.Dropdown(presets.names(), value=None, label="Preset (for preset mode)")
                b_run = gr.Button("Run batch", variant="primary")
                b_log = gr.Textbox(label="Log", lines=10, interactive=False)
                b_zip = gr.File(label="Batch ZIP")

            # ------------------------------------------------------------------ Settings
            with gr.Tab("Settings") as tab_settings:
                gr.Markdown("## API keys")
                gr.Markdown(keys_help_md())
                with gr.Row():
                    gem_key = gr.Textbox(label="Gemini API key", type="password",
                                         placeholder="leave empty to keep the current key")
                    groq_key = gr.Textbox(label="Groq API key", type="password",
                                          placeholder="leave empty to keep the current key")
                remember = gr.Checkbox(value=True, label="Remember on this computer (saved in the local .env file, "
                                                          "never uploaded to git)")
                with gr.Row():
                    btn_keys = gr.Button("Save & test keys", variant="primary")
                    btn_models = gr.Button("Refresh model lists")
                keys_status = gr.Markdown("")
                gr.Markdown("## Models")
                with gr.Row():
                    qwen_dd = gr.Dropdown([settings.qwen_model()], value=settings.qwen_model(),
                                          label="Vision model (Groq)", allow_custom_value=True)
                    gem_dd = gr.Dropdown([settings.gemini_model()], value=settings.gemini_model(),
                                         label="Gemini model", allow_custom_value=True)
                gr.Markdown("## Saving requests")
                ai_mode = gr.Radio(list(settings.AI_MODES.values()), value=settings.AI_MODES[settings.ai_mode()],
                                   label="AI mode")
                gr.Markdown("Every answer is saved: the same image + hint + model is never sent twice, the Qwen "
                            "description is reused when you change the palette or the seamless option, and one "
                            "Gemini request returns the settings of all 5 maps.")
                usage = gr.Markdown(ai.stats_text())
                gr.Markdown("## Other")
                with gr.Row():
                    cache_on = gr.Checkbox(value=settings.cache_enabled(),
                                           label="Cache AI answers (saves free-tier requests)")
                    btn_cache = gr.Button("Clear cache")
                    btn_dark = gr.Button("🌓 Toggle dark theme")

        # ------------------------------------------------------------------ events
        render_in = [src, pal_state, k_slider, seamless, blend, map_choice, maps_state, hist_state] + comps
        render_out = [result, maps_state, hist_state, gallery, pal_table]

        img.change(on_upload, [img, k_slider],
                   [src, pal_state, palette_html, maps_state, hist_state, result, desc, notes, img_info, gallery,
                    pal_table]).then(do_render, render_in, render_out)
        pal_out = [pal_state, palette_html]
        k_slider.release(on_k_change, [src, k_slider] + comps, pal_out + comps).then(do_render, render_in, render_out)

        # palette editing
        pal_table.input(do_table_edit, [pal_table, src, pal_state, k_slider] + comps, pal_out + comps).then(
            do_render, render_in, render_out)
        img.select(do_pick_color, [src, pal_state, k_slider, pick_on], pal_out).then(
            do_render, render_in, render_out)
        btn_add_col.click(do_add_color, [src, pal_state, k_slider, new_color], pal_out).then(
            do_render, render_in, render_out)
        btn_del_col.click(do_remove_color, [src, pal_state, k_slider, del_idx] + comps, pal_out + comps).then(
            do_render, render_in, render_out)
        btn_auto_pal.click(do_auto_palette, [src, k_slider] + comps, pal_out + comps).then(
            do_render, render_in, render_out)
        map_choice.change(do_switch, map_choice, [groups[m] for m in pbr.MAPS]).then(
            do_render, render_in, render_out)

        prev_in = [src, seamless, blend, maps_state, pal_state, k_slider] + albedo_comps + comps
        prev_out = [prev_html, prev_info, prev_file, maps_state, gallery]
        ai_in = [src, pal_state, k_slider, seamless, blend]
        # single-step buttons
        e = btn_desc.click(do_describe, ai_in + [hint, fresh], [desc, err_box])
        e.failure(show_error, None, err_box)
        e = btn_gem.click(do_params, ai_in + [map_choice, desc, hint, send_img], [notes, err_box] + comps)
        e.failure(show_error, None, err_box)
        e.success(do_render, render_in, render_out)

        # auto for the current map: describe -> params -> render
        e1 = btn_auto.click(on_keep_palette, [src, pal_state, k_slider], pal_out)
        e2 = e1.success(do_describe, ai_in + [hint, fresh], [desc, err_box])
        e2.failure(show_error, None, err_box)
        e3 = e2.success(do_params, ai_in + [map_choice, desc, hint, send_img], [notes, err_box] + comps)
        e3.failure(show_error, None, err_box)
        e3.success(do_render, render_in, render_out)

        # all maps at once
        e = btn_all.click(do_all, ai_in + [hint, send_img, desc, sel_maps, size_dd, map_choice, maps_state,
                                           hist_state, bit16, fresh] + albedo_comps,
                          [desc, notes, err_box, result, maps_state, hist_state, zip_file, gallery] + comps)
        e.failure(show_error, None, err_box)
        e.success(do_table_refresh, [pal_state] + comps, pal_table)
        e.success(do_preview, prev_in, prev_out)

        preset.input(do_preset, [src, k_slider, map_choice, preset, pal_state], comps).then(do_render, render_in, render_out)
        btn_preset_all.click(do_preset_all, [k_slider, preset, pal_state], comps).then(do_render, render_in, render_out)
        btn_psave.click(do_save_preset, [preset_name, preset_lists] + comps, [preset, b_preset, preset_name])
        btn_pdel.click(do_delete_preset, preset, [preset, b_preset])

        btn_render.click(do_render, render_in, render_out)
        btn_undo.click(do_undo, [map_choice, hist_state], [hist_state] + comps).then(
            do_render_nopush, render_in, render_out)
        btn_reset.click(do_reset, [map_choice], comps).then(do_render, render_in, render_out)
        btn_save.click(do_save, [src, pal_state, k_slider, seamless, blend, map_choice, size_dd, bit16] + comps,
                       saved_file)
        btn_zip.click(do_zip_current, [src, pal_state, k_slider, seamless, blend, sel_maps, size_dd, bit16]
                      + albedo_comps + comps, zip_file)
        seamless.input(do_render, render_in, render_out)
        blend.release(do_render, render_in, render_out)
        gr.on([c.release for c in albedo_comps], do_albedo_preview, [src, seamless, blend] + albedo_comps, result)

        triggers = []
        for c in comps:
            if isinstance(c, gr.Slider):
                triggers.append(c.release)
            elif isinstance(c, (gr.Checkbox, gr.Dropdown)):
                triggers.append(c.input)
            else:
                triggers.append(c.submit)
        gr.on(triggers=triggers, fn=do_render, inputs=render_in, outputs=render_out)

        btn_prev.click(do_preview, prev_in, prev_out)
        tab_prev.select(do_preview, prev_in, prev_out)

        b_run.click(do_batch, [b_files, b_maps, b_mode, b_preset, k_slider, seamless, blend, size_dd, hint, send_img,
                               bit16] + albedo_comps + comps, [b_log, b_zip])

        btn_keys.click(do_save_keys, [gem_key, groq_key, remember],
                       [keys_status, banner, qwen_dd, gem_dd, gem_key, groq_key])
        btn_models.click(do_refresh_models_force, None, [keys_status, qwen_dd, gem_dd]).then(
            lambda s: s, keys_status, banner)
        qwen_dd.input(do_models_changed, [qwen_dd, gem_dd, remember], None)
        gem_dd.input(do_models_changed, [qwen_dd, gem_dd, remember], None)
        cache_on.input(do_cache_toggle, cache_on, None)
        btn_cache.click(do_cache_clear, None, usage)
        ai_mode.input(do_ai_mode, [ai_mode, remember], usage)
        tab_settings.select(lambda: ai.stats_text(), None, usage)
        btn_dark.click(None, None, None, js=DARK_JS)

        demo.load(do_startup, None, [banner, qwen_dd, gem_dd])
        demo.load(None, None, None, js=DARK_LOAD_JS)
    return demo


def startup_message() -> str:
    missing = [ai.SERVICE_NAMES[s] for s in ("gemini", "groq") if not settings.get_key(s)]
    if not missing:
        return ""
    return ("\n" + "=" * 70 + "\n"
            f"  Missing API key(s): {', '.join(missing)}\n"
            "  The app starts anyway. Add free keys in the Settings tab:\n"
            f"    Gemini: {settings.KEY_LINKS['gemini']}\n"
            f"    Groq  : {settings.KEY_LINKS['groq']}\n" + "=" * 70 + "\n")


def main():
    settings.load_env()
    msg = startup_message()
    if msg:
        print(msg)
    demo = build()
    os.makedirs(OUT_DIR, exist_ok=True)
    demo.queue().launch(inbrowser=True, allowed_paths=[OUT_DIR, tempfile.gettempdir()])


if __name__ == "__main__":
    main()
