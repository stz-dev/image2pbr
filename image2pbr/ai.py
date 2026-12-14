"""AI clients: Qwen (via Groq) describes the texture, Gemini chooses the parameters."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np

import requests
from PIL import Image

from . import pbr, settings

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200"

SERVICE_NAMES = {"gemini": "Gemini", "groq": "Groq (Qwen)"}
CACHE_DIR = Path(os.environ.get("IMAGE2PBR_CACHE_DIR") or settings.ROOT / ".cache")


class AIError(RuntimeError):
    """kind: key | limit | model | network | response | other"""

    def __init__(self, message: str, service: str | None = None, kind: str = "other"):
        super().__init__(message)
        self.service = service
        self.kind = kind


# --------------------------------------------------------------------------
# HTTP helpers
# --------------------------------------------------------------------------
def _limit_message(who: str, resp) -> str:
    """Explain a 429: per-minute (wait) or per-day / zero quota (switch model or wait for reset)."""
    raw = resp.text or ""
    low = raw.lower()
    detail = ""
    try:
        body = resp.json()
        err = body.get("error") if isinstance(body, dict) else None
        detail = err.get("message", "") if isinstance(err, dict) else ""
    except (ValueError, AttributeError):
        pass
    detail = detail.strip().splitlines()[0][:200] if detail else ""
    if "perday" in low or "per day" in low or "daily" in low or "limit: 0" in low:
        msg = (f"{who}: the DAILY quota of this model is used up (429). Waiting a minute will not help. "
               "Pick another model in Settings (e.g. gemini-2.5-flash-lite or a newer flash model), "
               "use another API key/project, or wait for the reset (about 13:00 Tajikistan time / midnight Pacific). "
               "Results already generated are cached and cost nothing.")
    else:
        msg = f"{who}: per-minute rate limit reached (429). Wait a minute or pick another model."
    return msg + (f" Server said: {detail}" if detail else "")


def _check(resp: requests.Response, service: str):
    who = SERVICE_NAMES[service]
    text = resp.text.lower()
    if resp.status_code == 429:
        raise AIError(_limit_message(who, resp), service, "limit")
    if resp.status_code in (401, 403) or (resp.status_code == 400 and "api key" in text):
        raise AIError(f"{who}: the API key was rejected ({resp.status_code}).", service, "key")
    if resp.status_code in (400, 404) and "model" in text:
        raise AIError(f"{who}: model not found or not suitable ({resp.status_code}). "
                      f"Choose another one in Settings. Server said: {resp.text[:200]}", service, "model")
    if not resp.ok:
        raise AIError(f"{who}: error {resp.status_code}: {resp.text[:300]}", service, "other")


# Usage counters shown in the UI: real requests vs. answers served from the cache
STATS = {"groq": 0, "gemini": 0, "cache_hits": 0, "deduped": 0, "retries": 0}


def stats_text() -> str:
    st = STATS
    sent = st["groq"] + st["gemini"]
    return (f"AI requests this session: **{sent}** sent (Qwen {st['groq']}, Gemini {st['gemini']}), "
            f"**{st['cache_hits']}** answered from the cache, {st['deduped']} duplicates merged.")


def _retry_delay(r) -> float | None:
    """Seconds to wait before ONE retry, or None when a retry would only waste quota/time."""
    if r.status_code >= 500:
        return 3.0
    if r.status_code != 429:
        return None
    low = (r.text or "").lower()
    if "perday" in low or "per day" in low or "daily" in low or "limit: 0" in low:
        return None                                  # daily quota: retrying cannot help
    m = re.search(r'"retrydelay"\s*:\s*"(\d+(?:\.\d+)?)s"', low) or re.search(r"try again in (\d+(?:\.\d+)?)s", low)
    hdr = (getattr(r, "headers", None) or {}).get("retry-after")
    delay = float(m.group(1)) if m else (float(hdr) if hdr and str(hdr).replace(".", "", 1).isdigit() else 6.0)
    return delay if delay <= 20 else None            # long waits: tell the user instead of blocking


def _request(method: str, url: str, service: str, **kw) -> requests.Response:
    """HTTP call; retries once only when it can actually succeed (short rate limit or server error)."""
    for attempt in (1, 2):
        try:
            r = requests.request(method, url, timeout=90, **kw)
        except requests.RequestException as e:
            raise AIError(f"{SERVICE_NAMES[service]}: cannot reach the server ({e.__class__.__name__}). "
                          "Check your internet connection / VPN.", service, "network")
        if method == "POST":
            STATS[service] = STATS.get(service, 0) + 1
        delay = _retry_delay(r) if attempt == 1 else None
        if delay is None:
            return r
        STATS["retries"] += 1
        time.sleep(delay)
    return r


def _need_key(service: str) -> str:
    key = settings.get_key(service)
    if not key:
        raise AIError(f"{SERVICE_NAMES[service]}: no API key. Add one in the Settings tab.", service, "key")
    return key


def _jpeg_b64(rgb, max_side=768) -> str:
    """768 px is plenty for recognising a material and costs far fewer image tokens than 1024+."""
    im = Image.fromarray(pbr.fit(rgb, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def image_key(rgb) -> str:
    """Stable fingerprint of the picture content (independent of file name / JPEG encoding)."""
    small = pbr.fit(np.ascontiguousarray(rgb), 256)
    return hashlib.sha256(small.tobytes() + str(small.shape).encode()).hexdigest()


def _norm(text: str | None) -> str:
    """Same text with different spacing / line endings must hit the same cache entry."""
    return re.sub(r"\s+", " ", (text or "")).strip()


# --------------------------------------------------------------------------
# Cache (so identical requests do not burn free-tier limits)
# --------------------------------------------------------------------------
def _cache_file(ns: str, *parts: str) -> Path:
    h = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return CACHE_DIR / ns / f"{h}.json"


_MEM: dict = {}
AUTO_DESCRIPTIONS: set = set()        # descriptions written by Gemini-only mode (not typed by the user)
_FLIGHT: dict = {}
_FLIGHT_GUARD = threading.Lock()


def cache_get(ns: str, *parts: str):
    if not settings.cache_enabled():
        return None
    f = _cache_file(ns, *parts)
    if f in _MEM:
        return _MEM[f]
    try:
        v = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    _MEM[f] = v
    return v


def cache_put(ns: str, value, *parts: str) -> None:
    if not settings.cache_enabled():
        return
    f = _cache_file(ns, *parts)
    _MEM[f] = value
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def cache_clear() -> int:
    _MEM.clear()
    n = 0
    for f in CACHE_DIR.glob("*/*.json"):
        try:
            f.unlink()
            n += 1
        except OSError:
            pass
    return n


def _single_flight(key):
    """Lock per request key: a second identical request waits for the first and reuses its answer."""
    with _FLIGHT_GUARD:
        lock = _FLIGHT.setdefault(key, threading.Lock())
    if lock.locked():
        STATS["deduped"] += 1
    return lock


# --------------------------------------------------------------------------
# Key / model checks
# --------------------------------------------------------------------------
def _is_vision_candidate(model_id: str) -> bool:
    m = model_id.lower()
    return any(t in m for t in ("qwen", "llama-4", "scout", "maverick", "vision", "-vl"))


def list_groq_models(key: str) -> list[str]:
    r = _request("GET", GROQ_MODELS_URL, "groq", headers={"Authorization": f"Bearer {key}"})
    _check(r, "groq")
    ids = sorted(m["id"] for m in r.json().get("data", []))
    best = [i for i in ids if _is_vision_candidate(i)]
    return best + [i for i in ids if i not in best]


def list_gemini_models(key: str) -> list[str]:
    r = _request("GET", GEMINI_MODELS_URL, "gemini", headers={"x-goog-api-key": key})
    _check(r, "gemini")
    bad = ("tts", "image", "embedding", "live", "robotics", "computer", "audio", "veo", "imagen", "aqa")
    ids = []
    for m in r.json().get("models", []):
        name = m.get("name", "").split("/")[-1]
        if "generateContent" in m.get("supportedGenerationMethods", []) and name.startswith("gemini") \
                and not any(b in name for b in bad):
            ids.append(name)
    flash = sorted(i for i in ids if "flash" in i)
    return flash + sorted(i for i in ids if i not in flash)


_MODELS: dict = {}
MODELS_TTL = 30 * 60


def check_service(service: str, force: bool = False) -> dict:
    """Returns {ok, message, models}. Never raises. Model lists are reused for 30 minutes."""
    key = settings.get_key(service)
    if not key:
        return dict(ok=False, missing=True, message="no key", models=[])
    ck = (service, hashlib.sha256(key.encode()).hexdigest())
    hit = _MODELS.get(ck)
    if hit and not force and time.time() - hit[0] < MODELS_TTL:
        return hit[1]
    try:
        models = list_gemini_models(key) if service == "gemini" else list_groq_models(key)
        res = dict(ok=True, missing=False, message=f"OK, {len(models)} models available", models=models)
        _MODELS[ck] = (time.time(), res)
        return res
    except AIError as e:
        return dict(ok=False, missing=False, message=str(e), models=[], kind=e.kind)


def find_groq_qwen(key: str) -> str | None:
    """Newest Qwen model in the Groq list (used when the configured name was retired)."""
    res = check_service("groq")
    ids = sorted(i for i in res.get("models", []) if "qwen" in i.lower())
    return ids[-1] if ids else None


# --------------------------------------------------------------------------
# Qwen (Groq): describe the texture
# --------------------------------------------------------------------------
QWEN_PROMPT_VERSION = "2"
QWEN_PROMPT = (
    "You are a PBR material artist. Analyse this texture image for creating roughness, metallic, "
    "normal, height and ambient-occlusion maps in Blender. Answer in English, concise, structured, "
    "no preamble.\n\n"
    "Describe:\n"
    "1. MATERIAL: what the surface is (e.g. rusty painted steel, brushed aluminium, oak wood, stone).\n"
    "2. REGIONS: every visually distinct coloured area, named by its colour (e.g. 'dark brown streaks', "
    "'orange-brown patches', 'light grey flat areas'): what it physically is (bare metal, rust, paint, "
    "dirt, wood, stone, ...), whether it is metallic, glossy or matte, raised or recessed.\n"
    "3. RELIEF: what is raised and what is recessed (scratches, rivets, grain, bricks, seams), "
    "and the scale of details (fine / medium / coarse).\n"
    "4. LIGHTING: is there baked-in shadow, vignette, glare or gradient that is NOT part of the material?\n"
    "5. PATTERN: is it tileable/repeating or a single object?\n"
)
_NO_REASONING_FLAG: dict = {}             # model -> False when the API rejected reasoning_effort


def describe_with_qwen(rgb, pal: dict | None = None, hint: str = "", model: str | None = None,
                       fresh: bool = False) -> str:
    """Describe the material. The answer depends only on the picture, the hint and the model -
    NOT on the palette size or the seamless option - so it is asked once per image and reused."""
    key = _need_key("groq")
    model = model or settings.qwen_model()
    hint = _norm(hint)
    prompt = QWEN_PROMPT + (f"\nUser hint about the material: {hint}\n" if hint else "")
    ck = (QWEN_PROMPT_VERSION, model, hint, image_key(rgb))

    if not fresh:
        cached = cache_get("qwen", *ck)
        if cached:
            STATS["cache_hits"] += 1
            return cached["text"]
    with _single_flight(("qwen",) + ck):
        if not fresh:
            cached = cache_get("qwen", *ck)
            if cached:                                   # answered while we were waiting
                STATS["cache_hits"] += 1
                return cached["text"]
        b64 = _jpeg_b64(rgb)

        def body_for(m):
            body = {"model": m, "temperature": 0.2, "max_tokens": 1500,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}]}]}
            if _NO_REASONING_FLAG.get(m, True) and "qwen3" in m.lower():
                body["reasoning_effort"] = "none"        # no hidden "thinking": far fewer tokens
            return body

        headers = {"Authorization": f"Bearer {key}"}
        r = _request("POST", GROQ_URL, "groq", json=body_for(model), headers=headers)
        if r.status_code == 400 and "reasoning" in r.text.lower():
            _NO_REASONING_FLAG[model] = False            # model does not support it: remember, resend once
            r = _request("POST", GROQ_URL, "groq", json=body_for(model), headers=headers)
        if r.status_code in (400, 404) and "model" in r.text.lower():
            alt = find_groq_qwen(key)                    # the model was renamed: use the current Qwen
            if alt and alt != model:
                model = alt
                os.environ["QWEN_MODEL"] = alt
                r = _request("POST", GROQ_URL, "groq", json=body_for(model), headers=headers)
        _check(r, "groq")
        try:
            text = r.json()["choices"][0]["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise AIError("Groq (Qwen): unexpected answer format. Try again or choose another model.",
                          "groq", "response")
        text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S).strip()
        if not text:
            raise AIError("Groq (Qwen): empty answer (the model may have spent all tokens thinking). "
                          "Try again or choose another model in Settings.", "groq", "response")
        cache_put("qwen", {"text": text}, *ck)
        return text


# --------------------------------------------------------------------------
# Gemini: choose the parameters
# --------------------------------------------------------------------------
GUIDE = {
    "roughness": (
        "ROUGHNESS guide: polished/clean metal 0.1-0.35, brushed metal 0.3-0.5, plastic 0.3-0.6, painted "
        "surfaces 0.4-0.7, wood 0.5-0.85, stone 0.6-0.95, rust/dirt/fabric 0.8-1.0. Use palette_values to "
        "give each colour region its own value, and out_min/out_max + detail_amount for variation INSIDE "
        "a region. Choose `channel`/`invert` so that the detail really follows the surface (e.g. scratches "
        "and wear are usually rougher; dark grooves are usually rougher)."),
    "metallic": (
        "METALLIC guide: metallic is almost binary. Bare metal = 1.0 (0.9-1.0), rust, paint, dirt, "
        "oxide, wood, stone, plastic, fabric = 0.0 (0-0.1). Put these into palette_values per colour. "
        "Use a small detail_amount (0-0.3) unless the image brightness itself separates metal from "
        "non-metal, in which case use binarize close to 1 with a suitable threshold. Use cleanup to "
        "remove speckles. Fully non-metal materials: palette_values all 0, out_min=out_max=0, detail_amount=0."),
    "normal": (
        "NORMAL guide: the normal map is computed from a height map derived from the image. Pick the "
        "channel/invert so that raised features are bright. Use `delight` to remove baked shading when "
        "the description mentions it. Fine detail (grain, scratches) -> scale_fine high; bricks/stones/"
        "panels -> scale_medium/scale_coarse higher. strength 1-2 subtle, 3-5 strong. Use palette_heights "
        "(+ palette_height_amount) only when colour regions are at clearly different heights."),
    "height": (
        "HEIGHT guide: a greyscale displacement map (white = raised, black = recessed). Pick channel/invert "
        "so raised features are bright, use `delight` if baked shading exists, light blur to remove noise, "
        "and palette_heights/palette_height_amount only when colour regions sit at clearly different heights "
        "(e.g. mortar lower than bricks)."),
    "ao": (
        "AO guide: ambient occlusion darkens crevices. ao_radius = size of the crevices in pixels (grain/"
        "scratches 3-8, bricks/panels 15-40), ao_strength 1-3 normal, ao_floor keeps AO from going fully "
        "black (0.15-0.4), ao_color_mix darkens dark colours too (0.1-0.4). The height used for AO follows "
        "channel/invert (raised features bright)."),
}


def _extract_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise AIError("Gemini returned something that is not JSON: " + text[:200], "gemini", "response")
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            raise AIError("Gemini returned broken JSON: " + text[:200], "gemini", "response")


PROMPT_VERSION = "4"


def _palette_text(pal: dict) -> str:
    return "\n".join(
        f'  #{c["index"]}: {c["hex"]}, hue={c["hue"]}, saturation={c["saturation"]}, '
        f'brightness={c["brightness"]}, area={c["share_percent"]}%'
        + (f', the user says this colour is: "{c["name"]}"' if c.get("name") else "")
        for c in pbr.palette_info(pal))


def _gemini_call(todo: list[str], description: str | None, colors: str, k: int, hint: str,
                 img_b64: str, model: str, key: str, want_description: bool) -> dict:
    sections = "\n\n".join(
        f'=== MAP "{m}" ===\n{GUIDE[m]}\nPARAMETERS of "{m}" (use only these keys, respect ranges):\n'
        f'{pbr.schema_text(m, k)}' for m in todo)
    if description:
        about = f"MATERIAL DESCRIPTION (from a vision model):\n{description}\n\n"
    else:
        about = ("There is no separate description: look at the attached image yourself and identify the "
                 "material, its colour regions, relief and any baked lighting.\n\n")
    extra = (' Also add a top-level key "description": a structured English description of the material '
             "(material, what each colour region is, relief, baked lighting), 5-10 short lines."
             if want_description else "")
    prompt = (
        "You configure a procedural generator that builds Blender PBR maps from a texture image. "
        "Every map is computed per pixel from the image itself, so your job is only to choose parameters "
        "that make each map physically correct for THIS material and consistent with the picture (no "
        "random-looking patterns).\n\n"
        + about
        + f"PALETTE ({k} colours, index = position in the list-type parameters):\n{colors}\n"
        "Match the regions of the description to these palette colours by hue and brightness. "
        "Where the user named a colour, trust that name.\n\n"
        + (f"USER HINT: {hint}\n\n" if hint else "")
        + "Maps to configure: " + ", ".join(todo) + ".\n"
        "Keep them CONSISTENT: normal, height and ao describe the same relief, so use the same "
        "channel / invert / delight / blur for them unless there is a clear reason not to.\n\n"
        + sections + "\n\n"
        "Return ONE JSON object whose top-level keys are exactly: " + ", ".join(f'"{m}"' for m in todo) + ". "
        "Each value is an object with that map's parameter keys plus a string key \"notes\" "
        "(1-2 sentences in English explaining the main choices)." + extra + " Return JSON only."
    )
    parts = [{"text": prompt}]
    if img_b64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img_b64}})
    body = {"contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}
    r = _request("POST", GEMINI_URL.format(model=model), "gemini", json=body, headers={"x-goog-api-key": key})
    _check(r, "gemini")
    try:
        cand = r.json()["candidates"][0]
        rparts = cand["content"]["parts"]
        text = "".join(p.get("text", "") for p in rparts if not p.get("thought"))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise AIError("Gemini: empty answer (a safety filter may have fired).", "gemini", "response")
    if cand.get("finishReason") == "MAX_TOKENS" and not text.rstrip().endswith("}"):
        raise AIError("Gemini: the answer was cut off (token limit). Try again or pick a flash model.",
                      "gemini", "response")
    data = _extract_json(text)
    if isinstance(data, list):
        data = next((x for x in data if isinstance(x, dict)), {})
    if not isinstance(data, dict):
        raise AIError("Gemini returned JSON of an unexpected shape.", "gemini", "response")
    return data


def params_for_maps(map_names, description: str | None, pal: dict, hint: str = "", rgb=None,
                    model: str | None = None, fresh: bool = False, prefetch: bool = True) -> dict:
    """Gemini settings for several maps in ONE request. Returns {map: (params, notes)}.

    * every map is cached separately; cached maps are never asked again
    * prefetch=True: when a request is needed anyway, the settings of ALL maps are asked in it,
      so choosing another map later costs no extra request
    * description=None/"" -> "Gemini only" mode: Gemini looks at the image itself (rgb required);
      its own description is returned under the key "_description"
    """
    key = _need_key("gemini")
    model = model or settings.gemini_model()
    gemini_only = not _norm(description)
    if gemini_only and rgb is None:
        raise AIError("Gemini-only mode needs the image.", "gemini", "other")
    map_names = [m for m in pbr.MAPS if m in set(map_names)]
    k = len(pal["share"])
    colors = _palette_text(pal)
    hint = _norm(hint)
    ck = (PROMPT_VERSION, model, _norm(description), colors, hint,
          image_key(rgb) if rgb is not None else "no-image")

    def from_cache():
        res, missing = {}, []
        for m in map_names:
            c = None if fresh else cache_get("gemini_map", m, *ck)
            if c is not None:
                res[m] = (pbr.sanitize(m, c["params"], k), c.get("notes", ""))
            else:
                missing.append(m)
        if gemini_only and not fresh:
            d = cache_get("gemini_desc", *ck)
            if d:
                res["_description"] = d["text"]
                AUTO_DESCRIPTIONS.add(_norm(d["text"]))
        return res, missing

    results, todo = from_cache()
    if not todo and (not gemini_only or "_description" in results):
        STATS["cache_hits"] += 1
        return results
    with _single_flight(("gemini",) + ck):
        if not fresh:
            results, todo = from_cache()                  # maybe answered while we were waiting
            if not todo and (not gemini_only or "_description" in results):
                STATS["cache_hits"] += 1
                return results
        ask = list(todo)
        if prefetch:                                      # one request for every map not cached yet
            ask = [m for m in pbr.MAPS if m in todo or fresh
                   or cache_get("gemini_map", m, *ck) is None]
        img_b64 = _jpeg_b64(rgb) if rgb is not None else ""
        data = _gemini_call(ask, None if gemini_only else _norm(description), colors, k, hint, img_b64,
                            model, key, want_description=gemini_only)

        found = 0
        for m in ask:
            raw = data.get(m)
            if not isinstance(raw, dict):
                continue
            notes = str(raw.get("notes", ""))
            cache_put("gemini_map", {"params": raw, "notes": notes}, m, *ck)
            if m in map_names:
                results[m] = (pbr.sanitize(m, raw, k), notes)
                found += 1
        if gemini_only:
            desc = data.get("description")
            if isinstance(desc, (list, dict)):
                desc = json.dumps(desc, ensure_ascii=False, indent=1)
            desc = str(desc or "").strip() or "(Gemini analysed the image directly.)"
            cache_put("gemini_desc", {"text": desc}, *ck)
            AUTO_DESCRIPTIONS.add(_norm(desc))
            results["_description"] = desc
        if not found and todo:
            raise AIError("Gemini answered, but none of the requested maps were in the answer. Try again.",
                          "gemini", "response")
        return results


def user_description(text: str | None) -> str | None:
    """None when the text box is empty or only holds a description Gemini wrote itself."""
    t = _norm(text)
    return None if not t or t in AUTO_DESCRIPTIONS else t


def params_with_gemini(map_name: str, description: str, pal: dict, hint: str = "",
                       rgb=None, model: str | None = None, fresh: bool = False) -> tuple[dict, str]:
    """One map; the other maps come in the same request and are cached for later."""
    res = params_for_maps([map_name], description, pal, hint, rgb, model, fresh)
    if map_name not in res:
        raise AIError(f"Gemini did not return settings for '{map_name}'. Try again.", "gemini", "response")
    return res[map_name]
