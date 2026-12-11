import os
import zipfile

import pytest

gr = pytest.importorskip("gradio")

from image2pbr import ai, pbr, samples, ui  # noqa: E402


def test_ui_builds():
    assert ui.build() is not None


def test_status_banner_without_keys(monkeypatch):
    for s in ("GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(s, raising=False)
    md = ui.status_md()
    assert "aistudio.google.com/apikey" in md and "console.groq.com/keys" in md


def test_error_explanations():
    e = ai.AIError("Gemini: the API key was rejected (403).", "gemini", "key")
    txt = ui.explain_error(e)
    assert "Gemini" in txt and "Settings" in txt
    assert "Unexpected" in ui.explain_error(ValueError("boom"))


AVALS = [sp["default"] for sp in pbr.ALBEDO]


def _upload(tmp_path, size=256, k=4):
    from image2pbr import export
    path = str(tmp_path / "src.png")
    export.save_png(path, samples.make_wood(size))
    return ui.on_upload(path, k)


def test_upload_decodes_once_and_resets(tmp_path):
    src, pal, html, maps, hist, result, desc, notes, info, gal = _upload(tmp_path, 300)
    assert src.shape == (300, 300, 3) and len(pal["share"]) == 4
    assert desc == "" and notes == "" and "300" in info and gal == []
    assert ui.on_upload(None, 4)[0] is None


def test_generate_all_flow_with_fake_ai(monkeypatch, tmp_path):
    monkeypatch.setattr(ai, "describe_with_qwen", lambda rgb, pal, hint="", model=None, fresh=False: "wood")
    monkeypatch.setattr(ai, "params_for_maps",
                        lambda ms, d, pal, hint="", rgb=None, model=None, fresh=False:
                        {m: (pbr.sanitize(m, {}, len(pal["share"])), "n") for m in ms})
    src, pal, *_ = _upload(tmp_path)
    avals = list(AVALS)
    avals[0] = 0.5                                          # base colour clean-up on
    out = ui.do_all(src, pal, 4, True, 0.5, "", False, "", ["roughness", "normal", "ao"], "1024",
                    "roughness", {}, {}, True, False, *avals)
    assert len(out) == 8 + len(ui.FLAT)
    zf = zipfile.ZipFile(out[6])
    names = zf.namelist()
    assert {"roughness.png", "normal.png", "ao.png", "blender_setup.py", "basecolor.png"} <= set(names)
    assert "metallic.png" not in names
    import cv2
    import numpy as np
    n = cv2.imdecode(np.frombuffer(zf.read("normal.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    assert n.dtype == np.uint16                             # 16-bit normal
    assert len(out[7]) == 3                                 # gallery


def test_undo_restores_previous_values(tmp_path):
    src, pal, _, maps, hist, *_ = _upload(tmp_path, 128)
    vals = [(sp["default"] if sp["kind"] != "list" else "") for _, sp in ui.FLAT]
    _, maps, hist, gal = ui.do_render(src, pal, 4, False, 0.5, "roughness", maps, hist, *vals)
    idx = next(i for i, (m, sp) in enumerate(ui.FLAT) if m == "roughness" and sp["key"] == "blur")
    vals2 = list(vals)
    vals2[idx] = 3.0
    _, maps, hist, gal = ui.do_render(src, pal, 4, False, 0.5, "roughness", maps, hist, *vals2)
    res = ui.do_undo("roughness", hist)
    assert res[0]["roughness"][-1]["blur"] == 0.0
    assert len(gal) == 1


def test_zip_current_and_save_png(tmp_path):
    src, pal, *_ = _upload(tmp_path, 200)
    vals = [(sp["default"] if sp["kind"] != "list" else "") for _, sp in ui.FLAT]
    z = ui.do_zip_current(src, pal, 4, False, 0.5, ["height", "metallic"], "Original", False, *AVALS, *vals)
    names = zipfile.ZipFile(z).namelist()
    assert "height.png" in names and "metallic.png" in names and "normal.png" not in names
    p = ui.do_save(src, pal, 4, False, 0.5, "height", "Original", True, *vals)
    assert os.path.isfile(p)
    assert ui.do_albedo_preview(src, False, 0.5, 1.0, 80, 0.5, 0.5).shape == (200, 200, 3)


def test_preview_handler_builds_viewer():
    img = samples.make_wood(128)
    maps = {"roughness": pbr.render(img, "roughness", pbr.defaults("roughness"), None)}
    html, info, path, maps2, gal = ui.do_preview(img, False, 0.5, maps)       # no sliders -> only what exists
    assert "<iframe" in html and "srcdoc" in html
    assert "normal" in info and "Not generated" in info
    assert os.path.isfile(path) and "WebGL" in open(path, encoding="utf-8").read()
    vals = [(sp["default"] if sp["kind"] != "list" else "") for _, sp in ui.FLAT]
    html, info, path, maps2, gal = ui.do_preview(img, False, 0.5, maps, None, 4, *AVALS, *vals)
    assert set(maps2) == set(pbr.MAPS) and "Not generated" not in info and len(gal) == 5
    html, info, path, *_ = ui.do_preview(None, False, 0.5, {})
    assert html == "" and path is None


def test_preset_save_and_delete_handlers(tmp_path, monkeypatch):
    from image2pbr import presets
    monkeypatch.setenv("IMAGE2PBR_PRESETS", str(tmp_path / "p.json"))
    vals = [(sp["default"] if sp["kind"] != "list" else "") for _, sp in ui.FLAT]
    upd, upd_b, cleared = ui.do_save_preset("My wood", False, *vals)
    assert "My: My wood" in upd["choices"] and upd["value"] == "My: My wood" and cleared == ""
    ups = ui.do_preset(None, 6, "roughness", "My: My wood")
    assert len(ups) == len(ui.FLAT)
    with pytest.raises(gr.Error):
        ui.do_delete_preset("Wood")                          # built-in
    ui.do_delete_preset("My: My wood")
    assert presets.load_user() == {}
    with pytest.raises(gr.Error):
        ui.do_save_preset("", False, *vals)



def test_gemini_only_mode_does_everything_in_one_request(monkeypatch, tmp_path):
    import requests
    monkeypatch.setenv("IMAGE2PBR_AI_MODE", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.setattr(ai, "CACHE_DIR", tmp_path / "c")
    sent = []

    class R:
        status_code, ok, headers = 200, True, {}
        text = ""

        def __init__(self, txt):
            self.txt = txt

        def json(self):
            import json
            ans = {m: {"notes": "x"} for m in pbr.MAPS}
            ans["description"] = "auto: brushed steel"
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(ans)}]}}]}

    def fake(method, url, **kw):
        assert "groq" not in url                              # Qwen is not used at all
        sent.append(1)
        return R("")
    monkeypatch.setattr(requests, "request", fake)
    src, pal, *_ = _upload(tmp_path)
    out = ui.do_all(src, pal, 4, False, 0.5, "", False, "", ["roughness", "normal"], "1024",
                    "roughness", {}, {}, False, False, *AVALS)
    assert out[0] == "auto: brushed steel" and len(sent) == 1
    # run again with the auto description in the text box, other maps, seamless on: still no request
    ui.do_all(src, pal, 4, True, 0.5, "", False, out[0], ["metallic", "ao", "height"], "1024",
              "roughness", {}, {}, False, False, *AVALS)
    desc, _ = ui.do_describe(src, pal, 4, False, 0.5, "", False)
    ui.do_params(src, pal, 4, False, 0.5, "ao", desc, "", False)
    assert len(sent) == 1
