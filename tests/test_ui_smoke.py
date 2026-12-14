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
    src, pal, html, maps, hist, result, desc, notes, info, gal, table = _upload(tmp_path, 300)
    assert len(table) == 4 and table[0][1].startswith("#")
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
    _, maps, hist, gal, _t = ui.do_render(src, pal, 4, False, 0.5, "roughness", maps, hist, *vals)
    idx = next(i for i, (m, sp) in enumerate(ui.FLAT) if m == "roughness" and sp["key"] == "blur")
    vals2 = list(vals)
    vals2[idx] = 3.0
    _, maps, hist, gal, _t = ui.do_render(src, pal, 4, False, 0.5, "roughness", maps, hist, *vals2)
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


def _vals():
    return [(sp["default"] if sp["kind"] != "list" else "") for _, sp in ui.FLAT]


def _val(ups, m, key):
    for (mm, sp), up in zip(ui.FLAT, ups):
        if mm == m and sp["key"] == key:
            return up.get("value") if isinstance(up, dict) else None


def test_table_edit_sets_per_colour_values_and_labels(tmp_path):
    src, pal, *_ = _upload(tmp_path, 200, 4)
    vals = _vals()
    table = ui._table(pal, vals)
    assert len(table) == 4 and all(r[4] == "" for r in table)
    table[0][3], table[0][4], table[0][5] = "rust", "0.9", ""
    table[2][4], table[2][6] = "0,2", "0.5"                   # comma decimal is accepted
    out = ui.do_table_edit(table, src, pal, 4, *vals)
    pal2, html, ups = out[0], out[1], out[2:]
    assert pal2["names"][0] == "rust" and "rust" in html
    assert _val(ups, "roughness", "palette_values") == "0.9, 0.6, 0.2, 0.6"
    assert _val(ups, "metallic", "palette_values") == ""                # empty column = not used
    assert _val(ups, "height", "palette_heights") == "0, 0, 0.5, 0"
    assert _val(ups, "normal", "palette_heights") == "0, 0, 0.5, 0"
    assert _val(ups, "height", "palette_height_amount") == 0.5          # switched on automatically
    with pytest.raises(gr.Error):
        bad = ui._table(pal, vals)
        bad[1][5] = "abc"
        ui.do_table_edit(bad, src, pal, 4, *vals)


def test_table_hex_change_moves_colour_and_keeps_custom(tmp_path):
    src, pal, *_ = _upload(tmp_path, 200, 4)
    table = ui._table(pal, _vals())
    table[1][1] = "#ff0000"
    pal2 = ui.do_table_edit(table, src, pal, 4, *_vals())[0]
    assert pal2["custom"] and tuple(pal2["rgb"][1]) == (255, 0, 0)
    assert ui._ensure_pal(src, pal2, 9) is pal2                  # slider value does not replace it


def test_add_remove_and_reset_palette(tmp_path):
    src, pal, *_ = _upload(tmp_path, 200, 4)
    pal = ui.do_add_color(src, pal, 4, "#00ff00")[0]
    assert len(pal["share"]) == 5 and tuple(pal["rgb"][4]) == (0, 255, 0)
    pal = ui.do_add_color(src, pal, 4, "rgba(10, 20, 30, 1)")[0]
    assert tuple(pal["rgb"][5]) == (10, 20, 30)
    vals = _vals()
    idx = next(i for i, (m, sp) in enumerate(ui.FLAT) if m == "roughness" and sp["key"] == "palette_values")
    vals[idx] = "0.1, 0.2, 0.3, 0.4, 0.5, 0.6"
    out = ui.do_remove_color(src, pal, 4, 1, *vals)
    assert len(out[0]["share"]) == 5
    assert _val(out[2:], "roughness", "palette_values") == "0.1, 0.3, 0.4, 0.5, 0.6"   # values follow colours
    out = ui.do_auto_palette(src, 3, *vals)
    assert len(out[0]["share"]) == 3 and not out[0].get("custom")
    assert _val(out[2:], "roughness", "palette_values") == ""
    with pytest.raises(gr.Error):
        ui.do_remove_color(src, pbr.palette_from_colors(src, [(1, 2, 3)]), 4, 0, *vals)


def test_eyedropper_adds_sampled_colour(tmp_path):
    src, pal, *_ = _upload(tmp_path, 120, 3)

    class Evt:
        index = [10, 20]
    pal2, html = ui.do_pick_color(src, pal, 3, True, Evt())
    assert len(pal2["share"]) == 4
    assert tuple(pal2["rgb"][3]) == pbr.sample_color(src, 10, 20)
    assert ui.do_pick_color(src, pal, 3, False, Evt())[0]["__type__"] == "update"   # eyedropper off


def test_custom_palette_renders_and_reaches_ai(tmp_path):
    from image2pbr import ai
    src, pal, *_ = _upload(tmp_path, 160, 3)
    pal = pbr.palette_edit(src, pal, names=["bare steel", "", "rust"])
    text = ai._palette_text(pal)
    assert 'the user says this colour is: "rust"' in text and text.count("user says") == 2
    p = pbr.sanitize("roughness", {"palette_values": [0.1, 0.5, 0.9]}, 3)
    assert pbr.render(src, "roughness", p, pal).shape == src.shape[:2]
