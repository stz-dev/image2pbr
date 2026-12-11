import io
import zipfile

import cv2
import numpy as np
import pytest

from image2pbr import export, pbr, samples, viewer


@pytest.fixture(scope="module")
def wood():
    return samples.make_wood(512)


@pytest.fixture(scope="module")
def palette(wood):
    return pbr.extract_palette(wood, 5)


def test_palette_shares_sum_to_one(palette):
    assert len(palette["share"]) == 5
    assert abs(float(palette["share"].sum()) - 1.0) < 1e-5
    assert all(0 <= info["share_percent"] <= 100 for info in pbr.palette_info(palette))


@pytest.mark.parametrize("name", pbr.MAPS)
def test_every_map_renders(wood, palette, name):
    out = pbr.render(wood, name, pbr.defaults(name), palette)
    assert out.shape[:2] == wood.shape[:2]
    assert out.dtype == np.uint8
    assert (out.ndim == 3) == (name == "normal")


def test_height_16bit(wood, palette):
    out = pbr.render(wood, "height", pbr.defaults("height"), palette, bit16=True)
    assert out.dtype == np.uint16 and out.max() > 255


def test_palette_values_are_used(wood, palette):
    k = len(palette["share"])
    p = pbr.sanitize("roughness", {"palette_values": [0.9] * k, "detail_amount": 0.0}, k)
    out = pbr.render(wood, "roughness", p, palette)
    assert abs(float(out.mean()) / 255 - 0.9) < 0.03


def test_resolution_independent_normal(wood, palette):
    p = pbr.sanitize("normal", {"strength": 3}, 5)
    a = pbr.render(wood, "normal", p, palette, max_side=256).astype(float)
    b = pbr.render(wood, "normal", p, palette, max_side=512).astype(float)
    assert abs(a.std() - b.std()) / b.std() < 0.15


def test_metal_binarize_gives_mask(wood, palette):
    p = pbr.sanitize("metallic", {"binarize": 1.0, "detail_amount": 1.0, "edge_softness": 0.01}, 5)
    out = pbr.render(wood, "metallic", p, palette)
    assert ((out < 40) | (out > 215)).mean() > 0.9


def test_sanitize_clamps_and_pads():
    p = pbr.sanitize("roughness", {"blur": 999, "channel": "bogus", "palette_values": [5, -2], "invert": 1}, 4)
    assert p["blur"] == 20
    assert p["channel"] == "luminance"
    assert p["palette_values"] == [1.0, 0.0, 0.6, 0.6]
    assert p["invert"] is True


def test_sanitize_ignores_garbage():
    p = pbr.sanitize("normal", {"strength": "abc", "palette_heights": 5}, 3)
    assert p["strength"] == pbr.defaults("normal")["strength"]
    assert p["palette_heights"] == []


def test_presets_cover_all_maps(wood, palette):
    for name in pbr.PRESETS:
        for m in pbr.MAPS:
            p = pbr.preset_params(name, m, 5)
            pbr.render(wood, m, p, palette, max_side=128)


def test_seamless_reduces_edge_mismatch(wood):
    def edge(a):
        a = a.astype(float)
        return np.abs(a[:, 0] - a[:, -1]).mean() + np.abs(a[0] - a[-1]).mean()

    sm = pbr.make_seamless(wood, 0.5)
    assert sm.shape == wood.shape and sm.dtype == np.uint8
    assert edge(sm) < edge(wood) * 0.5


def test_chunked_region_matches_full(wood, palette):
    vals = [0.1, 0.4, 0.7, 0.9, 0.5]
    f = wood.astype(np.float32) / 255
    full = pbr.palette_weights(f, palette, 14.0) @ np.array(vals, np.float32)
    chunked = pbr._region_map(f, palette, vals, 14.0, 0.0)
    assert np.allclose(full, chunked, atol=1e-5)


def test_bundle_contents_and_blender_script(wood, palette):
    params = {m: pbr.defaults(m) for m in pbr.MAPS}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        export.write_bundle(zf, "pack/", wood, palette, params, 256)
    z = zipfile.ZipFile(buf)
    names = set(z.namelist())
    for m in pbr.MAPS:
        assert f"pack/{m}.png" in names
    assert {"pack/basecolor.png", "pack/blender_setup.py", "pack/params.json"} <= names
    compile(z.read("pack/blender_setup.py").decode(), "blender_setup.py", "exec")
    h = cv2.imdecode(np.frombuffer(z.read("pack/height.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    assert h.dtype == np.uint16 and h.shape == (256, 256)


def test_save_png_roundtrip(tmp_path, wood):
    path = export.save_png(str(tmp_path / "sub" / "x.png"), wood)
    back = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    assert np.array_equal(back, wood)


def test_user_presets_roundtrip(tmp_path, monkeypatch, wood, palette):
    from image2pbr import presets
    monkeypatch.setenv("IMAGE2PBR_PRESETS", str(tmp_path / "p.json"))
    assert presets.names() == list(pbr.PRESETS)
    params = {m: pbr.defaults(m) for m in pbr.MAPS}
    params["roughness"]["out_min"] = 0.33
    params["roughness"]["palette_values"] = [0.1, 0.2]
    label = presets.save_user("  Brushed   steel ", params)
    assert label == "My: Brushed steel" and label in presets.names()
    got = presets.get_params(label, "roughness", 5)
    assert abs(got["out_min"] - 0.33) < 1e-9
    assert got["palette_values"] == []                      # lists are dropped unless requested
    presets.save_user("Keep lists", params, include_lists=True)
    assert presets.get_params("My: Keep lists", "roughness", 4)["palette_values"] == [0.1, 0.2, 0.6, 0.6]
    for m in pbr.MAPS:
        pbr.render(wood, m, presets.get_params(label, m, 5), palette, max_side=64)
    assert presets.get_params("Wood", "normal", 5)["strength"] == 2.5     # built-ins still work
    with pytest.raises(ValueError):
        presets.save_user("Wood", params)                    # cannot shadow a built-in
    with pytest.raises(ValueError):
        presets.save_user("   ", params)
    assert presets.delete_user(label) and label not in presets.names()
    assert not presets.delete_user(label)


def test_viewer_document(wood, palette):
    maps = {m: pbr.render(wood, m, pbr.defaults(m), palette, max_side=64) for m in ("roughness", "normal", "height")}
    doc = viewer.build_document(wood, maps, 64)
    assert doc.startswith("<!doctype html>") and "__CONFIG__" not in doc
    assert doc.count("data:image/png;base64,") == 3 and "data:image/jpeg;base64," in doc
    assert "kNormal" in doc and "kBump" in doc and "kDisp" in doc
    assert 'srcdoc="' in viewer.iframe(doc, 300)
    assert "metallic" not in viewer.build_document(wood, {}, 32).split('"maps":')[1].split("}")[0]


def test_sanitize_is_robust():
    p = pbr.sanitize("normal", {"tileable": "false", "flip_green": "true", "strength": float("nan"),
                                "channel": "Luminance", "blur": "2.5", "palette_heights": "0.5, -0.5"}, 3)
    assert p["tileable"] is False and p["flip_green"] is True
    assert p["strength"] == pbr.defaults("normal")["strength"]
    assert p["channel"] == "luminance" and p["blur"] == 2.5
    assert p["palette_heights"] == [0.5, -0.5, 0.0]
    assert pbr.sanitize("ao", None, 2) == pbr.defaults("ao")


def test_fast_gauss_matches_exact():
    x = samples.make_wood(256).astype(np.float32).mean(-1) / 255
    for sig in (12, 40):
        for wrap in (True, False):
            a, b = pbr._gauss_exact(x, sig, wrap), pbr._gauss(x, sig, wrap)
            assert np.abs(a - b).max() < 0.012


def test_render_set_equals_single_renders(wood, palette):
    params = {m: pbr.defaults(m) for m in pbr.MAPS}
    params["ao"]["blur"] = 1.0
    many = pbr.render_set(wood, params, palette, max_side=128, bit16=True)
    for m in pbr.MAPS:
        one = pbr.render(wood, m, params[m], palette, max_side=128, bit16=True)
        assert many[m].dtype == one.dtype and np.array_equal(many[m], one), m
    assert many["normal"].dtype == np.uint16 and many["height"].dtype == np.uint16


def test_basecolor_cleanup_flattens_lighting():
    rgb = samples.make_wood(256).astype(np.float32)
    ramp = np.linspace(0.4, 1.4, 256, dtype=np.float32)[None, :, None]     # baked left-to-right light
    lit = np.clip(rgb * ramp, 0, 255).astype(np.uint8)
    out = pbr.render_basecolor(lit, {"albedo_delight": 1.0, "albedo_radius": 60})
    def tilt(a):
        col = a.astype(np.float32).mean(axis=(0, 2))
        return abs(col[-32:].mean() - col[:32].mean())
    assert tilt(out) < 0.35 * tilt(lit)
    assert pbr.render_basecolor(lit, None) is lit or np.array_equal(pbr.render_basecolor(lit, None), lit)


def test_load_image_handles_16bit_alpha_gray(tmp_path):
    import cv2
    a16 = (np.random.default_rng(0).random((40, 60, 3)) * 65535).astype(np.uint16)
    p = str(tmp_path / "x16.png")
    cv2.imwrite(p, a16)
    out = pbr.load_image(p)
    assert out.shape == (40, 60, 3) and out.dtype == np.uint8
    assert abs(int(out[5, 5, 0]) - int(a16[5, 5, 2] / 257)) <= 1       # BGR order handled
    rgba = np.zeros((10, 10, 4), np.uint8)
    rgba[..., 0] = 255
    p2 = str(tmp_path / "a.png")
    cv2.imwrite(p2, rgba)                                    # fully transparent -> grey, not red/black
    assert tuple(pbr.load_image(p2)[0, 0]) == (128, 128, 128)
    p3 = str(tmp_path / "g.png")
    cv2.imwrite(p3, np.full((8, 8), 200, np.uint8))
    assert pbr.load_image(p3).shape == (8, 8, 3)


def test_no_border_bands_on_non_tiling_photo():
    rgb = samples.make_wood(256).astype(np.float32)
    ramp = np.linspace(0.5, 1.3, 256, dtype=np.float32)[None, :, None]
    lit = np.clip(rgb * ramp, 0, 255).astype(np.uint8)
    assert not pbr.is_tileable(lit)
    p = pbr.defaults("height")
    p["delight"] = 80
    h = pbr.render(lit, "height", p, None).astype(np.float32)
    assert abs(h[:, -6:].mean() - h[:, 100:156].mean()) < 25
    assert abs(h[:, :6].mean() - h[:, 100:156].mean()) < 25
