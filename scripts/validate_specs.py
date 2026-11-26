"""Schema, cmap, overflow, and dry-run frame validator for LoopModel video spec modules.

Usage:
    python3 validate_specs.py ep17_23_specs
    python3 validate_specs.py --all
"""
from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import loop_video_engine as eng  # noqa: E402

VALID_COLORS = set(eng.COLOR_MAP.keys())
SPEC_MODULES = [
    "ep05_08_specs",
    "ep09_12_specs",
    "ep13_16_specs",
    "ep17_23_specs",
    "ep24_29_specs",
    "ep30_36_specs",
    "ep37_43_specs",
    "ep44_49_specs",
    "ep50_54_specs",
    "ep55_61_specs",
    "ep62_67_specs",
    "ep68_73_specs",
    "ep74_78_specs",
    "ep79_82_specs",
]

_BOLD_CMAP = set(TTFont(eng.BOLD_FONT_PATH, fontNumber=0).getBestCmap().keys())
_REG_CMAP = set(TTFont(eng.REG_FONT_PATH, fontNumber=0).getBestCmap().keys())
_COMMON_CMAP = _BOLD_CMAP & _REG_CMAP
_GID_LEAK_RE = re.compile(r"#\d{4,5}")


def _iter_strings(obj, path: str = ""):
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_strings(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            yield from _iter_strings(v, f"{path}[{idx}]")


def _extract_specs(mod) -> list[dict]:
    specs: list[dict] = []
    seen_ids: set[str] = set()
    for name in dir(mod):
        val = getattr(mod, name)
        if isinstance(val, list) and val and all(isinstance(x, dict) and "scenes" in x for x in val):
            for sp in val:
                if sp.get("id") not in seen_ids:
                    seen_ids.add(sp["id"])
                    specs.append(sp)
        elif isinstance(val, dict) and "scenes" in val and "s1" in val:
            if val.get("id") not in seen_ids:
                seen_ids.add(val["id"])
                specs.append(val)
    specs.sort(key=lambda x: x.get("id", ""))
    return specs


def validate_spec(spec: dict) -> list[str]:
    eng._ensure_fonts()
    errs: list[str] = []
    ep_id = spec.get("id", "<missing-id>")
    for req in ("id", "mp4_name", "chrome_badge", "s1", "s2", "s3", "s4", "s5", "scenes"):
        if req not in spec or not spec[req]:
            errs.append(f"[{ep_id}] missing top-level field: {req}")

    if not str(spec.get("mp4_name", "")).endswith(".mp4"):
        errs.append(f"[{ep_id}] mp4_name must end with .mp4: {spec.get('mp4_name')}")

    # Gate 1 & 2: Font cmap zero-tofu gate + zero raw internal #GID ledger markers
    for fpath, txt in _iter_strings(spec):
        if _GID_LEAK_RE.search(txt):
            errs.append(f"[{ep_id}] raw internal #GID leak at {fpath}: {txt}")
        sanitized = eng.san(txt)
        for ch in sanitized:
            if ch in "\n\r\t ":
                continue
            if ord(ch) not in _COMMON_CMAP:
                errs.append(f"[{ep_id}] missing glyph {ch!r} (U+{ord(ch):04X}) at {fpath}: {txt!r}")
                break

    scenes = spec.get("scenes", [])
    if len(scenes) != 5:
        errs.append(f"[{ep_id}] scenes length must be 5, got {len(scenes)}")
    else:
        for idx, sc in enumerate(scenes, start=1):
            if sc.get("id") != idx:
                errs.append(f"[{ep_id}] scene[{idx-1}].id={sc.get('id')} != {idx}")
            for sk in ("badge", "short", "title", "lines"):
                if not sc.get(sk):
                    errs.append(f"[{ep_id}] scene {idx} missing {sk}")
            lines = sc.get("lines", [])
            if not (2 <= len(lines) <= 6):
                errs.append(f"[{ep_id}] scene {idx} should have 2-6 lines, got {len(lines)}")

    s1 = spec.get("s1", {})
    for n in s1.get("nodes", []):
        if len(n) != 3 or n[2] not in VALID_COLORS:
            errs.append(f"[{ep_id}] s1.nodes bad entry/color: {n}")
    for p_item in s1.get("pills", []):
        if len(p_item) != 2 or p_item[1] not in VALID_COLORS:
            errs.append(f"[{ep_id}] s1.pills bad entry/color: {p_item}")

    s2 = spec.get("s2", {})
    for b in s2.get("core_blocks", []):
        if len(b) != 3 or b[2] not in VALID_COLORS:
            errs.append(f"[{ep_id}] s2.core_blocks bad entry/color: {b}")

    s3 = spec.get("s3", {})
    if s3.get("pitfall_color") and s3["pitfall_color"] not in VALID_COLORS:
        errs.append(f"[{ep_id}] s3.pitfall_color invalid: {s3.get('pitfall_color')}")

    s4 = spec.get("s4", {})
    for row in s4.get("rows", []):
        if len(row) != 4:
            errs.append(f"[{ep_id}] s4.rows entry must be 4-tuple: {row}")
    for ab in s4.get("ablations", []):
        if len(ab) != 3 or ab[2] not in VALID_COLORS:
            errs.append(f"[{ep_id}] s4.ablations bad entry/color: {ab}")

    # Gate 3: s5 column header count must strictly match row width
    s5 = spec.get("s5", {})
    if s5.get("rows") and len(s5.get("cols", [])) != len(s5["rows"][0]):
        errs.append(f"[{ep_id}] s5.cols count ({len(s5.get('cols', []))}) != s5.rows[0] ({len(s5['rows'][0])})")

    if errs:
        return errs

    img = Image.new("RGB", (eng.W, eng.H), eng.C_BG)
    draw = ImageDraw.Draw(img)

    # Gate 4: Clause subtitle wrapping check (each clause <= 2 lines in bottom pill)
    for sc in scenes:
        for l_idx, raw_line in enumerate(sc["lines"]):
            clauses = eng.split_display_clauses(raw_line, max_chars=54)
            if not clauses:
                errs.append(f"[{ep_id}] s{sc['id']} line {l_idx} produced 0 clauses")
                continue
            for c_idx, cl in enumerate(clauses):
                _, wrapped = eng.fit_subtitle_lines(draw, cl, eng.W - 292)
                if len(wrapped) > 2:
                    errs.append(f"[{ep_id}] s{sc['id']} l{l_idx} clause {c_idx} wrapped to {len(wrapped)} lines: {cl}")

    # Gate 5: Strict single-line/box fit check for diamond & badges
    checks = [
        ("s3.diamond_title", s3["diamond_title"], 204, eng.FONT_H3, 10),
        ("s3.diamond_cond", s3["diamond_cond"], 192, eng.FONT_MONO, 10),
        ("s2.input_title", s2["input_title"], 256, eng.FONT_H3, 10),
        ("s2.inject_title", s2["inject_title"], 256, eng.FONT_H3, 10),
    ]
    for cname, txt, max_w, pref_f, min_sz in checks:
        f = eng.select_fit_font(draw, txt, max_w, pref_f, min_size=min_sz)
        w, _ = eng.text_size(draw, txt, f)
        if w > max_w:
            errs.append(f"[{ep_id}] {cname} overflows max_w={max_w} even at {getattr(f,'size',10)}px (w={w}): {txt}")

    # Dry-run render all 5 scenes at multiple progress checkpoints
    for sc in scenes:
        cid = sc["id"]
        ch_mock = {
            "id": cid,
            "badge": sc["badge"],
            "short": sc["short"],
            "title": sc["title"],
            "start": (cid - 1) * 30.0,
            "duration": 30.0,
            "lines": [{"start": 0.0, "end": 10.0, "text": sc["lines"][0]}],
        }
        for p in (0.15, 0.72, 0.99):
            try:
                eng.RENDER_DISPATCH[cid](draw, p, spec)
                eng.draw_chrome(draw, spec["chrome_badge"], ch_mock, (cid - 1) * 30.0 + p * 30.0, 150.0, sc["lines"][-1])
            except Exception as exc:
                errs.append(f"[{ep_id}] scene {cid} dry-run p={p} raised {type(exc).__name__}: {exc}")
                break

    return errs


def validate_module(mod_name: str) -> tuple[int, list[str]]:
    mod = importlib.import_module(mod_name)
    specs = _extract_specs(mod)
    if not specs:
        return 0, [f"[{mod_name}] no specs found"]
    all_errs: list[str] = []
    for sp in specs:
        all_errs.extend(validate_spec(sp))
    return len(specs), all_errs


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print("Usage: python3 validate_specs.py <module_name|--all>")
        return 2
    targets = SPEC_MODULES if args[0] == "--all" else args
    total_specs = 0
    total_errs: list[str] = []
    for mod_name in targets:
        mod_name = mod_name.removesuffix(".py")
        if args[0] == "--all" and not (SCRIPTS_DIR / f"{mod_name}.py").exists():
            continue
        cnt, errs = validate_module(mod_name)
        total_specs += cnt
        total_errs.extend(errs)
        status = "OK" if not errs else f"FAIL ({len(errs)} errors)"
        print(f"{mod_name}: {cnt} specs -> {status}")
    if total_errs:
        for e in total_errs:
            print("ERROR:", e)
        return 1
    print(f"ALL VALID: {total_specs} specs checked, 0 errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
