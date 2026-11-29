"""The app's page code (``app/static/app.js``) run for real in Node, against a small DOM stub (``tests/js/page_harness.js``):
what the settings panel sends on a save and what a save does to the panel, the scanner profile dropdown, the grid cards
the fix page's frame, the home page (cards or list, each project's picture and state) and the Light / Dark / System theme; and that both pages keep their colours in variables. The tests
that run page code are skipped without ``node`` on the PATH."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")

HARNESS = Path(__file__).parent / "js" / "page_harness.js"
SRC = Path(__file__).parent.parent / "src" / "polaroid_processor"
APP_JS = SRC / "app" / "static" / "app.js"
APP_CSS = SRC / "app" / "static" / "app.css"
APP_PAGE = SRC / "app" / "static" / "index.html"
FIX_PAGE = SRC / "review" / "static" / "index.html"


def run_page(scenario, data=None, js=APP_JS):
    if NODE is None:
        pytest.skip("node is not on the PATH")
    cmd = [NODE, str(HARNESS), str(js), scenario] + ([json.dumps(data)] if data is not None else [])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


# --------------------------------------------------------------------------- metadata fields of a save
def test_the_page_sends_only_the_metadata_fields_that_were_edited():
    """Keywords with a comma (set by CLI/MCP) and a CRLF description stay as they are on a save that edits other
    things: a field goes to the server only when its text in the page changed since it was shown."""
    out = run_page("metadata_save")
    assert out["shown_keywords"] == "Hamburg, Germany, Garten"
    assert out["margin_only"] == {"margin_mm": 0.2}
    assert out["title_edit"] == {"metadata": {"title": "New {n}"}}
    assert out["keyword_edit"] == {"metadata": {"keywords": ["Hamburg", "Germany", "Garten", "Neu"]}}      # documented panel limit


def test_the_harness_tells_the_old_comparison_from_the_new(tmp_path):
    """The same harness on the pre-fix page (the typed value compared with the saved one after splitting) sends the
    comma keyword and the description on a margin-only save."""
    js = APP_JS.read_text(encoding="utf-8")
    new = 'if ($("m-" + f).value !== S.shownMeta[f]) meta[f] = typed[f];'
    old = ('if (JSON.stringify(typed[f]) !== JSON.stringify(((S.loadedSettings.metadata || {})[f]) || (f === "keywords" ? [] : ""))) '
           'meta[f] = typed[f];')
    assert new in js
    old_js = tmp_path / "app_old.js"
    old_js.write_text(js.replace(new, old), encoding="utf-8")
    out = run_page("metadata_save", js=old_js)
    assert out["margin_only"]["metadata"]["keywords"] == ["Hamburg", "Germany", "Garten"]      # the bug: re-split, sent, changed
    assert "description" in out["margin_only"]["metadata"]                                    # CRLF against the textarea's LF


# --------------------------------------------------------------------------- the scanner profile dropdown
ITEMS = [{"name": "epson-v850", "ppi": 3200.0}, {"name": "plustek", "ppi": 3600.0}]


def profiles(items=ITEMS, path="C:/cfg/profiles.yaml", error=None):
    return {"path": path, "items": items, "error": error}


def test_the_dropdown_lists_none_then_every_profile_with_its_ppi_and_selects_the_saved_one():
    out = run_page("profile_select", {"profile": "plustek", "profiles": profiles(),
                                      "picks": {"to_other": "epson-v850", "to_none": ""}})
    assert out["options"] == [{"value": "", "text": "none"}, {"value": "epson-v850", "text": "epson-v850 (3200 ppi)"},
                              {"value": "plustek", "text": "plustek (3600 ppi)"}]
    assert out["value"] == "plustek" and not out["hint_warns"] and "C:/cfg/profiles.yaml" in out["hint"]
    assert out["margin_only"] == {"margin_mm": 0.2}                                   # an unrelated save leaves the profile alone
    assert out["to_other"] == {"profile": "epson-v850"} and out["to_none"] == {"profile": ""}


def test_no_profile_selected_shows_none_and_sends_nothing_for_it():
    out = run_page("profile_select", {"profile": None, "profiles": profiles(), "picks": {"pick": "epson-v850"}})
    assert out["value"] == "" and out["margin_only"] == {"margin_mm": 0.2}
    assert out["pick"] == {"profile": "epson-v850"}


def test_a_saved_profile_that_is_not_in_the_file_stays_as_an_extra_selected_option():
    out = run_page("profile_select", {"profile": "old-scanner", "profiles": profiles(), "picks": {"to_none": ""}})
    assert out["options"][-1] == {"value": "old-scanner", "text": "old-scanner (not in profiles file)"}
    assert [o["value"] for o in out["options"]] == ["", "epson-v850", "plustek", "old-scanner"]
    assert out["value"] == "old-scanner" and out["hint_warns"] and "old-scanner" in out["hint"]
    assert "choose \"none\" and type the profile's ppi in the same save" in out["hint"]      # the way that keeps the scale
    assert out["margin_only"] == {"margin_mm": 0.2}                                   # kept: the save does not name the profile
    assert out["to_none"] == {"profile": ""}                                          # the way out is "none"


def test_without_profiles_the_dropdown_has_only_none_and_a_hint_where_they_live():
    out = run_page("profile_select", {"profile": None, "profiles": profiles([], path="C:/cfg/profiles.yaml")})
    assert out["options"] == [{"value": "", "text": "none"}]
    assert "C:/cfg/profiles.yaml" in out["hint"] and "profiles: {name: ppi}" in out["hint"] and not out["hint_warns"]


def test_an_unreadable_profiles_file_is_said_in_the_hint():
    out = run_page("profile_select", {"profile": None, "profiles": profiles([], error="could not be read (ValueError: bad)")})
    assert out["options"] == [{"value": "", "text": "none"}] and out["hint_warns"]
    assert "Problem with the profiles file" in out["hint"] and "ValueError: bad" in out["hint"]


def test_the_progress_bar_shows_the_scale_error():
    out = run_page("scale_error")
    assert out["plain"] == {"text": "", "hidden": True}
    assert out["error"]["hidden"] is False and out["error"]["cls"] == "panel runbar locked"
    assert "scanner profile 'x' not found in /p.yaml" in out["error"]["text"] and "Settings > Advanced" in out["error"]["text"]


# --------------------------------------------------------------------------- grid cards of hand crops (hand crop, slice 2)
def card(key, status, **kw):
    return {"key": key, "status": status, "warnings": [], "error": None, "exported": False, "quad_source": None, "format": None,
            "preview": None, "stale": False, "export": None, "rev": 0, **kw}


def test_grid_cards_show_a_hand_crop_its_item_and_the_agent_mark_and_failed_scans_open():
    scans = [
        card("plain.tif", "ok", quad_source="auto", size_px=[800, 1000], format="polaroid-600", preview={"url": "/p.jpg", "size": [10, 10]}),
        card("fixed.tif", "ok", quad_source="override", size_px=[800, 1000], item="go", format="polaroid-go", preview={"url": "/p.jpg", "size": [10, 10]}),
        card("ticket.tif", "ok", quad_source="override", size_px=[700, 1200], item="other", hand_crop=True, error=None,
             preview={"url": "/t.jpg", "size": [10, 10]}),
        card("sheet.tif", "needs_review", quad_source="override", size_px=[700, 1200], item="600", hand_crop=True, agent_crop=True,
             warnings=["cropped by agent", "scale_unverified"], preview={"url": "/s.jpg", "size": [10, 10]}),
        card("fail.tif", "failed", error="detection failed: no plausible print outline at any threshold"),
        card("wait.tif", "pending"),
        card("go.tif", "needs_review", quad_source="auto", size_px=[500, 620], format="polaroid-go"),      # preview pending
        card("renamed.tif", "ok", quad_source="auto", size_px=[800, 1000], item="go", format="polaroid-600"),
        card("old.tif", "ok", quad_source="auto", size_px=[800, 1000]),                    # no format in the manifest
        card("lost.tif", "failed", format="polaroid-600", error="detection failed: x"),    # format of an earlier detection
        card("agent.tif", "ok", quad_source="auto", size_px=[800, 1000], item="600", item_by="agent", format="polaroid-600"),
        card("mine.tif", "ok", quad_source="auto", size_px=[800, 1000], item="600", item_by="human", format="polaroid-600"),
    ]
    out = run_page("cards", {"scans": scans})
    c = out["cards"]
    assert c["plain.tif"]["tags"] == ["ok"]                                                                # a scan without a choice: the card as before
    assert c["fixed.tif"]["tags"] == ["ok", "fixed"]                                                      # the item is the pill, not a tag
    assert c["ticket.tif"]["tags"] == ["ok", "hand crop"]                                                 # no "fixed": it is a hand crop
    assert c["ticket.tif"]["warns"] == []                                                                  # the stored detection error is not shown
    assert c["sheet.tif"]["tags"] == ["needs review", "hand crop", "cropped by agent"]
    assert c["sheet.tif"]["warns"] == ["scale_unverified"]                                                 # the mark is a tag, not a second line
    assert c["fail.tif"]["tags"] == ["failed"] and c["fail.tif"]["warns"] == [scans[4]["error"]]
    assert c["fail.tif"]["img"] == "no outline: click to crop by hand" and c["wait.tif"]["img"] == "waiting for detection"
    # the format pill: the detected format without a marker, a chosen item marked "by hand" and winning over the format
    assert c["plain.tif"]["pill"] == ["600", "pill", "Kind 600: detected"]
    assert c["go.tif"]["pill"] == ["Go", "pill", "Kind Go: detected"]
    assert c["fixed.tif"]["pill"] == ["Go", "pill hand", "Kind Go: chosen by hand"]
    assert c["renamed.tif"]["pill"] == ["Go", "pill hand", "Kind Go: chosen by hand"]
    assert c["ticket.tif"]["pill"] == ["Other", "pill hand", "Kind Other: chosen by hand"]
    assert c["sheet.tif"]["pill"] == ["600", "pill hand", "Kind 600: chosen by hand"]
    assert c["agent.tif"]["pill"] == ["600", "pill hand", "Kind 600: chosen by an agent"]      # chosen: the same mark
    assert c["mine.tif"]["pill"] == ["600", "pill hand", "Kind 600: chosen by hand"]
    for k in ("fail.tif", "wait.tif", "old.tif", "lost.tif"):      # nothing known: no pill
        assert c[k]["pill"] is None, k
    assert not any(t.startswith("item") for card_ in c.values() for t in card_["tags"])
    assert out["format_redraws"] is True
    o = out["opened"]
    assert o["fail.tif"] == {"url": "/fix#fail.tif", "shown": True, "msg": ""}                           # a failed scan opens on the fix page
    assert o["ticket.tif"]["shown"] is True and o["sheet.tif"]["url"] == "/fix#sheet.tif"
    assert o["wait.tif"] == {"url": None, "shown": False, "msg": "This scan has not been detected yet."}     # not detected yet: closed


def test_a_card_is_redrawn_when_the_item_or_the_agent_mark_changes():
    out = run_page("sig", {"a": card("a.tif", "ok", quad_source="override", size_px=[1, 1]),
                           "b": card("a.tif", "ok", quad_source="override", size_px=[1, 1], item="go"),
                           "c": card("a.tif", "ok", quad_source="override", size_px=[1, 1], agent_crop=True),
                           "d": card("a.tif", "ok", quad_source="override", size_px=[1, 1], hand_crop=True)})
    assert len(set(out.values())) == 4


# --------------------------------------------------------------------------- the grid's "To review" filter
def test_to_review_shows_needs_review_and_failed_and_needs_review_still_hides_failed():
    scans = [card("a.tif", "ok"), card("b.tif", "needs_review"), card("c.tif", "failed", error="detection failed: x"),
             card("d.tif", "needs_review"), card("e.tif", "pending")]
    # chip order: All, To review, OK, Needs review, Failed, Not checked yet
    out = run_page("filters", {"scans": scans, "clicks": {"needs_review": 3, "failed": 4, "all": 0, "again": 1}})
    assert out["start"]["chips"] == ["All 5", "To review 3", "OK 1", "Needs review 2", "Failed 1", "Not checked yet 1"]
    assert out["start"]["on"] == ["To review 3"]                              # the address `polaroid review` opens
    assert out["start"]["shown"] == ["b.tif", "c.tif", "d.tif"]
    assert out["needs_review"]["shown"] == ["b.tif", "d.tif"] and out["needs_review"]["on"] == ["Needs review 2"]
    assert out["failed"]["shown"] == ["c.tif"]
    assert out["all"]["shown"] == [s["key"] for s in scans]
    assert out["again"] == out["start"] and out["start"]["empty"] is None
    clean = run_page("filters", {"scans": [card("a.tif", "ok")], "clicks": {"failed": 4}})
    assert clean["start"]["shown"] == [] and clean["start"]["empty"] == "Nothing to review."
    assert clean["failed"]["empty"] == "No scans with this status."


# --------------------------------------------------------------------------- the fix page's frame
def test_every_open_makes_a_new_fix_frame_and_every_close_removes_it():
    """One long-lived frame was taken back to an earlier scan by the history.back() of a close, and the next open then
    showed that scan. The traversal itself is not modelled here."""
    out = run_page("fix_frames")
    urls = ["/fix#a%20b.tif", "/fix#b.tif", "/fix#c.tif", "/fix#a%20b.tif"]
    for i, (step, url) in enumerate(zip(out["opens"], urls)):
        assert step["opened"] == {"shown": True, "frames": [url], "fresh": True, "backs": i, "entry": True}
        assert step["closed"]["shown"] is False and step["closed"]["frames"] == [] and step["closed"]["backs"] == i + 1
        assert step["after"]["shown"] is False and step["after"]["frames"] == []
    assert out["fast"]["frames"] == ["/fix#b.tif"] and out["fast"]["shown"] and out["fast"]["entry"]      # Back still has an entry
    assert out["late"]["frames"] == ["/fix#b.tif"] and out["late"]["shown"]
    assert out["asked"] == ["request-close"]
    assert out["stayed"]["frames"] == ["/fix#b.tif"] and out["stayed"]["entry"]
    # a page that says it is asking is waited for, and Back has an entry again while the question is open
    for k in ("asking", "again"):
        assert out[k]["frames"] == ["/fix#b.tif"] and out[k]["shown"] and out[k]["entry"]
    assert out["asked_twice"] == 3 and out["pushes_on_stay"] == 0      # three request-close in all, no second entry
    assert out["left"]["frames"] == [] and not out["left"]["shown"] and out["left"]["backs"] == out["asking"]["backs"] + 1
    assert out["silent"]["frames"] == [] and not out["silent"]["shown"]                                    # the 1.5 s fallback
    assert out["double"] == {"frames": 1, "same": True, "entries": 1}


# --------------------------------------------------------------------------- Save closes the settings panel
def test_save_closes_the_panel_a_refused_save_keeps_it_and_close_drops_edits():
    out = run_page("settings_save")
    saved = "Settings saved. They apply to the next run."
    assert out["saved"]["hidden"] is True and out["saved"]["msg"] == saved and out["saved"]["posts"] == 1
    assert out["polled"] == saved and out["expired"] == ""
    assert out["refused"]["hidden"] is False and out["refused"]["title_error"] == "too long"
    assert out["refused"]["msg"] == "Settings not saved: title: too long"
    assert out["closed"]["hidden"] is True and out["closed"]["posts"] == 2                                # Close sends nothing
    assert out["reopened"]["hidden"] is False and out["reopened"]["margin"] == "0.1"                      # the stored value again


# --------------------------------------------------------------------------- the theme
def theme(app, fix, on, stored):
    return {"app": app, "fix": fix, "on": [on], "pressed": [str(t == on).lower() for t in ("light", "dark", "system")], "stored": stored}


def test_system_is_the_default_and_follows_the_system_setting_in_the_app_and_the_fix_page():
    out = run_page("theme")
    assert out["start"] == theme("dark", "dark", "system", None)
    assert out["os_light"] == theme("light", "light", "system", None)
    assert out["os_dark"] == theme("dark", "dark", "system", None)


def test_the_toggle_is_remembered_and_the_open_fix_page_follows_it():
    out = run_page("theme")
    assert out["light"] == out["light_os_dark"] == theme("light", "light", "light", "light")      # the system no longer counts
    assert out["dark"] == out["dark_os_light"] == theme("dark", "dark", "dark", "dark")
    assert out["new_frame"] == "dark"
    assert out["system"] == theme("light", "light", "system", "system")                           # the system is light by now
    assert out["other_tab"] == theme("dark", "dark", "dark", "dark")


@pytest.mark.parametrize("stored, light, shown, on", [("light", False, "light", "light"), ("dark", True, "dark", "dark"),
                                                     ("system", True, "light", "system"), ("nonsense", False, "dark", "system")])
def test_a_stored_choice_is_applied_on_load(stored, light, shown, on):
    out = run_page("theme", {"storage": {"polaroid-theme": stored}, "os_light": light})["start"]
    assert (out["app"], out["fix"], out["on"]) == (shown, shown, [on])


def test_without_storage_the_toggle_still_works_on_its_own_page():
    out = run_page("theme", {"blocked": True, "os_light": True})
    assert (out["start"]["app"], out["start"]["on"]) == ("light", ["system"])
    assert (out["dark"]["app"], out["dark"]["on"], out["dark"]["stored"]) == ("dark", ["dark"], None)


def test_both_pages_set_the_theme_before_the_first_paint_with_the_same_script():
    blocks = []
    for page in (APP_PAGE, FIX_PAGE):
        html = page.read_text(encoding="utf-8")
        m = re.search(r'<script id="theme">.*?</script>', html, re.S)
        assert m and m.end() < html.index("<body") and m.start() < html.index("<style" if page == FIX_PAGE else "<link")
        blocks.append(m.group(0))
    assert blocks[0] == blocks[1]


# --------------------------------------------------------------------------- the home page: cards or list, and the states
def project(name, ok=0, needs_review=0, failed=0, detected=0, pending=0, exported_scans=0, **kw):
    counts = {"ok": ok, "needs_review": needs_review, "failed": failed, "detected": detected, "pending": pending,
              "exported": exported_scans, "total": ok + needs_review + failed + detected + pending}
    return {"name": name, "input": f"D:/in/{name}", "output": f"D:/out/{name}", "counts": counts, "has_manifest": True,
            "output_exists": True, "input_exists": True, "several_inputs": False, "exported_scans": exported_scans, **kw}


PICTURE = "/api/home/cover?output=x&rev=1"


def states():
    return [
        project("fresh", pending=4, has_manifest=False, output_exists=False),
        project("open", ok=3, needs_review=2, failed=1, pending=4, cover=PICTURE),
        project("unexported", ok=5, cover=PICTURE),
        project("partly", ok=3, needs_review=2, exported_scans=3, cover=PICTURE),
        project("flagged", ok=3, needs_review=1, exported_scans=4, cover=PICTURE),
        project("rest-exported", ok=4, failed=2, exported_scans=4, cover=PICTURE),
        project("done", ok=5, exported_scans=5, cover=PICTURE),
        project("failures", failed=3),
        project("no-preview", ok=2),
        project("input-gone", pending=2, input_exists=False),
        project("input-gone-done", ok=2, exported_scans=2, input_exists=False, cover=PICTURE),
        project("all-gone", has_manifest=False, output_exists=False, input_exists=False),
        project("several", ok=2, input=None, input_exists=False, several_inputs=True, cover=PICTURE),
        project("empty"),
    ]


def test_each_project_shows_its_state_and_its_picture_or_a_placeholder():
    out = run_page("home", {"projects": states()})
    cards = {e["name"]: e for e in out["first"]["entries"]}
    tags = {n: [t[1] for t in e["tags"]] for n, e in cards.items()}
    assert tags == {
        "fresh": ["not detected yet"],
        "open": ["2 to review", "1 failed", "4 to do", "not exported"],
        "unexported": ["not exported"],
        "partly": ["2 to review", "partly exported (3 of 5)"],
        "flagged": ["1 to review", "exported"],               # exported, but a scan is still to review: not all done
        "rest-exported": ["2 failed", "exported"],            # of the scans that did not fail
        "done": ["all done"],
        "failures": ["3 failed"],                             # nothing that could be exported
        "no-preview": ["not exported"],
        "input-gone": ["input folder not found", "not detected yet"],
        "input-gone-done": ["input folder not found", "all done"],
        "all-gone": ["folders not found"],
        "several": ["several input folders", "not exported"],
        "empty": ["no scans"],
    }
    assert [t[0] for t in cards["open"]["tags"]] == ["needs_review", "failed", "detected", "plain"]      # the coloured counts
    assert cards["done"]["tags"] == [["done", "all done"]]
    assert cards["open"]["scans"] == "10 scans · 3 ok" and cards["empty"]["scans"] == ""
    for name, e in cards.items():
        assert e["forget"] == ["Remove from list"]
        want = next(p for p in states() if p["name"] == name).get("cover")
        if want:
            assert e["picture"] == {"src": PICTURE, "loading": "lazy"} and e["placeholder"] is None, name
        else:
            assert e["picture"] is None, name
    assert {n: e["placeholder"] for n, e in cards.items() if e["placeholder"]} == {
        "fresh": "not detected yet", "failures": "failed: no crop yet", "no-preview": "no preview yet",
        "input-gone": "input folder not found", "all-gone": "folders not found", "empty": "no scans"}
    assert [n for n, e in cards.items() if e["cls"] == "pcard gone"] == ["all-gone"]
    assert cards["several"]["paths"] == "several input folders  →  D:/out/several"
    assert out["broken"]["picture"] is None and out["broken"]["placeholder"] == "no preview yet"      # the file went away


def test_cards_are_the_default_and_the_switch_to_the_list_is_remembered():
    out = run_page("home", {"projects": states()})
    assert (out["first"]["box"], out["first"]["on"], out["first"]["stored"]) == ("cards", ["cards"], None)
    assert out["first"]["pressed"] == ["true", "false"]
    assert (out["list"]["box"], out["list"]["on"], out["list"]["stored"]) == ("list", ["list"], "list")
    assert (out["cards"]["box"], out["cards"]["stored"]) == ("cards", "cards")
    # the list says the same of each project, without pictures
    strip = lambda e: {k: e[k] for k in ("name", "paths", "scans", "tags", "forget")}
    assert [strip(e) for e in out["list"]["entries"]] == [strip(e) for e in out["first"]["entries"]]
    assert {e["cls"] for e in out["list"]["entries"]} == {"proj", "proj gone"}
    assert all(e["picture"] is None and e["placeholder"] is None for e in out["list"]["entries"])


@pytest.mark.parametrize("stored, view", [("list", "list"), ("cards", "cards"), ("nonsense", "cards")])
def test_a_stored_home_view_is_applied_on_load(stored, view):
    out = run_page("home", {"projects": states()[:2], "storage": {"polaroid-home-view": stored}})
    assert out["at_load"] == [view]                      # before the first answer of the server: no flicker
    assert (out["first"]["box"], out["first"]["on"]) == (view, [view])


def test_without_storage_the_home_switch_still_works():
    out = run_page("home", {"projects": states()[:2], "blocked": True})
    assert (out["first"]["box"], out["list"]["box"], out["list"]["stored"], out["cards"]["box"]) == ("cards", "list", None, "cards")


def test_a_click_opens_a_project_by_its_output_folder_or_a_new_one_with_both():
    out = run_page("home", {"projects": states()[:2]})
    assert out["opened"] == [{"input": "D:/in/fresh", "output": "D:/out/fresh"}, {"output": "D:/out/open"}]


# --------------------------------------------------------------------------- the home page: the export state
def exported(name, ok=5, exported_scans=5, **kw):
    return project(name, ok=ok, exported_scans=exported_scans, export_stamp=f"s-{name}", cover=PICTURE, busy=False, **kw)


def answer(name, exported=5, stale=0, missing=0, scale_error=None, stamp=None):
    return {"stamp": stamp or f"s-{name}", "exported": exported, "stale": stale, "missing": missing, "scale_error": scale_error}


def out_of(name):
    return f"D:/out/{name}"


def export_case():
    projects = [
        exported("current"), exported("outdated"), exported("both", ok=6, exported_scans=4), exported("deleted"),
        exported("no-scale"), exported("failing"), project("never", ok=2),
    ]
    answers = {out_of("current"): answer("current"), out_of("outdated"): answer("outdated", stale=2),
               out_of("both"): answer("both", exported=4, stale=1), out_of("deleted"): answer("deleted", exported=0, missing=5),
               out_of("no-scale"): answer("no-scale", scale_error="no profile x"), out_of("failing"): "fail"}
    return {"projects": projects, "answers": answers, "changed": "outdated"}


CHECKING = ["exported 5 of 5", "checking\u2026"]


def test_the_export_state_arrives_one_project_after_another_after_the_page_has_rendered():
    out = run_page("home_export", export_case())
    first = out["rendered"]
    assert first["tags"]["current"] == CHECKING and first["tags"]["both"] == ["exported 4 of 6", "checking\u2026"]
    assert first["tags"]["never"] == ["not exported"]                       # nothing exported: nothing to ask
    assert first["asked"] == [out_of("current")] and first["open"] == 1     # one request at a time, the list's order
    names = ["current", "outdated", "both", "deleted", "no-scale", "failing"]
    assert [s["asked"] for s in out["steps"]] == [[out_of(n) for n in names[:min(i + 2, 6)]] for i in range(6)]
    assert all(s["open"] <= 1 for s in out["steps"])
    assert out["steps"][0]["tags"]["current"] == ["all done"] and out["steps"][0]["tags"]["outdated"] == CHECKING
    last = out["steps"][-1]
    assert last["tags"] == {
        "current": ["all done"],
        "outdated": ["export outdated"],
        "both": ["export outdated", "partly exported (4 of 6)"],
        "deleted": ["not exported"],
        "no-scale": ["exported 5 of 5", "export not checked"],
        "failing": CHECKING,                                               # a failed request: as before, no message
        "never": ["not exported"],
    }
    assert last["msg"] == "" and out["pictures_kept"]                       # only the tags are replaced
    assert out["timeout"] == "timed out"


def test_coming_back_asks_only_for_what_changed_and_leaving_stops_the_queue():
    out = run_page("home_export", export_case())
    # "outdated" has a new stamp and "failing" has no answer; the rest is kept
    assert out["again"]["asked"] == [out_of("outdated")] and out["again"]["tags"]["current"] == ["all done"]
    assert out["again_all"] == [out_of("outdated"), out_of("failing")]
    assert out["list"]["asked"] == [] and out["list"]["tags"]["both"] == ["export outdated", "partly exported (4 of 6)"]
    assert out["left"] == {"asked": [out_of("current")], "open": 0}         # the one on its way, nothing after it
    assert out["on_screen_first"] == [out_of("failing")]                    # the last that wants a check is on screen


def test_a_project_with_a_run_going_is_asked_for_only_after_the_run():
    data = {"busy_poll_ms": 40, "projects": [exported("running"), exported("idle")],
            "answers": {out_of("running"): answer("running"), out_of("idle"): answer("idle")}}
    out = run_page("home_busy", data)
    assert out["running"]["tags"] == [["exported 5 of 5", "run in progress"], ["all done"]]
    assert out["running"]["asked"] == out["still"]["asked"] == [out_of("idle")]
    assert out["ended"]["tags"] == [["all done"], ["all done"]]
    assert out["ended"]["asked"] == [out_of("idle"), out_of("running")]      # the other answer is kept
    assert out["ended"]["reads_after"] == 0                                  # nothing busy: no more looks
    assert "window.POLAROID_BUSY_POLL_MS || 3000" in APP_JS.read_text(encoding="utf-8")      # the page's own interval


# --------------------------------------------------------------------------- colours only in the variable blocks
BLOCKS = re.compile(r'^:root(?:\[data-theme="light"\])? \{.*?^\}', re.S | re.M)
COLOUR = re.compile(r"#[0-9a-fA-F]{3,8}(?![\w-])|\b(?:rgba?|hsla?)\(|(?<![\w-])(?:white|black|red|green|blue|yellow|orange|gr[ae]y|silver|"
                    r"cyan|magenta)(?![\w-])")


def styles(page):
    """The colour-carrying text of a page: its style sheet, ``style=`` attributes and ``style.…`` assignments of its script."""
    text = page.read_text(encoding="utf-8")
    if page.suffix == ".css":
        return [text]
    if page.suffix == ".js":
        return re.findall(r"\.style\.\w+\s*=[^;\n]*", text) + re.findall(r'style: *"[^"]*"', text)
    return (re.findall(r"<style>(.*?)</style>", text, re.S) + re.findall(r'style="([^"]*)"', text)
            + re.findall(r"\.style\.\w+\s*=[^;\n]*", text))


def declarations(css):
    """Without comments and selectors: only what stands to the right of a colon."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return re.findall(r"(?<=:)[^;{}]*(?=[;}]|$)", css)


@pytest.mark.parametrize("page", [APP_CSS, APP_PAGE, APP_JS, FIX_PAGE], ids=lambda p: f"{p.parent.parent.name}-{p.name}")
def test_no_hard_coded_colour_outside_the_variable_blocks(page):
    for part in styles(page):
        rest = BLOCKS.sub("", part)
        found = [v.strip() for v in declarations(rest) if COLOUR.search(re.sub(r"var\(--[\w-]+\)", "", v))]
        assert not found, found


def test_the_colour_scan_finds_a_hard_coded_colour():
    assert COLOUR.search(" #2b2e37") and COLOUR.search(" 1px solid white") and COLOUR.search(" rgba(0,0,0,.6)")
    assert declarations(".a { color: #fff; } /* #000 */ #bad { margin: 0 }") == [" #fff", " 0 "]


@pytest.mark.parametrize("page", [APP_CSS, FIX_PAGE], ids=["app", "fix"])
def test_the_light_palette_gives_every_ui_colour_a_value_and_is_never_pure_white(page):
    dark, light = [dict(re.findall(r"(--[\w-]+): *([^;]+);", b)) for b in BLOCKS.findall(styles(page)[0])]
    # the overlay lines stay; --pill-hand is --blue in both
    assert set(dark) - set(light) <= {"--cyan", "--magenta", "--mark-green", "--pill-hand"}
    assert set(light) <= set(dark)
    assert dark.get("--pill-hand", "var(--blue)") == "var(--blue)"
    assert not any(re.fullmatch(r"#f{3}(?:f{3})?|white", v.strip(), re.I) for v in light.values())
