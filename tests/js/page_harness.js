// Test harness for the app's page code (src/polaroid_processor/app/static/app.js): loads the real file in a vm
// with a small DOM stub, plays a scenario against canned server answers and prints the result as one JSON line.
// Usage: node page_harness.js <path to app.js> <scenario>
// The stub is only as big as the scenarios need: elements with value, children and a class list, a textarea that
// turns \r\n into \n as a browser does, a <select> (#s-profile) that keeps a value only when an option has it, a
// fetch that records the settings POST bodies and answers from the scenario's `settings` / `profiles` (or refuses a
// save with `refuse`), iframes with a window of their own that records what is posted to it, window listeners the
// scenario can fire, and a history that only records (a scenario delivers the popstate itself). The theme script of
// app/static/index.html runs before app.js, and themePage runs the one of another page of the same origin (the fix page):
// the pages share one localStorage, whose changes reach the others as storage events, and one system setting.
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const STATIC = path.join(__dirname, "..", "..", "src", "polaroid_processor");
const APP_PAGE = path.join(STATIC, "app", "static", "index.html");
const FIX_PAGE = path.join(STATIC, "review", "static", "index.html");
const input = process.argv[4] ? JSON.parse(process.argv[4]) : undefined;
const store = new Map(Object.entries((input && input.storage) || {}));      // the origin's localStorage
const os = { light: !!(input && input.os_light), blocked: !!(input && input.blocked), pages: [] };
// what a page needs for the theme: its window's matchMedia and localStorage, and a <html> element
function themeParts() {
  const page = { media: [], storage: [], attrs: {} };
  os.pages.push(page);
  const tell = () => { for (const p of os.pages) if (p !== page) for (const fn of p.storage) fn({ key: "polaroid-theme" }); };
  const refuse = () => { if (os.blocked) throw new Error("storage is blocked"); };
  page.window = {
    matchMedia(q) {
      return { get matches() { return q === "(prefers-color-scheme: light)" && os.light; },
               addEventListener(type, fn) { if (type === "change") page.media.push(fn); } };
    },
    localStorage: {
      getItem(k) { refuse(); return store.has(k) ? store.get(k) : null; },
      setItem(k, v) { refuse(); store.set(k, String(v)); tell(); },
    },
  };
  page.documentElement = { setAttribute(k, v) { page.attrs[k] = v; } };
  return page;
}
const themeScript = (file) => /<script id="theme">\n([\s\S]*?)<\/script>/.exec(fs.readFileSync(file, "utf8").replace(/\r\n/g, "\n"))[1];
// a page of the same origin that has only its theme script: what its <html> says
function themePage(file) {
  const page = themeParts();
  page.window.addEventListener = (type, fn) => { if (type === "storage") page.storage.push(fn); };
  vm.runInContext(themeScript(file), vm.createContext({ window: page.window, document: { documentElement: page.documentElement } }));
  return page;
}

const els = new Map();
const classes = new Map();
function fakeEl(id, tag) {
  const isText = id === "m-description";
  const isSelect = id === "s-profile";
  const cls = new Set();
  classes.set(id, cls);
  const e = {
    id, tag: isSelect ? "select" : (tag || ""),
    type: id === "s-overlay" || /_on$/.test(id) ? "checkbox" : (/edge|quality|margin|bleed|ppi/.test(id) ? "number" : "text"),
    checked: false, disabled: false, hidden: false, className: "", style: {}, title: "", children: [], attrs: {},
    classList: { toggle(c, on) { if (on === undefined ? !cls.has(c) : on) cls.add(c); else cls.delete(c); }, add(c) { cls.add(c); },
                 remove(c) { cls.delete(c); }, contains(c) { return cls.has(c); } },
    addEventListener() {}, appendChild(c) { e.append(c); }, setAttribute(k, v) { e.attrs[k] = v; },
    querySelector() { return null; }, querySelectorAll() { return []; }, focus() {},
    append(...cs) { for (const c of cs) { if (c && typeof c === "object") c.parent = e; e.children.push(c); } },
    remove() { if (e.parent) e.parent.children = e.parent.children.filter((c) => c !== e); e.parent = null; },
    replaceWith(n) { const p = e.parent; if (!p) return; p.children[p.children.indexOf(e)] = n; n.parent = p; e.parent = null; },
  };
  let text = "", v = "";
  Object.defineProperty(e, "textContent", { get() { return text; }, set(x) { text = String(x); e.children = []; } });
  Object.defineProperty(e, "value", {
    get() { return v; },
    set(x) {
      x = String(x);
      if (isSelect) v = e.children.some((c) => c.value === x) ? x : "";      // a select shows no value that is not an option
      else v = isText ? x.replace(/\r\n?/g, "\n") : x;      // a textarea normalizes line breaks
    },
  });
  return e;
}
const document = {
  getElementById(id) {
    if (!els.has(id)) els.set(id, fakeEl(id));
    return els.get(id);
  },
  createElement(t) {
    const e = fakeEl("_" + t, t);
    if (t === "iframe") e.contentWindow = { posted: [], postMessage(m) { this.posted.push(m.type); } };
    return e;
  },
  querySelector() { return null; }, querySelectorAll() { return []; },
  addEventListener() {}, body: fakeEl("body"), title: "",
};

const BASE = {
  margin_mm: 0.1, photo_crop: "off", photo_bleed_mm: 0.3, flatten: "auto", shadows: "auto", high_on: true, high_edge: 6000,
  high_quality: 95, web_on: true, web_edge: 2048, web_quality: 88, ppi: null, profile: null, tiff_compression: "zlib",
  interpolation: "linear", overlay: false, other_derivatives: 0,
  metadata: { title: "", author: "", copyright: "", description: "", keywords: [], date_taken: "" },
};
const options = (sel) => sel.children.map((o) => ({ value: o.value, text: o.textContent }));

const SCENARIOS = {
  // saving only an unrelated setting must not send the metadata fields; editing one sends that one
  metadata_save: {
    settings: { ...BASE, metadata: { title: "T {n}", author: "A", copyright: "", description: "Zeile 1\r\nZeile 2",
                                     keywords: ["Hamburg, Germany", "Garten"], date_taken: "" } },
    async run(h) {
      const out = {};
      await h.call("loadSettings()");
      out.shown_keywords = h.el("m-keywords").value;
      h.el("s-margin_mm").value = "0.2";                                   // only the margin is edited
      await h.call("saveSettings()");
      out.margin_only = h.lastPost();
      await h.call("loadSettings()");
      h.el("m-title").value = "New {n}";                                    // one metadata field edited
      await h.call("saveSettings()");
      out.title_edit = h.lastPost();
      await h.call("loadSettings()");
      h.el("m-keywords").value = "Hamburg, Germany, Garten, Neu";          // the keyword field edited
      await h.call("saveSettings()");
      out.keyword_edit = h.lastPost();
      return out;
    },
  },
  // the scanner profile dropdown; the scenario's profiles come in through argv[4] as {profile, profiles}
  profile_select: {
    async run(h, input) {
      this.settings = { ...BASE, profile: input.profile };
      this.profiles = input.profiles;
      const out = {};
      const sel = h.el("s-profile"), hint = h.el("s-profile-hint");
      await h.call("loadSettings()");
      out.options = options(sel);
      out.value = sel.value;
      out.hint = hint.textContent;
      out.hint_warns = h.classes("s-profile-hint").has("warn");
      h.el("s-margin_mm").value = "0.2";                                   // an unrelated save keeps the profile as it is
      await h.call("saveSettings()");
      out.margin_only = h.lastPost();
      for (const [name, v] of Object.entries(input.picks || {})) {          // then pick another one and save
        await h.call("loadSettings()");
        sel.value = v;
        await h.call("saveSettings()");
        out[name] = h.lastPost();
      }
      return out;
    },
  },
};

// grid cards of hand crops, and which scans open the fix page
SCENARIOS.cards = {
  settings: BASE,
  async run(h, input) {
    const text = (e) => (e.children.length ? e.children.map(text).join("") : e.textContent);
    const find = (e, cls) => e.children.find((c) => c.className === cls);
    const out = { cards: {}, opened: {} };
    for (const scan of input.scans) {
      const card = await h.call(`buildCard(${JSON.stringify(scan)})`);
      const meta = find(card, "meta"), tags = find(meta, "tags"), warns = find(meta, "warns");
      const pill = find(card, "img").children.find((c) => /^pill/.test(c.className));
      out.cards[scan.key] = { cls: card.className, tags: tags.children.map(text), warns: warns ? warns.children.map(text) : [],
                              img: text(find(card, "img")), pill: pill ? [text(pill), pill.className, pill.attrs.title] : null };
      await h.call("closeFix()");
      h.el("msg").textContent = "";
      h.el("fixview").hidden = true;
      await h.call(`openScan(${JSON.stringify(scan)})`);
      const frame = h.frames()[0];
      out.opened[scan.key] = { url: frame ? frame.src : null, shown: !h.el("fixview").hidden, msg: h.el("msg").textContent };
    }
    // a card is built again when only its detected format changes
    const one = JSON.stringify(input.scans[0]);
    out.format_redraws = await h.call(`sig(${one}) !== sig({ ...${one}, format: "polaroid-go" })`);
    return out;
  },
};

// the grid's filter chips; `search` is the address the page is loaded with (`polaroid review` adds ?filter=review)
SCENARIOS.filters = {
  settings: BASE,
  search: "?filter=review",
  async run(h, input) {
    const counts = { ok: 0, needs_review: 0, failed: 0, detected: 0, pending: 0, exported: 0, total: input.scans.length,
                     to_export: 0, to_retag: 0, to_headers: 0 };
    for (const s of input.scans) counts[s.status] += 1;
    const label = (chip) => chip.textContent + chip.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
    const view = () => ({
      chips: h.el("filters").children.map(label), on: h.el("filters").children.filter((c) => / on$/.test(c.className)).map(label),
      shown: input.scans.map((s) => s.key).filter((k) => !h.call(`S.cards.get(${JSON.stringify(k)}).hidden`)),
      empty: h.el("empty").hidden ? null : h.el("empty").textContent,
    });
    h.call("tick = async () => {}");      // no poller: the scenario hands the page its answers itself
    await h.call('enterProject({ name: "p", input: "in", output: "out" })');
    h.call(`renderScans(${JSON.stringify({ rev: "1", scans: input.scans })})`);
    h.call(`renderProgress(${JSON.stringify({ rev: "1", counts, run: null, previews_pending: 0, lock: null, can_run: true, scale_error: null })})`);
    const out = { start: view() };
    for (const [name, i] of Object.entries(input.clicks)) {
      h.el("filters").children[i].onclick();
      out[name] = view();
    }
    return out;
  },
};

SCENARIOS.sig = {      // the signature that decides when a card is built again
  settings: BASE,
  async run(h, input) {
    const out = {};
    for (const [k, scan] of Object.entries(input)) out[k] = await h.call(`sig(${JSON.stringify(scan)})`);
    return out;
  },
};

SCENARIOS.scale_error = {
  settings: BASE,
  async run(h) {      // the progress bar says so when the server could not work out the scale
    const counts = { ok: 1, needs_review: 0, failed: 0, detected: 0, pending: 0, exported: 1, total: 1, to_export: 0, to_retag: 0, to_headers: 0 };
    const prog = (extra) => ({ rev: "1", counts, run: null, previews_pending: 0, lock: null, can_run: true, scale_error: null, ...extra });
    const out = {};
    await h.call("renderProgress(" + JSON.stringify(prog({})) + ")");
    out.plain = { text: h.el("bar-text").textContent, hidden: h.el("runbar").hidden };
    await h.call("renderProgress(" + JSON.stringify(prog({ scale_error: "scanner profile 'x' not found in /p.yaml" })) + ")");
    out.error = { text: h.el("bar-text").textContent, cls: h.el("runbar").className, hidden: h.el("runbar").hidden };
    return out;
  },
};

// the fix page's frame: a new one per open, gone on close; Back and the page's messages
SCENARIOS.fix_frames = {
  settings: BASE,
  async run(h) {
    const scan = (k) => JSON.stringify({ key: k, status: "ok", size_px: [1, 1] });
    const seen = new Set();
    const state = () => {
      const f = h.frames();
      const out = { shown: !h.el("fixview").hidden, frames: f.map((x) => x.src), fresh: f.every((x) => !seen.has(x)),
                    backs: h.history.backs, entry: !!(h.history.state && h.history.state.fix) };
      f.forEach((x) => seen.add(x));
      return out;
    };
    const open = (k) => h.call(`openScan(${scan(k)})`);
    const say = (type, frame) => h.fire("message", { data: { type }, source: frame.contentWindow });
    h.el("fixview").hidden = true;
    const out = { opens: [] };
    for (const [k, type] of [["a b.tif", "fix-close"], ["b.tif", "fix-saved"], ["c.tif", "fix-close"], ["a b.tif", "fix-saved"]]) {
      open(k);
      const opened = state();
      say(type, h.frames()[0]);
      const closed = state();
      h.popstate();                                    // our own history.back() arrives
      out.opens.push({ opened, closed, after: state() });
    }
    open("a b.tif");                                   // fast: the next card before the Back of the close arrived
    const old = h.frames()[0];
    say("fix-close", old);
    open("b.tif");
    h.popstate();
    out.fast = state();
    const frame = h.frames()[0];
    say("fix-close", old);                             // a late message of the removed page
    out.late = state();
    h.popstate();                                      // browser Back: the page is asked
    out.asked = frame.contentWindow.posted.slice();
    say("fix-stay", frame);
    out.stayed = state();
    h.popstate();                                      // Back with unsaved edits: the page says it is asking
    say("fix-asking", frame);
    await new Promise((r) => setTimeout(r, 1700));      // the user takes longer than the fallback
    out.asking = state();
    h.popstate();                                      // a second Back while the question is open
    say("fix-asking", frame);
    out.again = state();
    out.asked_twice = frame.contentWindow.posted.length;
    let pushes = 0;
    const push = h.history.pushState;
    h.history.pushState = function (s) { pushes += 1; this.state = s; };
    say("fix-stay", frame);                            // "Stay": the entry is there already
    out.pushes_on_stay = pushes;
    h.history.pushState = push;
    say("fix-close", frame);                           // "Leave"
    out.left = state();
    h.popstate();
    open("c.tif");
    h.popstate();                                      // Back with a page that does not answer
    await new Promise((r) => setTimeout(r, 1700));
    out.silent = state();
    h.popstate();
    let opens = 0;                                     // a double click on a card
    const record = h.history.pushState;
    h.history.pushState = function (s) { opens += 1; this.state = s; };
    open("b.tif");
    const first = h.frames()[0];
    open("b.tif");
    out.double = { frames: h.frames().length, same: h.frames()[0] === first, entries: opens };
    h.history.pushState = record;
    return out;
  },
};

// Save closes the settings panel and keeps its message through the poller; a refused save; Close
SCENARIOS.settings_save = {
  settings: BASE,
  async run(h) {
    const panel = () => ({ hidden: h.el("settings").hidden, msg: h.el("msg").textContent, posts: h.posts(),
                           margin: h.el("s-margin_mm").value, title_error: h.el("e-title").textContent });
    const open = async () => { h.el("settings").hidden = true; h.call("toggleSettings()"); await h.settle(); };
    await h.settle();                                  // the page's own start is done
    h.call('S.view = "project"');
    const out = {};
    await open();
    h.el("s-margin_mm").value = "0.2";
    await h.call("saveSettings()");
    await h.settle();
    out.saved = panel();
    await h.call("tick()");                            // a later poll
    out.polled = panel().msg;
    h.call("holdUntil = 0");                           // the hold has run out
    await h.call("tick()");
    out.expired = panel().msg;
    await open();
    this.refuse = { error: "title: too long", fields: { title: "too long" } };
    h.el("m-title").value = "x";
    await h.call("saveSettings()");
    out.refused = panel();
    this.refuse = null;
    h.el("s-margin_mm").value = "0.7";                 // edited, then Close: dropped, nothing sent
    h.el("s-close").onclick();
    out.closed = panel();
    await open();
    out.reopened = panel();
    h.call('S.view = "home"; clearTimeout(S.timer)');  // stop the poller
    return out;
  },
};

// the header's Light / Dark / System, and the fix page that is open inside the app
SCENARIOS.theme = {
  settings: BASE,
  async run(h) {
    const app = h.page;
    const buttons = () => ["light", "dark", "system"].filter((t) => h.classes("theme-" + t).has("on"));
    const pressed = () => ["light", "dark", "system"].map((t) => h.el("theme-" + t).attrs["aria-pressed"]);
    const state = (extra) => ({ app: app.attrs["data-theme"], on: buttons(), pressed: pressed(),
                                stored: store.get("polaroid-theme") || null, ...extra });
    const system = (light) => { os.light = light; for (const p of os.pages) for (const fn of p.media) fn(); };
    await h.settle();
    const fix = themePage(FIX_PAGE);
    const look = () => state({ fix: fix.attrs["data-theme"] });
    const out = { start: look() };
    system(true);
    out.os_light = look();
    system(false);
    out.os_dark = look();
    h.el("theme-light").onclick();
    out.light = look();
    system(true);
    system(false);
    out.light_os_dark = look();
    h.el("theme-dark").onclick();
    out.dark = look();
    system(true);
    out.dark_os_light = look();
    out.new_frame = themePage(FIX_PAGE).attrs["data-theme"];      // a page opened later reads the choice at once
    h.el("theme-system").onclick();
    out.system = look();
    const other = themePage(APP_PAGE);                             // a second tab of the app chooses
    other.window.polaroidTheme.set("dark");
    out.other_tab = look();
    return out;
  },
};

// which side of the home switch is on, as the scripts left it: before any answer of the server
let switchAtLoad = [];
// the home page: the switch between cards and list, and what each project shows; argv[4] is {projects, storage, blocked}
SCENARIOS.home = {
  settings: BASE,
  async run(h, input) {
    const text = (e) => (e.children.length ? e.children.map((c) => (typeof c === "string" ? c : text(c))).join("") : e.textContent);
    const all = (e, test) => (e.children || []).flatMap((c) => (typeof c === "string" ? [] : [...(test(c) ? [c] : []), ...all(c, test)]));
    const one = (e, cls) => all(e, (c) => c.className === cls)[0];
    const entry = (e) => {
      const img = one(e, "img"), pic = img && all(img, (c) => c.tag === "img")[0];
      const line = one(e, "line"), scans = one(line, "dim small");
      return { cls: e.className, name: text(one(e, "nm")), paths: text(one(e, "paths")), scans: scans ? text(scans) : "",
               tags: one(line, "tags state").children.map((t) => [t.className.replace("badge ", ""), text(t)]),
               picture: pic ? { src: pic.src, loading: pic.attrs.loading } : null,
               placeholder: img && !pic ? text(img) : null, forget: all(e, (c) => c.tag === "button").map(text) };
    };
    const view = () => ({
      box: h.el("projects").className, on: ["cards", "list"].filter((v) => h.classes("home-" + v).has("on")),
      pressed: ["cards", "list"].map((v) => h.el("home-" + v).attrs["aria-pressed"]),
      stored: store.get("polaroid-home-view") || null, entries: h.el("projects").children.map(entry),
    });
    this.home = { projects: input.projects, recent_inputs: [], current: null };
    await h.settle();                          // the page's own start has loaded the home page
    const out = { at_load: switchAtLoad, first: view() };
    const broken = input.projects.findIndex((p) => p.cover);
    if (broken >= 0 && out.first.box === "cards") {      // the picture's file is gone: the placeholder takes its place
      const img = one(h.el("projects").children[broken], "img");
      img.children[0].onerror();
      out.broken = entry(h.el("projects").children[broken]);
    }
    h.el("home-list").onclick();
    out.list = view();
    h.el("home-cards").onclick();
    out.cards = view();
    h.call("tick = async () => {}");
    for (const e of h.el("projects").children) await e.children[0].onclick();
    out.opened = posts.filter((p) => p.path === "/api/project/open").map((p) => p.body);
    return out;
  },
};

// the export state the home page asks for per project. argv[4] is {projects, answers}: answers by output folder, each
// an answer of /api/home/export or "fail". Every request is held until the scenario releases it.
SCENARIOS.home_export = {
  settings: BASE,
  async run(h, input) {
    const text = (e) => (e.children.length ? e.children.map((c) => (typeof c === "string" ? c : text(c))).join("") : e.textContent);
    const all = (e, test) => (e.children || []).flatMap((c) => (typeof c === "string" ? [] : [...(test(c) ? [c] : []), ...all(c, test)]));
    const entries = () => h.el("projects").children;
    const tags = () => Object.fromEntries(entries().map((e) => [text(all(e, (c) => c.className === "nm")[0]),
      all(e, (c) => c.className === "tags state")[0].children.map(text)]));
    const projects = input.projects;
    const asked = [], waiting = [];
    let homes = 0;
    this.projects = projects;
    Object.defineProperty(this, "home", { configurable: true, get: () => { homes += 1; return { projects: JSON.parse(JSON.stringify(this.projects)), recent_inputs: [], current: null }; } });
    this.exportReply = (output) => new Promise((resolve, reject) => {
      asked.push(output);
      waiting.push(() => { const a = input.answers[output]; if (a === "fail") reject(new Error("no connection")); else resolve(a); });
    });
    const release = async () => { waiting.shift()(); await h.settle(); };
    const drain = async () => { while (waiting.length) await release(); };
    const state = () => ({ tags: tags(), asked: asked.slice(), open: waiting.length, msg: h.el("msg").textContent });
    await h.settle();
    const pictures = () => entries().map((e) => all(e, (c) => c.tag === "img")[0]);
    const before = pictures();
    const out = { rendered: state(), steps: [] };
    while (waiting.length) { await release(); out.steps.push(state()); }
    out.pictures_kept = pictures().every((im, i) => im === before[i]);
    // the same page again: what is still valid is not asked for; a changed stamp is
    asked.length = 0;
    this.projects = projects.map((p) => (p.name === input.changed ? { ...p, export_stamp: "new" } : p));
    await h.call("loadHome()");
    await h.settle();
    out.again = state();
    await drain();
    out.again_all = asked.slice();
    // the other view shows the same without asking
    asked.length = 0;
    h.el("home-list").onclick();
    out.list = state();
    // leaving the home page stops the queue
    h.call("S.exports = new Map(); tick = async () => {}");
    h.el("home-cards").onclick();
    asked.length = 0;
    await h.call("loadHome()");
    await h.settle();
    await h.call('openProject({ output: "x" })');
    await release();
    await h.settle();
    out.left = { asked: asked.slice(), open: waiting.length };
    // what is on screen comes first
    h.call("S.exports = new Map()");
    await h.call("loadHome()");
    await h.settle();
    await drain();
    h.call("S.exports = new Map()");
    h.call("renderProjects(S.home)");
    const last = projects.filter((p) => p.export_stamp).pop().output;
    h.call("window.innerHeight = 500");
    for (const p of projects) {
      const top = p.output === last ? 10 : 2000;
      h.call(`S.stateBoxes.get(${JSON.stringify(p.output)})`).getBoundingClientRect = () => ({ top, bottom: top + 20 });
    }
    asked.length = 0;
    h.call("checkExports()");
    out.on_screen_first = asked.slice();
    await drain();
    out.homes = homes;
    out.timeout = await h.call("withTimeout(new Promise(() => {}), 20).then(() => 'answered', (e) => e.message)");
    h.call('S.view = "project"; stopExportChecks()');
    return out;
  },
};

// a project with a run going is not asked for until the run has ended; argv[4] sets a short busy_poll_ms
SCENARIOS.home_busy = {
  settings: BASE,
  async run(h, input) {
    const text = (e) => (e.children.length ? e.children.map((c) => (typeof c === "string" ? c : text(c))).join("") : e.textContent);
    const all = (e, test) => (e.children || []).flatMap((c) => (typeof c === "string" ? [] : [...(test(c) ? [c] : []), ...all(c, test)]));
    const tags = () => h.el("projects").children.map((e) => all(e, (c) => c.className === "tags state")[0].children.map(text));
    const asked = [];
    let busy = true, reads = 0;
    Object.defineProperty(this, "home", { configurable: true, get: () => { reads += 1; return { projects: input.projects.map((p, i) => ({ ...p, busy: i === 0 && busy })), recent_inputs: [], current: null }; } });
    this.exportReply = async (output) => { asked.push(output); return input.answers[output]; };
    const until = async (done) => {      // wait for what happens, not for a fixed time
      const end = Date.now() + 10000;
      while (!done()) {
        if (Date.now() > end) throw new Error(`not reached: ${reads} reads of /api/home, asked ${asked}`);
        await new Promise((r) => setTimeout(r, 5));
      }
    };
    await h.settle();
    const out = { running: { tags: tags(), asked: asked.slice() } };
    const seen = reads;
    await until(() => reads >= seen + 2);      // looks while the run still goes
    out.still = { asked: asked.slice() };
    busy = false;
    await until(() => asked.length === 2);
    await h.settle();
    const after = reads;
    await new Promise((r) => setTimeout(r, 4 * input.busy_poll_ms));
    out.ended = { tags: tags(), asked: asked.slice(), reads_after: reads - after };
    h.call('S.view = "project"; stopExportChecks()');
    return out;
  },
};

const sent = [], listeners = {}, posts = [];
const history = { state: null, backs: 0, replaceState() {}, pushState(s) { this.state = s; }, back() { this.backs += 1; } };
let scenario = null;
async function fetch(path, opt) {
  if (opt && opt.method === "POST") posts.push({ path, body: JSON.parse(opt.body) });
  if (opt && opt.method === "POST" && path === "/api/project/settings") sent.push(JSON.parse(opt.body));
  if (opt && opt.method === "POST" && path === "/api/project/settings" && scenario.refuse) {
    return { ok: false, status: 400, statusText: "Bad Request", json: async () => scenario.refuse };
  }
  const counts = { ok: 0, needs_review: 0, failed: 0, detected: 0, pending: 0, exported: 0, total: 0, to_export: 0, to_retag: 0, to_headers: 0 };
  if (path.startsWith("/api/home/export?output=")) {
    const answer = await scenario.exportReply(decodeURIComponent(path.slice(path.indexOf("=") + 1)));
    return { ok: true, status: 200, json: async () => answer };
  }
  const body = path === "/api/project/progress" ? { rev: "1", counts, run: null, previews_pending: 0, lock: null, can_run: true, scale_error: null }
    : path === "/api/project/scans" ? { rev: "1", counts, scans: [] }
    : path === "/api/project/settings" ? { settings: scenario.settings, profiles: scenario.profiles, running: false, locked_by: null }
    : path === "/api/project/metadata/preview" ? { scan: null, errors: {} }
    : path === "/api/project" ? { project: null }
    : path === "/api/home" ? scenario.home || { projects: [], recent_inputs: [], current: null }
    : path === "/api/project/open" ? { input: "in", output: "out", name: "out" } : {};
  return { ok: true, status: 200, json: async () => body };
}
const search = (SCENARIOS[process.argv[3]] || {}).search || "";
const appPage = themeParts();
document.documentElement = appPage.documentElement;
const win = Object.assign(appPage.window, {
  addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); if (type === "storage") appPage.storage.push(fn); },
  location: { search, pathname: "/" },
});
const ctx = vm.createContext({
  document, window: win,
  location: { search, pathname: "/" }, history,
  URLSearchParams, encodeURIComponent, fetch, setTimeout, clearTimeout, setInterval() { return 0; }, clearInterval() {}, console,
  requestAnimationFrame() {}, getComputedStyle() { return {}; }, navigator: {}, EventSource: function () {},
});
if (input && input.busy_poll_ms) win.POLAROID_BUSY_POLL_MS = input.busy_poll_ms;
vm.runInContext(themeScript(APP_PAGE), ctx, { filename: "theme.js" });
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), ctx, { filename: "app.js" });
switchAtLoad = ["cards", "list"].filter((v) => document.getElementById("home-" + v).classList.contains("on"));

scenario = SCENARIOS[process.argv[3]];
if (!scenario) { console.error("unknown scenario " + process.argv[3]); process.exit(2); }
const helpers = {
  page: appPage,
  call: (code) => vm.runInContext(code, ctx),
  el: (id) => document.getElementById(id),
  classes: (id) => classes.get(id),
  lastPost: () => sent[sent.length - 1],
  posts: () => sent.length,
  history,
  frames: () => document.getElementById("fixview").children.filter((c) => c.tag === "iframe"),
  fire: (type, ev) => { for (const fn of listeners[type] || []) fn(ev); },
  popstate: () => { history.state = null; for (const fn of listeners.popstate || []) fn({}); },
  settle: () => new Promise((r) => setTimeout(r, 20)),
};
scenario.run(helpers, input).then((out) => console.log(JSON.stringify(out)), (e) => { console.error("harness error:", e); process.exit(1); });
