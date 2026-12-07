/* Ariadne run browser: views. All data comes from the read-only JSON API and raw-file route.
 * The DOM is built with textContent only (never innerHTML), so run data can never become markup. */
"use strict";

(() => {
  const L = Logic;
  const app = document.getElementById("app");
  const crumbs = document.getElementById("crumbs");
  const ROW_STEP = 500;

  function h(tag, props, ...children) {
    const el = tag === "svg" || props?.svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v === null || v === undefined || v === false || k === "svg") continue;
      if (k === "class") el.setAttribute("class", v);
      else if (k === "text") el.textContent = v;
      else if (k === "style") Object.assign(el.style, v);
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : String(v));
    }
    append(el, children);
    return el;
  }

  function s(tag, attrs, ...children) {
    return h(tag, { ...attrs, svg: true }, ...children);
  }

  function append(el, children) {
    for (const c of children.flat(Infinity)) {
      if (c === null || c === undefined || c === false) continue;
      el.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return el;
  }

  function mount(el, ...children) {
    el.replaceChildren();
    return append(el, children);
  }

  const TONES = {
    good: ["ok", "kept", "applied", "green", "low", "live", "passed"],
    bad: ["failed", "error", "rolled_back", "red", "high", "broken"],
    warn: ["skipped", "incomplete", "medium", "pending", "yellow", "offline", "fallback"],
  };

  function tone(value) {
    const v = L.str(value).toLowerCase();
    for (const [t, words] of Object.entries(TONES)) if (words.includes(v)) return t;
    return "";
  }

  function pill(value, opts = {}) {
    const text = L.str(value) || "–";
    const t = opts.tone ?? tone(value);
    return h("span", { class: `pill ${t ? "tone-" + t : ""} ${opts.plain ? "plain" : ""}`, text: text.replace(/_/g, " ") });
  }

  function diffStat(added, removed) {
    return [h("span", { class: "stat-add", text: `+${added}` }), " ", h("span", { class: "stat-del", text: `−${removed}` })];
  }

  function tile(k, v, d) {
    return h("div", { class: "tile" }, h("div", { class: "k", text: k }), h("div", { class: "v", text: v }), d ? h("div", { class: "d", text: d }) : null);
  }

  function panel(title, body, opts = {}) {
    return h("section", { class: "panel", id: opts.id },
      title ? h("div", { class: "panel-head" }, h("h2", { text: title }), opts.hint ? h("span", { class: "hint", text: opts.hint }) : null, opts.action || null) : null,
      h("div", { class: `panel-body ${opts.flush ? "flush" : ""}` }, body));
  }

  function empty(text) {
    return h("div", { class: "empty", text });
  }

  function notice(kind, label, text) {
    return h("div", { class: `notice ${kind}` }, h("b", { text: label + " " }), text);
  }

  /** Stacked bar plus legend from [{label, value, fill}]. */
  function stacked(parts, opts = {}) {
    const total = parts.reduce((a, p) => a + (p.value || 0), 0);
    const bar = h("div", { class: `bar ${opts.lg ? "lg" : ""}`, title: parts.map((p) => `${p.label}: ${p.value}`).join(" · ") },
      parts.filter((p) => p.value > 0).map((p) => h("i", { class: p.fill, style: { width: `${(100 * p.value) / total}%` } })));
    if (opts.bare) return bar;
    return h("div", {}, bar, h("div", { class: "legend" },
      parts.map((p) => h("span", {}, h("i", { class: p.fill }), p.label, " ", h("b", { text: L.fmtInt(p.value) })))));
  }

  function seg(options, current, onChange) {
    return h("div", { class: "seg", role: "group" }, options.map(([value, label]) =>
      h("button", { type: "button", "aria-pressed": String(value === current), text: label, onclick: () => onChange(value) })));
  }

  function search(placeholder, value, onInput) {
    return h("input", { class: "search", type: "search", placeholder, value, "aria-label": placeholder,
      oninput: (e) => onInput(e.target.value) });
  }

  /**
   * A sortable table. columns: [{key, label, num, sort (value fn), render (row => node), cls}].
   * Re-renders its own body when a header is clicked; limits rows with a "show more" button.
   */
  function table(columns, rows, opts = {}) {
    let sortKey = opts.sortKey || null, dir = opts.dir || "asc", limit = ROW_STEP;
    const wrap = h("div", { class: "table-wrap" });
    const draw = () => {
      const col = columns.find((c) => c.key === sortKey);
      const sorted = col ? L.sortBy(rows, col.sort || ((r) => r[col.key]), dir) : rows;
      const head = h("tr", {}, columns.map((c) => {
        const th = h("th", { class: `${c.num ? "n" : ""} ${c.nosort ? "" : "sortable"}`, text: c.label, scope: "col",
          "aria-sort": c.key === sortKey ? (dir === "asc" ? "ascending" : "descending") : null });
        if (!c.nosort) th.addEventListener("click", () => {
          dir = sortKey === c.key && dir === "asc" ? "desc" : sortKey === c.key ? "asc" : c.num ? "desc" : "asc";
          sortKey = c.key;
          draw();
        });
        return th;
      }));
      const body = sorted.slice(0, limit).map((r) => {
        const tr = h("tr", { class: opts.onRow ? "link" : "" }, columns.map((c) =>
          h("td", { class: `${c.num ? "n" : ""} ${c.cls || ""}` }, c.render ? c.render(r) : L.str(r[c.key]) || "–")));
        if (opts.onRow) tr.addEventListener("click", (e) => { if (!e.target.closest("a")) opts.onRow(r); });
        return tr;
      });
      const more = sorted.length > limit
        ? h("div", { class: "empty" }, `Showing ${L.fmtInt(limit)} of ${L.fmtInt(sorted.length)} rows. `,
            h("button", { class: "btn small", type: "button", text: "Show more", onclick: () => { limit += ROW_STEP; draw(); } }))
        : null;
      mount(wrap, h("table", {}, h("thead", {}, head), h("tbody", {}, body)), more);
    };
    draw();
    return rows.length ? wrap : empty(opts.empty || "Nothing to show.");
  }

  function setCrumbs(...parts) {
    mount(crumbs, parts.flatMap((p, i) => [i ? h("span", { class: "sep", text: "/" }) : null,
      p.href ? h("a", { href: p.href, text: p.text }) : h("span", { text: p.text })]));
    document.title = parts.length ? `${parts[parts.length - 1].text} · Ariadne` : "Ariadne";
  }

  const cache = new Map();

  async function fetchData(url, kind = "json") {
    const key = `${kind}:${url}`;
    if (!cache.has(key)) {
      cache.set(key, fetch(url, { headers: { Accept: kind === "json" ? "application/json" : "text/plain" } }).then(async (r) => {
        if (!r.ok) {
          const err = new Error(r.status === 404 ? "not found" : `HTTP ${r.status}`);
          err.status = r.status;
          throw err;
        }
        return kind === "json" ? r.json() : r.text();
      }));
      cache.get(key).catch(() => cache.delete(key));
    }
    return cache.get(key);
  }

  const enc = encodeURIComponent;
  const fileUrl = (run, path, download) =>
    `/runs/${enc(run)}/files/${path.split("/").map(enc).join("/")}${download ? "?download=1" : ""}`;

  const indexState = { q: "", status: "all", kind: "all" };

  async function indexView() {
    setCrumbs({ text: "Runs" });
    mount(app, empty("Loading runs…"));
    const data = await fetchData("/api/runs");
    const runs = L.arr(data.runs);
    const counts = L.obj(data.status_counts);
    const kept = runs.reduce((a, r) => a + (r.kept || 0), 0);
    const batches = runs.reduce((a, r) => a + (r.n_batches || 0), 0);
    const rolled = runs.reduce((a, r) => a + (r.rolled_back || 0), 0);

    const head = h("div", { class: "head" },
      h("div", {}, h("h1", { text: "Migration runs" }),
        h("div", { class: "sub" }, h("span", {}, "Runs root ", h("code", { text: L.str(data.root) })))),
      h("div", { class: "head-actions" }, h("a", { class: "btn", href: "/api/runs", text: "JSON" })));

    if (!runs.length) {
      mount(app, head, panel(null, empty("No run directories found. Run `ariadne plan` or `ariadne migrate` to create one.")));
      return;
    }

    const tiles = h("div", { class: "tiles" },
      tile("Runs", L.fmtInt(runs.length), `${counts.ok || 0} ok · ${counts.failed || 0} failed · ${counts.incomplete || 0} incomplete`),
      tile("Sites found", L.fmtInt(runs.reduce((a, r) => a + (r.n_sites || 0), 0)), "confirmed call sites, all runs"),
      tile("Batches kept", `${L.fmtInt(kept)} / ${L.fmtInt(batches)}`, `${L.fmtInt(rolled)} rolled back`),
      tile("Mean site recall", L.fmtPct(L.mean(runs.map((r) => r.recall))), "vs. AST ground truth"),
      tile("Compute time", L.fmtDuration(runs.reduce((a, r) => a + (r.total_s || 0), 0)), "sum of run durations"));

    const charts = h("div", { class: "grid" },
      panel("Recall over runs", recallChart(runs), { hint: "oldest → newest" }),
      panel("Specs", specSummary(runs)));

    const listHost = h("div");
    const drawList = () => {
      const rows = runs.filter((r) =>
        (indexState.status === "all" || r.status === indexState.status) &&
        (indexState.kind === "all" || L.runKind(r.dry_run) === indexState.kind) &&
        L.matches(indexState.q, r.name, r.spec, r.planner, r.sie_mode, r.branch, r.error));
      mount(listHost,
        h("div", { class: "toolbar" },
          h("div", { class: "grow" }, search("Filter runs by name, spec, planner…", indexState.q, (v) => { indexState.q = v; drawRows(); })),
          seg([["all", "All"], ["ok", "OK"], ["failed", "Failed"], ["incomplete", "Incomplete"]], indexState.status, (v) => { indexState.status = v; drawList(); }),
          seg([["all", "Any kind"], ["plan", "Plan"], ["migrate", "Migrate"]], indexState.kind, (v) => { indexState.kind = v; drawList(); }),
          h("span", { class: "count", text: `${rows.length} of ${runs.length}` })),
        panel(null, runTable(rows), { flush: true }));
    };
    const drawRows = keepFocus(listHost, drawList);
    drawList();
    listHost.style.marginTop = "16px";
    mount(app, head, tiles, charts, listHost);
  }

  function runTable(rows) {
    const go = (r) => navigate(`/runs/${enc(r.name)}/`);
    return table([
      { key: "name", label: "Run", render: (r) => [
        h("a", { class: "primary", href: `/runs/${enc(r.name)}/`, text: r.name }),
        h("div", { class: "secondary", text: L.str(r.spec) || "unknown spec" }),
        r.error ? h("div", { class: "secondary err", text: r.error }) : null] },
      { key: "date", label: "Date", cls: "nowrap", render: (r) => L.fmtDate(r.date) },
      { key: "kind", label: "Kind", sort: (r) => L.runKind(r.dry_run), render: (r) => L.runKind(r.dry_run) },
      { key: "sie_mode", label: "SIE", render: (r) => r.sie_mode ? pill(r.sie_mode, { plain: true }) : "–" },
      { key: "planner", label: "Planner", render: (r) => L.str(r.planner) || "–" },
      { key: "n_sites", label: "Sites", num: true, render: (r) => L.fmtInt(r.n_sites) },
      { key: "kept", label: "Batches", sort: (r) => r.n_batches, render: (r) => outcomeCell(r) },
      { key: "recall", label: "Recall", num: true, render: (r) => L.fmtPct(r.recall) },
      { key: "total_s", label: "Duration", num: true, render: (r) => L.fmtDuration(r.total_s) },
      { key: "status", label: "Status", render: (r) => pill(r.status) },
    ], rows, { onRow: go, empty: "No runs match these filters." });
  }

  function outcomeCell(r) {
    if (!L.isNum(r.n_batches) && !L.isNum(r.kept)) return "–";
    const parts = [
      { label: "kept", value: r.kept || 0, fill: "fill-good" },
      { label: "rolled back", value: r.rolled_back || 0, fill: "fill-bad" },
      { label: "skipped", value: r.skipped || 0, fill: "fill-warn" },
    ];
    const known = parts.reduce((a, p) => a + p.value, 0);
    if (L.isNum(r.n_batches) && r.n_batches > known) parts.push({ label: "pending", value: r.n_batches - known, fill: "fill-muted" });
    return h("div", { style: { minWidth: "120px" } }, stacked(parts, { bare: true }),
      h("div", { class: "secondary", text: `${r.kept || 0} kept · ${r.rolled_back || 0} rb · ${r.skipped || 0} skip` }));
  }

  function recallChart(runs) {
    const pts = L.sortBy(runs.filter((r) => L.isNum(r.recall)), (r) => r.date || r.name);
    if (pts.length < 1) return empty("No run has a recall measurement yet.");
    const W = 560, H = 120, P = { l: 34, r: 10, t: 10, b: 18 };
    const x = (i) => P.l + (pts.length === 1 ? (W - P.l - P.r) / 2 : (i * (W - P.l - P.r)) / (pts.length - 1));
    const y = (v) => P.t + (1 - v) * (H - P.t - P.b);
    const d = pts.map((r, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(r.recall).toFixed(1)}`).join(" ");
    const area = `${d} L${x(pts.length - 1).toFixed(1)},${y(0)} L${x(0).toFixed(1)},${y(0)} Z`;
    return s("svg", { class: "spark", viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img", "aria-label": "Site recall per run" },
      [0, 0.5, 1].map((v) => [s("line", { class: "grid-line", x1: P.l, x2: W - P.r, y1: y(v), y2: y(v) }),
        s("text", { class: "tick", x: 4, y: y(v) + 3, text: L.fmtPct(v, 0) })]),
      pts.length > 1 ? s("path", { class: "area", d: area }) : null,
      pts.length > 1 ? s("path", { class: "line", d }) : null,
      pts.map((r, i) => s("circle", { class: "dot", cx: x(i), cy: y(r.recall), r: 3.5 },
        s("title", { text: `${r.name}: ${L.fmtPct(r.recall)}` }))));
  }

  function specSummary(runs) {
    const bySpec = new Map();
    for (const r of runs) {
      const k = L.str(r.spec) || "unknown";
      const e = bySpec.get(k) || { spec: k, runs: 0, ok: 0, sites: 0, last: null };
      e.runs++;
      e.ok += r.status === "ok" ? 1 : 0;
      e.sites = Math.max(e.sites, r.n_sites || 0);
      if (!e.last || L.str(r.date) > L.str(e.last.date)) e.last = r;
      bySpec.set(k, e);
    }
    return table([
      { key: "spec", label: "Spec", render: (e) => h("code", { text: e.spec }) },
      { key: "runs", label: "Runs", num: true },
      { key: "ok", label: "OK", num: true },
      { key: "sites", label: "Max sites", num: true, render: (e) => L.fmtInt(e.sites) },
      { key: "last", label: "Latest", sort: (e) => e.last?.date, render: (e) => h("a", { href: `/runs/${enc(e.last.name)}/`, text: L.fmtDate(e.last.date) }) },
    ], [...bySpec.values()], { sortKey: "runs", dir: "desc" });
  }

  const TABS = [
    ["overview", "Overview"], ["batches", "Batches"], ["sites", "Sites"], ["diff", "Diff"],
    ["events", "Events"], ["report", "Report"], ["files", "Files"],
  ];

  async function runView(name, tab) {
    setCrumbs({ text: "Runs", href: "/" }, { text: name });
    let d;
    try {
      d = await fetchData(`/api/runs/${enc(name)}`);
    } catch (e) {
      if (e.status === 404) return notFound(`There is no run named “${name}” in this runs directory.`);
      throw e;
    }
    const row = L.obj(d.row), summary = L.obj(d.summary);
    const has = new Set(L.arr(d.files).map((f) => f.path));
    const batches = L.batches(d), sites = L.sites(d);
    const available = {
      overview: true, batches: true, sites: true, diff: has.has("diff.patch"),
      events: has.has("events.jsonl"), report: has.has("report.md"), files: true,
    };
    if (!available[tab]) tab = "overview";
    const counts = { batches: batches.length, sites: d.n_sites, files: L.arr(d.files).length };

    const head = h("div", { class: "head" },
      h("div", {},
        h("div", { style: { display: "flex", alignItems: "center", gap: "10px" } }, h("h1", { text: name }), pill(row.status)),
        h("div", { class: "sub" },
          h("span", {}, "Spec ", h("code", { text: L.str(row.spec) || "–" })),
          h("span", { text: L.runKind(row.dry_run) === "plan" ? "Dry run (plan only)" : L.runKind(row.dry_run) === "migrate" ? "Migration" : "Unknown kind" }),
          h("span", { text: L.fmtDate(row.date) }),
          row.branch ? h("span", {}, "Branch ", h("code", { text: row.branch })) : null)),
      h("div", { class: "head-actions" },
        has.has("report.html") ? h("a", { class: "btn", href: fileUrl(name, "report.html"), text: "HTML report" }) : null,
        h("a", { class: "btn", href: `/api/runs/${enc(name)}`, text: "JSON" })));

    const notes = [
      row.error ? notice("bad", "Run failed:", row.error) : null,
      L.arr(row.problems).length ? notice("warn", "Unreadable artifacts:", L.arr(row.problems).join(", ")) : null,
      !d.summary ? notice("warn", "No summary.json.", "This run did not finish; figures come from whatever artifacts it left.") : null,
    ];

    const tabs = h("nav", { class: "tabs", "aria-label": "Run sections" }, TABS.filter(([k]) => available[k]).map(([k, label]) =>
      h("a", { href: `#${k}`, "aria-current": k === tab ? "page" : null }, label,
        counts[k] !== undefined ? h("span", { class: "count", text: L.fmtInt(counts[k]) }) : null)));

    const body = h("div");
    mount(app, head, notes, tabs, body);
    const views = { overview: overviewTab, batches: batchesTab, sites: sitesTab, diff: diffTab, events: eventsTab, report: reportTab, files: filesTab };
    await views[tab](body, { d, name, row, summary, batches, sites });
  }

  async function overviewTab(el, { d, name, row, summary, batches, sites }) {
    const bs = L.countBy(batches, "status");
    const ss = L.countBy(sites, "status");
    const risk = L.countBy(sites, "risk");
    const evals = L.evalRows(summary, d.eval);
    const siteEval = evals.find((e) => e.name === "sites");
    const retEval = evals.find((e) => e.name === "retrieval");
    const diffTile = tile("Diff", "…", "loading");

    const tiles = h("div", { class: "tiles" },
      tile("Confirmed sites", L.fmtInt(d.n_sites), L.isNum(summary.n_candidates) ? `from ${L.fmtInt(summary.n_candidates)} candidates` : null),
      tile("Batches", L.fmtInt(batches.length || row.n_batches), `${bs.kept || 0} kept · ${bs.rolled_back || 0} rolled back`),
      tile("Site recall", L.fmtPct(siteEval?.recall ?? row.recall), siteEval?.precision != null ? `precision ${L.fmtPct(siteEval.precision)}` : null),
      tile("Retrieval recall", L.fmtPct(retEval?.recall ?? row.retrieval_recall), retEval?.precision != null ? `precision ${L.fmtPct(retEval.precision)}` : null),
      diffTile,
      tile("Duration", L.fmtDuration(row.total_s ?? summary.total_s), L.str(row.planner || summary.planner) || null));

    const missing = [];
    const only = (label, ok, build) => { if (ok) return build(); missing.push(label); return null; };
    const outcome = [
      only("batches", batches.length, () => panel("Batch outcomes", stacked([
        { label: "kept", value: bs.kept || 0, fill: "fill-good" },
        { label: "rolled back", value: bs.rolled_back || 0, fill: "fill-bad" },
        { label: "skipped", value: bs.skipped || 0, fill: "fill-warn" },
        { label: "pending", value: bs.pending || 0, fill: "fill-muted" },
      ], { lg: true }))),
      only("sites", sites.length, () => panel("Site status", stacked([
        { label: "applied", value: ss.applied || 0, fill: "fill-good" },
        { label: "rolled back", value: ss.rolled_back || 0, fill: "fill-bad" },
        { label: "skipped", value: ss.skipped || 0, fill: "fill-warn" },
        { label: "failed", value: ss.failed || 0, fill: "fill-bad" },
        { label: "pending", value: ss.pending || 0, fill: "fill-muted" },
      ], { lg: true }))),
      sites.length ? panel("Risk mix", stacked([
        { label: "low", value: risk.low || 0, fill: "fill-good" },
        { label: "medium", value: risk.medium || 0, fill: "fill-warn" },
        { label: "high", value: risk.high || 0, fill: "fill-bad" },
        { label: "unrated", value: sites.length - (risk.low || 0) - (risk.medium || 0) - (risk.high || 0), fill: "fill-muted" },
      ], { lg: true })) : null,
    ].filter(Boolean);

    const timings = L.stageTimings(summary);
    const max = Math.max(0, ...timings.map((t) => t.seconds));
    const timingPanel = only("stage timings", timings.length, () => panel("Stage timings", h("div", { class: "hbars" }, timings.map((t) => [
      h("span", { class: "lbl", text: t.stage }),
      h("div", { class: "track" }, h("i", { style: { width: `${max ? (100 * t.seconds) / max : 0}%` } })),
      h("span", { class: "val", text: `${L.fmtDuration(t.seconds)} · ${L.fmtPct(t.share, 0)}` })])),
      { hint: L.isNum(summary.total_s) ? `total ${L.fmtDuration(summary.total_s)}` : null }));

    const evalPanel = only("evaluation", evals.length, () => panel("Evaluation", table([
      { key: "name", label: "Measure", render: (e) => h("code", { text: e.name }) },
      { key: "recall", label: "Recall", num: true, render: (e) => L.fmtPct(e.recall) },
      { key: "precision", label: "Precision", num: true, render: (e) => L.fmtPct(e.precision) },
      { key: "tp", label: "TP", num: true, render: (e) => L.fmtInt(e.tp) },
      { key: "fp", label: "FP", num: true, render: (e) => L.fmtInt(e.fp) },
      { key: "fn", label: "FN", num: true, render: (e) => L.fmtInt(e.fn) },
    ], evals), { flush: true, hint: L.obj(L.obj(d.eval).ground_truth).method ? `ground truth: ${d.eval.ground_truth.method}` : null }));

    const usage = L.sieUsage(summary);
    const usagePanel = only("SIE usage", usage.length, () => panel("SIE model usage", table([
      { key: "capability", label: "Capability", render: (u) => h("code", { text: u.capability }) },
      { key: "mode", label: "Mode", render: (u) => pill(u.mode) },
      { key: "calls", label: "Calls", num: true, render: (u) => L.fmtInt(u.calls) },
      { key: "items", label: "Items", num: true, render: (u) => L.fmtInt(u.items) },
      { key: "total_ms", label: "Time", num: true, render: (u) => L.fmtDuration(L.isNum(u.total_ms) ? u.total_ms / 1000 : null) },
      { key: "avg", label: "Per call", num: true, sort: (u) => (u.calls ? u.total_ms / u.calls : null), render: (u) => u.calls && L.isNum(u.total_ms) ? L.fmtDuration(u.total_ms / u.calls / 1000) : "–" },
      { key: "fallbacks", label: "Fallbacks", num: true, render: (u) => u.fallbacks ? h("span", { class: "err", text: L.fmtInt(u.fallbacks) }) : "0" },
    ], usage), { flush: true }));

    const pu = L.obj(summary.planner_usage);
    const plan = L.obj(d.plan);
    const details = panel("Run details", h("dl", { class: "kv" },
      kv("Repository", summary.repo ? h("code", { text: summary.repo }) : null),
      kv("Branch", row.branch ? h("code", { text: row.branch }) : null),
      kv("SIE mode", row.sie_mode ? pill(row.sie_mode) : null),
      kv("Planner", L.str(pu.model || row.planner || plan.planner) || null),
      kv("Planner calls", L.isNum(pu.calls) ? `${L.fmtInt(pu.calls)} calls · ${L.fmtInt(pu.input_tokens)} in / ${L.fmtInt(pu.output_tokens)} out tokens` : null),
      kv("Plan notes", L.str(plan.notes) || null),
      kv("Data source", row.source === "events" ? "events.jsonl (no summary)" : "summary.json"),
      kv("Not recorded", missing.length ? h("span", { class: "muted", text: missing.join(", ") }) : null)));

    mount(el, tiles,
      outcome.length ? h("div", { class: "grid" }, outcome) : null,
      h("div", { class: "grid", style: { marginTop: outcome.length ? "16px" : "0" } }, timingPanel, details),
      evalPanel, usagePanel);
    missedPanel(el, evals);

    const setDiffTile = (value, detail) =>
      mount(diffTile, h("div", { class: "k", text: "Diff" }), h("div", { class: "v" }, value), h("div", { class: "d", text: detail }));
    if (!L.arr(d.files).some((f) => f.path === "diff.patch")) return setDiffTile("–", "no diff.patch");
    try {
      const diff = L.parseDiff(await fetchData(fileUrl(name, "diff.patch"), "text"));
      setDiffTile(diffStat(diff.added, diff.removed), `${diff.n_files} file(s) changed`);
    } catch {
      setDiffTile("–", "unreadable");
    }
  }

  function kv(label, value) {
    return value === null || value === undefined || value === "" ? null : [h("dt", { text: label }), h("dd", {}, value)];
  }

  function missedPanel(el, evals) {
    const rows = evals.flatMap((e) => [
      ...e.missed.map((m) => ({ measure: e.name, kind: "missed", ...L.obj(m) })),
      ...e.false_positives.map((m) => ({ measure: e.name, kind: "false positive", ...L.obj(m) })),
    ]);
    if (!rows.length) return;
    el.append(panel("Evaluation misses", table([
      { key: "kind", label: "Kind", render: (r) => pill(r.kind, { tone: r.kind === "missed" ? "bad" : "warn" }) },
      { key: "measure", label: "Measure", render: (r) => h("code", { text: r.measure }) },
      { key: "path", label: "Location", render: (r) => h("code", { text: `${L.str(r.path)}${L.isNum(r.start_line) ? `:${r.start_line}` : L.isNum(r.line) ? `:${r.line}` : ""}${L.isNum(r.end_line) && r.end_line !== r.start_line ? `–${r.end_line}` : ""}` }) },
    ], rows), { flush: true, hint: "missed sites hurt recall; false positives hurt precision" }));
  }

  const batchState = { q: "", status: "all" };

  function batchesTab(el, { batches }) {
    if (!batches.length) return mount(el, panel(null, empty("This run has no batches (no plan.json, or the plan was empty).")));
    const statuses = Object.keys(L.countBy(batches, "status"));
    const host = h("div");
    const draw = () => {
      const rows = batches.filter((b) => (batchState.status === "all" || b.status === batchState.status) &&
        L.matches(batchState.q, b.id, b.paths.join(" "), b.tests, b.notes, b.risk));
      mount(host,
        h("div", { class: "toolbar" },
          h("div", { class: "grow" }, search("Filter by id, file, test summary…", batchState.q, (v) => { batchState.q = v; redraw(); })),
          seg([["all", "All"], ...statuses.map((st) => [st, st.replace(/_/g, " ")])], batchState.status, (v) => { batchState.status = v; draw(); }),
          h("span", { class: "count", text: `${rows.length} of ${batches.length}` })),
        panel(null, rows.length ? rows.map(batchItem) : empty("No batches match."), { flush: true }));
    };
    const redraw = keepFocus(host, draw);
    draw();
    mount(el, host);
  }

  function batchItem(b) {
    return h("details", { class: "batch" },
      h("summary", {},
        h("span", { class: "id", text: b.id || "–" }),
        h("span", {}, pill(b.status)),
        h("span", { class: "gate" }, b.risk ? pill(`${b.risk} risk`, { tone: tone(b.risk) }) : null),
        h("span", { class: "files", text: b.paths.join(", ") || "no edits" }),
        h("span", { class: "meta", text: `${b.site_ids.length} site(s) · ${b.edits.length} edit(s)${b.duration_s !== null ? ` · ${L.fmtDuration(b.duration_s)}` : ""}` })),
      h("div", { class: "batch-body" },
        h("dl", { class: "kv" },
          kv("Test gate", b.gate ? pill(b.gate) : null),
          kv("Tests", b.tests || null),
          kv("Test error", b.test_error ? h("span", { class: "err", text: b.test_error }) : null),
          kv("New failures", b.new_failures.length ? h("code", { text: b.new_failures.join("\n") }) : null),
          kv("Failed tests", b.failed_ids.length ? h("code", { text: b.failed_ids.slice(0, 50).join("\n") }) : null),
          kv("Notes", b.notes || null),
          kv("Sites", b.site_ids.length ? h("code", { class: "secondary", text: b.site_ids.join("  ") }) : null)),
        b.edits.map((e) => h("div", { class: "edit" },
          h("div", { class: "edit-head" }, h("code", { text: `${e.path}${e.start_line !== null ? `:${e.start_line}${e.end_line !== null && e.end_line !== e.start_line ? `–${e.end_line}` : ""}` : ""}` })),
          e.old_text ? h("pre", { class: "old", text: e.old_text }) : null,
          e.new_text ? h("pre", { class: "new", text: e.new_text }) : null,
          e.rationale ? h("div", { class: "edit-why", text: e.rationale }) : null))));
  }

  const siteState = { q: "", risk: "all", status: "all" };

  function sitesTab(el, { d, sites }) {
    if (!sites.length) return mount(el, panel(null, empty("This run has no sites.json.")));
    const statuses = Object.keys(L.countBy(sites, "status"));
    const byFile = L.sortBy(Object.entries(L.countBy(sites, "path")), (e) => e[1], "desc").slice(0, 8);
    const reasons = Object.entries(L.countBy(sites.filter((x) => x.skip_reason), "skip_reason"));
    const host = h("div");
    const draw = () => {
      const rows = sites.filter((x) => (siteState.risk === "all" || x.risk === siteState.risk) &&
        (siteState.status === "all" || x.status === siteState.status) &&
        L.matches(siteState.q, x.path, x.snippet, x.tags.join(" "), x.skip_reason, x.usage_kind));
      mount(host,
        h("div", { class: "toolbar" },
          h("div", { class: "grow" }, search("Filter by path, code, tag, reason…", siteState.q, (v) => { siteState.q = v; redraw(); })),
          seg([["all", "Any risk"], ["low", "Low"], ["medium", "Medium"], ["high", "High"]], siteState.risk, (v) => { siteState.risk = v; draw(); }),
          seg([["all", "Any status"], ...statuses.map((st) => [st, st.replace(/_/g, " ")])], siteState.status, (v) => { siteState.status = v; draw(); }),
          h("span", { class: "count", text: `${rows.length} of ${sites.length}` })),
        panel(null, table([
          { key: "path", label: "Location", cls: "loc", sort: (x) => `${x.path}:${String(x.line ?? 0).padStart(7, "0")}`, render: (x) => h("code", { text: `${x.path}${x.line !== null ? `:${x.line}` : ""}` }) },
          { key: "risk_score", label: "Risk", num: true, render: (x) => h("span", {}, pill(x.risk || "unrated"), x.risk_score !== null ? h("div", { class: "secondary", text: x.risk_score.toFixed(2) }) : null) },
          { key: "usage_kind", label: "Usage", render: (x) => x.usage_kind || "–" },
          { key: "status", label: "Status", render: (x) => [pill(x.status), x.skip_reason ? h("div", { class: "secondary", text: x.skip_reason }) : null] },
          { key: "tags", label: "Tags", sort: (x) => x.tags.join(","), render: (x) => x.tags.length ? x.tags.map((t) => h("div", { class: "nowrap", text: t })) : "–" },
          { key: "snippet", label: "Code", nosort: true, render: (x) => h("code", { class: "snippet", text: x.snippet.trim().slice(0, 400) || "–" }) },
        ], rows, { empty: "No sites match these filters." }), { flush: true }));
    };
    const redraw = keepFocus(host, draw);
    draw();
    mount(el,
      d.sites_truncated ? notice("warn", "Truncated:", `showing the first ${L.fmtInt(sites.length)} of ${L.fmtInt(d.n_sites)} sites. The full list is in sites.json.`) : null,
      h("div", { class: "grid" },
        panel("Most affected files", h("div", { class: "hbars" }, byFile.map(([path, n]) => [
          h("code", { class: "lbl", text: path, title: path }),
          h("div", { class: "track" }, h("i", { style: { width: `${(100 * n) / byFile[0][1]}%` } })),
          h("span", { class: "val", text: L.fmtInt(n) })]))),
        panel("Skip reasons", reasons.length ? h("div", { class: "hbars" }, L.sortBy(reasons, (e) => e[1], "desc").slice(0, 8).map(([why, n]) => [
          h("span", { class: "lbl", text: why, title: why }),
          h("div", { class: "track" }, h("i", { class: "fill-warn", style: { width: `${(100 * n) / sites.length}%` } })),
          h("span", { class: "val", text: L.fmtInt(n) })])) : empty("No site was skipped."))),
      h("div", { style: { height: "16px" } }), host);
  }

  async function diffTab(el, { d, name }) {
    mount(el, empty("Loading diff…"));
    const text = await fetchData(fileUrl(name, "diff.patch"), "text");
    const diff = L.parseDiff(text);
    if (!diff.files.length) return mount(el, panel(null, empty("diff.patch is empty: this run changed no files.")));
    const cap = L.obj(d.limits).max_diff_lines || 5000;
    let budget = cap, truncated = false;
    const fileId = (i) => `file-${i}`;
    const nav = panel(`${diff.n_files} file(s)`, diff.files.map((f, i) =>
      h("a", { href: `#diff/${fileId(i)}`, onclick: (e) => { e.preventDefault(); document.getElementById(fileId(i))?.scrollIntoView({ block: "start" }); } },
        h("span", { class: "p", text: f.path }),
        h("span", { class: "nowrap" }, diffStat(f.added, f.removed)))),
    { flush: true, hint: null });
    nav.classList.add("diff-nav");
    const files = diff.files.map((f, i) => {
      const rows = [];
      for (const hk of f.hunks) {
        if (budget <= 0) { truncated = true; break; }
        rows.push(h("tr", { class: "hunk" }, h("td", { colspan: 3, text: hk.header })));
        for (const ln of hk.lines) {
          if (budget-- <= 0) { truncated = true; break; }
          rows.push(h("tr", { class: ln.type },
            h("td", { class: "ln", text: ln.oldNo ?? "" }), h("td", { class: "ln", text: ln.newNo ?? "" }), h("td", { class: "code", text: ln.text })));
        }
      }
      return h("details", { class: "panel diff-file", id: fileId(i), open: diff.files.length <= 20 || i < 5 },
        h("summary", {}, h("span", { text: f.path }),
          h("span", { class: "stats" }, diffStat(f.added, f.removed))),
        rows.length ? h("div", { class: "table-wrap" }, h("table", { class: "diff-table" }, h("tbody", {}, rows)))
          : h("div", { class: "empty", text: f.meta.join(" · ") || "No content changes (mode or rename only)." }));
    });
    mount(el,
      h("div", { class: "toolbar" },
        h("span", {}, diffStat(diff.added, diff.removed), ` across ${diff.n_files} file(s)`),
        h("span", { class: "count" }, h("a", { class: "btn small", href: fileUrl(name, "diff.patch"), text: "Raw" }), " ",
          h("a", { class: "btn small", href: fileUrl(name, "diff.patch", true), text: "Download" }))),
      truncated ? notice("warn", "Long diff:", `showing the first ${L.fmtInt(cap)} lines. Open the raw diff for the rest.`) : null,
      h("div", { class: "diff-layout" }, nav, h("div", {}, files)));
  }

  const eventState = { q: "", cats: new Set() };

  async function eventsTab(el, { name }) {
    mount(el, empty("Loading events…"));
    const { events, bad } = L.parseEvents(await fetchData(fileUrl(name, "events.jsonl"), "text"));
    if (!events.length) return mount(el, panel(null, empty("events.jsonl holds no readable events.")));
    const cats = L.sortBy(Object.entries(L.countBy(events, (e) => L.eventCategory(e.event))), (e) => e[1], "desc");
    const types = L.sortBy(Object.entries(L.countBy(events, "event")), (e) => e[1], "desc");
    const problems = events.filter((e) => L.eventTone(e.event) === "warn");
    const last = events[events.length - 1];
    const host = h("div");
    const draw = () => {
      const rows = events.filter((e) => (!eventState.cats.size || eventState.cats.has(L.eventCategory(e.event))) &&
        L.matches(eventState.q, e.event, JSON.stringify(e.data)));
      mount(host,
        h("div", { class: "toolbar" },
          h("div", { class: "grow" }, search("Filter events by name or payload…", eventState.q, (v) => { eventState.q = v; redraw(); })),
          h("span", { class: "count", text: `${rows.length} of ${events.length}` })),
        h("div", { class: "chips", style: { marginBottom: "12px" } }, cats.map(([c, n]) =>
          h("button", { class: "chip", type: "button", "aria-pressed": String(eventState.cats.has(c)),
            onclick: () => { eventState.cats.has(c) ? eventState.cats.delete(c) : eventState.cats.add(c); draw(); } },
          c, h("span", { class: "c", text: n })))),
        panel(null, eventTable(rows), { flush: true }));
    };
    const redraw = keepFocus(host, draw);
    draw();
    mount(el,
      bad ? notice("warn", "Skipped lines:", `${bad} line(s) of events.jsonl were not valid JSON objects.`) : null,
      h("div", { class: "tiles" },
        tile("Events", L.fmtInt(events.length), `${types.length} distinct types`),
        tile("Span", L.fmtDuration(last.rel), "first to last event"),
        tile("Warnings", L.fmtInt(problems.length), "failures, rollbacks, fallbacks"),
        tile("Busiest type", types[0] ? L.fmtInt(types[0][1]) : "–", types[0]?.[0])),
      host);
  }

  function eventTable(rows) {
    const preview = (data) => Object.entries(data).filter(([, v]) => v === null || typeof v !== "object").slice(0, 4)
      .map(([k, v]) => `${k}=${typeof v === "string" && v.length > 60 ? v.slice(0, 57) + "…" : v}`).join("  ");
    let limit = ROW_STEP;
    const wrap = h("div", { class: "table-wrap" });
    const draw = () => {
      mount(wrap, h("table", { class: "events" },
        h("thead", {}, h("tr", {}, h("th", { text: "+time" }), h("th", { text: "Event" }), h("th", { text: "Details" }))),
        h("tbody", {}, rows.slice(0, limit).map((e) => h("tr", { class: L.eventTone(e.event) },
          h("td", { class: "t", text: e.rel !== null ? `+${e.rel.toFixed(2)}s` : `#${e.line}` }),
          h("td", { class: "e", text: e.event }),
          h("td", {}, Object.keys(e.data).length
            ? h("details", {}, h("summary", { text: preview(e.data) || "payload" }), h("pre", { text: JSON.stringify(e.data, null, 2) }))
            : h("span", { class: "muted", text: "–" })))))),
      rows.length > limit ? h("div", { class: "empty" }, `Showing ${L.fmtInt(limit)} of ${L.fmtInt(rows.length)} events. `,
        h("button", { class: "btn small", type: "button", text: "Show more", onclick: () => { limit += ROW_STEP; draw(); } })) : null);
    };
    draw();
    return rows.length ? wrap : empty("No events match.");
  }

  async function reportTab(el, { name }) {
    mount(el, empty("Loading report…"));
    const text = await fetchData(fileUrl(name, "report.md"), "text");
    mount(el, panel("report.md", h("div", { class: "markdown" }, h("pre", { text })), {
      action: h("a", { class: "btn small", href: fileUrl(name, "report.md", true), text: "Download" }) }));
  }

  const fileState = { q: "" };

  function filesTab(el, { d, name }) {
    const files = L.arr(d.files);
    const max = L.obj(d.limits).max_file_bytes;
    const host = h("div");
    const draw = () => {
      const rows = files.filter((f) => L.matches(fileState.q, f.path));
      mount(host,
        h("div", { class: "toolbar" },
          h("div", { class: "grow" }, search("Filter files…", fileState.q, (v) => { fileState.q = v; redraw(); })),
          h("span", { class: "count", text: `${rows.length} of ${files.length} · ${L.fmtBytes(files.reduce((a, f) => a + (f.size || 0), 0))}` })),
        panel(null, table([
          { key: "path", label: "File", render: (f) => f.size > max ? h("code", { text: f.path })
            : h("a", { href: fileUrl(name, f.path) }, h("code", { text: f.path })) },
          { key: "size", label: "Size", num: true, render: (f) => L.fmtBytes(f.size) },
          { key: "dl", label: "", nosort: true, render: (f) => f.size > max ? h("span", { class: "muted", text: "too large to serve" })
            : h("a", { class: "btn small", href: fileUrl(name, f.path, true), text: "Download" }) },
        ], rows, { empty: "No files match." }), { flush: true }));
    };
    const redraw = keepFocus(host, draw);
    draw();
    mount(el, d.files_truncated ? notice("warn", "Truncated:", "this run holds more files than the listing limit.") : null, host);
  }

  /** Wrap a redraw so the search box inside `host` keeps focus and caret while typing. */
  function keepFocus(host, draw) {
    return () => {
      const active = document.activeElement;
      const had = active && host.contains(active) && active.classList.contains("search");
      const pos = had ? active.selectionStart : null;
      draw();
      if (had) {
        const input = host.querySelector("input.search");
        input.focus();
        input.setSelectionRange(pos, pos);
      }
    };
  }

  function notFound(message) {
    setCrumbs({ text: "Runs", href: "/" }, { text: "Not found" });
    mount(app, h("div", { class: "head" }, h("div", {}, h("h1", { text: "Not found" }), h("div", { class: "sub", text: message }))),
      h("a", { class: "btn", href: "/", text: "← All runs" }));
  }

  function navigate(path) {
    history.pushState(null, "", path);
    route();
  }

  async function route() {
    const path = location.pathname;
    const tab = location.hash.replace(/^#/, "").split("/")[0] || "overview";
    try {
      if (path === "/") return await indexView();
      const m = /^\/runs\/([^/]+)\/$/.exec(path);
      if (m) return await runView(decodeURIComponent(m[1]), tab);
      notFound("This page does not exist.");
    } catch (e) {
      mount(app, notice("bad", "Could not load data:", e.message || String(e)),
        h("button", { class: "btn", type: "button", text: "Retry", onclick: () => { cache.clear(); route(); } }));
    }
  }

  window.addEventListener("popstate", route);
  window.addEventListener("hashchange", () => {
    if (!location.hash.startsWith("#diff/")) route();
  });
  route();
})();
