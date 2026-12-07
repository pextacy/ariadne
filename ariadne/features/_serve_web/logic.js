/* Ariadne run browser: pure data logic (no DOM). Loaded by the page and by the Node tests. */
"use strict";

const Logic = (() => {
  const isNum = (v) => typeof v === "number" && Number.isFinite(v);
  const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
  const arr = (v) => (Array.isArray(v) ? v : []);
  const obj = (v) => (isObj(v) ? v : {});
  const str = (v) => (typeof v === "string" ? v : v === null || v === undefined ? "" : String(v));

  function fmtInt(v) {
    return isNum(v) ? Math.round(v).toLocaleString("en-US") : "–";
  }

  function fmtPct(v, digits = 1) {
    return isNum(v) ? `${(v * 100).toFixed(digits).replace(/\.0+$/, "")}%` : "–";
  }

  function fmtDuration(seconds) {
    if (!isNum(seconds)) return "–";
    if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
    if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)} s`;
    const m = Math.floor(seconds / 60);
    const s = Math.round(seconds % 60);
    if (m < 60) return s ? `${m}m ${s}s` : `${m}m`;
    const h = Math.floor(m / 60);
    return `${h}h ${m % 60}m`;
  }

  function fmtBytes(n) {
    if (!isNum(n)) return "–";
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  }

  function fmtDate(iso) {
    const s = str(iso);
    if (!s) return "–";
    return s.replace("T", " ").replace(/(\.\d+)?(Z|[+-]\d\d:?\d\d)?$/, "").slice(0, 16);
  }

  function runKind(dryRun) {
    return dryRun === true ? "plan" : dryRun === false ? "migrate" : "–";
  }

  function countBy(items, key) {
    const out = {};
    for (const item of arr(items)) {
      const k = str(typeof key === "function" ? key(item) : obj(item)[key]) || "unknown";
      out[k] = (out[k] || 0) + 1;
    }
    return out;
  }

  function compare(a, b) {
    const na = a === null || a === undefined || a === "";
    const nb = b === null || b === undefined || b === "";
    if (na || nb) return na === nb ? 0 : na ? 1 : -1; // blanks always last
    if (isNum(a) && isNum(b)) return a - b;
    return str(a).localeCompare(str(b), "en", { numeric: true });
  }

  function sortBy(items, key, dir = "asc") {
    const sign = dir === "desc" ? -1 : 1;
    const get = typeof key === "function" ? key : (r) => obj(r)[key];
    return arr(items)
      .map((r, i) => [r, i])
      .sort(([a, i], [b, j]) => {
        const va = get(a), vb = get(b);
        const blank = (v) => v === null || v === undefined || v === "";
        if (blank(va) || blank(vb)) return compare(va, vb) || i - j;
        return sign * compare(va, vb) || i - j;
      })
      .map(([r]) => r);
  }

  function matches(query, ...fields) {
    const q = str(query).trim().toLowerCase();
    if (!q) return true;
    const hay = fields.map(str).join(" ").toLowerCase();
    return q.split(/\s+/).every((term) => hay.includes(term));
  }

  function mean(values) {
    const nums = arr(values).filter(isNum);
    return nums.length ? nums.reduce((a, b) => a + b, 0) / nums.length : null;
  }

  function normalizeBatch(b) {
    if (!isObj(b)) return null;
    const tr = obj(b.test_result);
    const edits = arr(b.edits).filter(isObj).map((e) => ({
      path: typeof e.path === "string" ? e.path : "",
      start_line: isNum(e.start_line) ? e.start_line : null,
      end_line: isNum(e.end_line) ? e.end_line : null,
      old_text: str(e.old_text),
      new_text: str(e.new_text),
      rationale: str(e.rationale),
    }));
    return {
      id: str(b.id),
      risk: str(b.risk),
      status: str(b.status) || "pending",
      site_ids: arr(b.site_ids).map(str),
      edits,
      // Files the batch edits; for a batch without edits, the files its sites live in.
      paths: [...new Set((edits.length ? edits.map((e) => e.path) : arr(b.site_ids).map((id) => str(id).split("::")[0])).filter(Boolean))].sort(),
      gate: str(tr.gate),
      tests: str(tr.summary),
      duration_s: isNum(tr.duration_s) ? tr.duration_s : null,
      failed_ids: arr(tr.failed_ids).map(str),
      new_failures: arr(tr.new_failures).map(str),
      test_error: str(tr.error),
      notes: str(b.notes),
    };
  }

  function normalizeSite(s) {
    if (!isObj(s)) return null;
    const facts = obj(s.facts);
    return {
      id: str(s.id),
      path: str(s.path),
      line: isNum(s.line) ? s.line : null,
      risk: str(s.risk),
      risk_score: isNum(s.risk_score) ? s.risk_score : null,
      risk_source: str(s.risk_source),
      status: str(s.status) || "pending",
      skip_reason: str(s.skip_reason),
      tags: arr(s.tags).map(str),
      snippet: typeof s.snippet === "string" ? s.snippet : "",
      usage_kind: str(facts.usage_kind),
      confirmed_by: arr(s.confirmed_by).map(str),
    };
  }

  function batches(detail) {
    return arr(obj(obj(detail).plan).batches).map(normalizeBatch).filter(Boolean);
  }

  function sites(detail) {
    return arr(obj(detail).sites).map(normalizeSite).filter(Boolean);
  }

  /** Stage timings as [{stage, seconds, share}] in pipeline order. */
  function stageTimings(summary) {
    const t = obj(obj(summary).timings);
    const rows = Object.entries(t).filter(([, v]) => isNum(v)).map(([stage, seconds]) => ({ stage, seconds }));
    const total = rows.reduce((a, r) => a + r.seconds, 0);
    return rows.map((r) => ({ ...r, share: total > 0 ? r.seconds / total : 0 }));
  }

  /** Recall/precision rows from summary.eval merged with eval.json details. */
  function evalRows(summary, evalJson) {
    const fromSummary = obj(obj(summary).eval);
    const detail = obj(evalJson);
    const keys = [...new Set([...Object.keys(fromSummary), ...Object.keys(detail)])].filter(
      (k) => isObj(fromSummary[k]) || (isObj(detail[k]) && ("recall" in detail[k] || "precision" in detail[k]))
    );
    return keys.map((k) => {
      const d = { ...obj(detail[k]), ...obj(fromSummary[k]) };
      return {
        name: k, recall: isNum(d.recall) ? d.recall : null, precision: isNum(d.precision) ? d.precision : null,
        tp: isNum(d.tp) ? d.tp : null, fp: isNum(d.fp) ? d.fp : null, fn: isNum(d.fn) ? d.fn : null,
        missed: arr(d.missed), false_positives: arr(d.false_positives),
      };
    });
  }

  /** SIE capability usage rows: [{capability, calls, items, total_ms, mode, fallbacks}]. */
  function sieUsage(summary) {
    return Object.entries(obj(obj(summary).sie_usage)).filter(([, v]) => isObj(v)).map(([capability, u]) => ({
      capability,
      calls: isNum(u.calls) ? u.calls : null,
      items: isNum(u.items) ? u.items : null,
      total_ms: isNum(u.total_ms) ? u.total_ms : null,
      mode: str(u.mode),
      fallbacks: isNum(u.fallbacks) ? u.fallbacks : 0,
    }));
  }

  const HUNK = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$/;

  /**
   * Parse a unified diff into files and hunks with line numbers.
   * Hunk bodies are consumed by the counts in their @@ header, so a removed line starting
   * with "--" or an added one starting with "++" is content, not a file header.
   */
  function parseDiff(text) {
    const files = [];
    let file = null, hunk = null;
    let oldLeft = 0, newLeft = 0, oldNo = 0, newNo = 0, gitHeader = false;
    const newFile = (path) => {
      file = { path, added: 0, removed: 0, hunks: [], meta: [] };
      files.push(file);
      return file;
    };
    for (const line of str(text).split("\n")) {
      if (hunk && (oldLeft > 0 || newLeft > 0)) {
        if (line.startsWith("+")) {
          hunk.lines.push({ type: "add", text: line.slice(1), oldNo: null, newNo: newNo++ });
          file.added++; newLeft--;
        } else if (line.startsWith("-")) {
          hunk.lines.push({ type: "del", text: line.slice(1), oldNo: oldNo++, newNo: null });
          file.removed++; oldLeft--;
        } else if (line.startsWith("\\")) {
          hunk.lines.push({ type: "note", text: line, oldNo: null, newNo: null });
        } else {
          hunk.lines.push({ type: "ctx", text: line.slice(1), oldNo: oldNo++, newNo: newNo++ });
          oldLeft--; newLeft--;
        }
        continue;
      }
      if (line.startsWith("diff --git ")) {
        newFile(line.split(" b/").pop());
        gitHeader = true;
        hunk = null;
      } else if (line.startsWith("+++ ")) {
        const target = line.slice(4).split("\t")[0];
        if (!gitHeader && target !== "/dev/null") newFile(target.replace(/^b\//, ""));
        else if (!file) newFile(target);
        gitHeader = false;
      } else if (line.startsWith("--- ") || line.startsWith("index ") || /^(new|deleted) file mode/.test(line)) {
        if (file && gitHeader) file.meta.push(line);
      } else {
        const m = HUNK.exec(line);
        if (m && file) {
          oldNo = Number(m[1]); newNo = Number(m[3]);
          oldLeft = m[2] === undefined ? 1 : Number(m[2]);
          newLeft = m[4] === undefined ? 1 : Number(m[4]);
          hunk = { header: line, context: m[5].trim(), lines: [] };
          file.hunks.push(hunk);
        } else if (line.startsWith("\\") && hunk) {
          hunk.lines.push({ type: "note", text: line, oldNo: null, newNo: null });
        }
      }
    }
    const added = files.reduce((a, f) => a + f.added, 0);
    const removed = files.reduce((a, f) => a + f.removed, 0);
    return { files, n_files: files.length, added, removed };
  }

  function parseEvents(text) {
    const events = [];
    let bad = 0;
    str(text).split("\n").forEach((raw, i) => {
      if (!raw.trim()) return;
      try {
        const e = JSON.parse(raw);
        if (!isObj(e)) throw new Error("not an object");
        const { ts, event, ...data } = e;
        events.push({ line: i + 1, ts: isNum(ts) ? ts : null, event: str(event) || "(unnamed)", data });
      } catch {
        bad++;
      }
    });
    const t0 = events.find((e) => e.ts !== null)?.ts ?? null;
    for (const e of events) e.rel = t0 !== null && e.ts !== null ? e.ts - t0 : null;
    return { events, bad };
  }

  function eventCategory(name) {
    return str(name).split(".")[0] || "other";
  }

  /** "warn" for failures, rollbacks and fallbacks; "good" for kept/applied; else "". */
  function eventTone(name) {
    const n = str(name);
    if (/(fail|error|rolled_back|denied|blocked|reject|fallback)/.test(n)) return "warn";
    if (/(kept|applied|\.done$)/.test(n)) return "good";
    return "";
  }

  return {
    isNum, isObj, arr, obj, str,
    fmtInt, fmtPct, fmtDuration, fmtBytes, fmtDate, runKind,
    countBy, sortBy, matches, mean,
    normalizeBatch, normalizeSite, batches, sites, stageTimings, evalRows, sieUsage,
    parseDiff, parseEvents, eventCategory, eventTone,
  };
})();

if (typeof module !== "undefined" && module.exports) module.exports = Logic;
