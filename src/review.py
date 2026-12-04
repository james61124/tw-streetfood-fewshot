"""Build a local HTML page for fast manual image review (keyboard driven).

Usage:
    python src/review.py --all                       # every image in data/clean
    python src/review.py jipai yansuji               # some classes
    python src/review.py --all --new                 # only images not in labels/screen_*.csv yet
    python src/review.py --split test --split val    # after make_splits.py (reads splits/manifest.csv)
    open review/review_<name>.html                   # opens in the browser

Keys:  Y / 1 = 可用   N / 2 = 不可用   U / 3 = 待查   → / J next   ← / K prev   Backspace = clear
Labels are kept in the browser (localStorage) and exported with the "匯出 CSV" button to
review/labels_<annotator>_<name>.csv  (columns: path,label,decision,annotator,time).
After screening, merge it into labels/ (keyed by pHash, survives re-crawls):
    python src/review.py --merge review/labels_James_all_new.csv
"""
import argparse
import csv
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def class_hints():
    """Pull the per-class ✅/❌ rows out of LABELING.md so the page shows the same rules."""
    classes = yaml.safe_load(open(ROOT / "classes.yaml", encoding="utf-8"))
    zh2key = {c["zh"]: k for role in ("known", "unknown_A", "unknown_B") for k, c in (classes.get(role) or {}).items()}
    hints = {}
    for line in open(ROOT / "LABELING.md", encoding="utf-8"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0] in zh2key:
            hints[zh2key[cells[0]]] = {"zh": cells[0], "ok": re.sub(r"\*\*", "", cells[1]), "no": cells[2]}
    for k, c in ((k, c) for role in ("known", "unknown_A", "unknown_B") for k, c in (classes.get(role) or {}).items()):
        hints.setdefault(k, {"zh": c["zh"], "ok": "", "no": ""})
    return hints


def merge(export_csv):
    """Fold an exported review CSV into labels/screen_<annotator>.csv, keyed by (label, phash)."""
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    meta = {r["path"]: r for r in csv.DictReader(open(ROOT / cfg["data_root"] / "clean" / "clean_meta.csv", encoding="utf-8"))}
    new = [r for r in csv.DictReader(open(export_csv, encoding="utf-8")) if r["decision"] in ("ok", "no") and r["path"] in meta]
    if not new:
        print("nothing to merge"); return
    who = new[0]["annotator"] or "anon"
    dst = ROOT / "labels" / f"screen_{who}.csv"
    dst.parent.mkdir(exist_ok=True)
    rows = {(r["label"], r["phash"]): r for r in csv.DictReader(open(dst, encoding="utf-8"))} if dst.exists() else {}
    for r in new:
        m = meta[r["path"]]
        rows[(m["label"], m["phash"])] = {"label": m["label"], "phash": m["phash"], "decision": r["decision"],
                                          "annotator": who, "image_url": m["image_url"]}
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["label", "phash", "decision", "annotator", "image_url"])
        w.writeheader(); w.writerows(rows.values())
    print(f"merged {len(new)} -> {dst.relative_to(ROOT)} ({len(rows)} total); re-run src/dedup.py to apply")


def collect(a):
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    data = ROOT / cfg["data_root"]
    if a.split:
        rows = list(csv.DictReader(open(ROOT / cfg["splits_dir"] / "manifest.csv", encoding="utf-8")))
        rows = [r for r in rows if r["split"] in a.split]
    else:
        rows = list(csv.DictReader(open(data / "clean" / "clean_meta.csv", encoding="utf-8")))
        if not a.all:
            rows = [r for r in rows if r["label"] in a.classes]
        if a.new:
            rows = [r for r in rows if not r.get("screen")]
    return [{"path": r["path"], "label": r["label"], "split": r.get("split", "")} for r in rows], data


PAGE = r"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Image Review</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1b;--quiet:#6b6b66;--line:#ddd;--ok:#1f8a4c;--no:#c0392b;--ask:#b7791f;--acc:#2f5fd0}
@media (prefers-color-scheme:dark){:root{--bg:#1b1b1a;--card:#262624;--ink:#eee;--quiet:#a3a39d;--line:#3a3a37}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,"PingFang TC","Noto Sans TC",sans-serif}
header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--card);position:sticky;top:0;z-index:2}
header b{font-size:16px}.sp{flex:1}
input,select,button{font:inherit;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:4px 8px}
button{cursor:pointer}button.pri{background:var(--acc);border-color:var(--acc);color:#fff}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;width:220px}.bar i{display:block;height:100%;background:var(--acc)}
main{display:grid;grid-template-columns:1fr 340px;gap:16px;padding:16px;max-width:1400px;margin:auto}
@media (max-width:900px){main{grid-template-columns:1fr}}
.stage{background:var(--card);border:1px solid var(--line);border-radius:10px;display:flex;flex-direction:column;align-items:center;padding:12px;min-height:60vh}
.stage img{max-width:100%;max-height:70vh;object-fit:contain;border-radius:6px}
.meta{width:100%;display:flex;justify-content:space-between;color:var(--quiet);font-size:13px;margin-bottom:8px}
.cls{font-size:22px;font-weight:700;color:var(--ink)}
.state{font-weight:700;padding:2px 10px;border-radius:12px;color:#fff}
.s-ok{background:var(--ok)}.s-no{background:var(--no)}.s-ask{background:var(--ask)}.s-none{background:var(--quiet)}
.keys{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap;justify-content:center}
.keys button{min-width:110px}.k-ok{border-color:var(--ok)!important}.k-no{border-color:var(--no)!important}.k-ask{border-color:var(--ask)!important}
aside{display:flex;flex-direction:column;gap:12px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
.panel h3{margin:0 0 6px;font-size:14px}.panel p{margin:4px 0;font-size:13px}
.ok{color:var(--ok)}.no{color:var(--no)}
.strip{display:grid;grid-template-columns:repeat(6,1fr);gap:4px}
.strip div{aspect-ratio:1;background-size:cover;background-position:center;border-radius:4px;border:3px solid transparent;cursor:pointer}
.strip .cur{outline:2px solid var(--acc)}.strip .d-ok{border-color:var(--ok)}.strip .d-no{border-color:var(--no)}.strip .d-ask{border-color:var(--ask)}
kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;font-size:12px}
table{font-size:13px;border-collapse:collapse;width:100%}td{padding:2px 4px}
</style></head><body>
<header>
  <b>圖片審查 · __NAME__</b>
  <label>標註者 <input id="who" placeholder="例如 hc122" size="8"></label>
  <label>只看 <select id="filter"><option value="all">全部</option><option value="none">未標</option><option value="ask">待查</option><option value="no">不可用</option><option value="ok">可用</option></select></label>
  <label>類別 <select id="cls"><option value="all">全部</option></select></label>
  <span class="sp"></span>
  <span id="count"></span><div class="bar"><i id="prog"></i></div>
  <button class="pri" id="export">匯出 CSV</button>
</header>
<main>
  <section class="stage">
    <div class="meta"><span class="cls" id="clsname"></span><span id="pos"></span><span class="state" id="state"></span></div>
    <img id="img" alt="">
    <div class="meta" style="margin-top:6px"><span id="path"></span></div>
    <div class="keys">
      <button class="k-ok" data-d="ok"><kbd>Y</kbd> 可用</button>
      <button class="k-no" data-d="no"><kbd>N</kbd> 不可用</button>
      <button class="k-ask" data-d="ask"><kbd>U</kbd> 待查</button>
      <button data-d=""><kbd>⌫</kbd> 清除</button>
    </div>
  </section>
  <aside>
    <div class="panel"><h3 id="hinttitle">本類規則</h3><p class="ok" id="hintok"></p><p class="no" id="hintno"></p>
      <p style="color:var(--quiet)">通用 ❌：錯的食物、混了其他類、不是實拍、大字蓋住、拼貼、食物太小、看不出成品、太糊太暗、猶豫超過 3 秒</p></div>
    <div class="panel"><h3>快捷鍵</h3><table>
      <tr><td><kbd>Y</kbd> <kbd>1</kbd></td><td>可用，跳下一張</td></tr>
      <tr><td><kbd>N</kbd> <kbd>2</kbd></td><td>不可用，跳下一張</td></tr>
      <tr><td><kbd>U</kbd> <kbd>3</kbd></td><td>待查（交給 AI 複查）</td></tr>
      <tr><td><kbd>→</kbd> <kbd>J</kbd> / <kbd>←</kbd> <kbd>K</kbd></td><td>下一張 / 上一張</td></tr>
      <tr><td><kbd>⌫</kbd></td><td>清除這張的標記</td></tr></table></div>
    <div class="panel"><h3>附近</h3><div class="strip" id="strip"></div></div>
    <div class="panel"><h3>統計</h3><table id="stats"></table></div>
  </aside>
</main>
<script>
const ITEMS = __ITEMS__, HINTS = __HINTS__, NAME = "__NAME__", PREFIX = "__PREFIX__";
const KEY = "review:" + NAME;
let store = {}; try { store = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(store)); } catch (e) {} };
const $ = id => document.getElementById(id);
try { $("who").value = localStorage.getItem("review:who") || ""; } catch (e) {}
$("who").onchange = () => { try { localStorage.setItem("review:who", $("who").value.trim()); } catch (e) {} };
const LABEL = {ok: "可用", no: "不可用", ask: "待查", "": "未標"};
[...new Set(ITEMS.map(x => x.label))].forEach(c => { const o = document.createElement("option"); o.value = c; o.textContent = (HINTS[c] || {}).zh || c; $("cls").appendChild(o); });
let view = [], i = 0;
function rebuild(keepPath) {
  const f = $("filter").value, c = $("cls").value;
  view = ITEMS.filter(x => (c === "all" || x.label === c) && (f === "all" || (store[x.path] || "none") === f));
  i = keepPath ? Math.max(0, view.findIndex(x => x.path === keepPath)) : 0;
  render();
}
function render() {
  const done = ITEMS.filter(x => store[x.path]).length;
  $("count").textContent = `${done} / ${ITEMS.length} 已標`;
  $("prog").style.width = (100 * done / ITEMS.length) + "%";
  if (!view.length) { $("img").removeAttribute("src"); $("clsname").textContent = "沒有符合的圖"; $("pos").textContent = ""; $("state").textContent = ""; $("strip").innerHTML = ""; stats(); return; }
  i = Math.min(Math.max(i, 0), view.length - 1);
  const x = view[i], d = store[x.path] || "", h = HINTS[x.label] || {};
  $("img").src = PREFIX + x.path;
  $("clsname").textContent = (h.zh || x.label) + (x.split ? ` · ${x.split}` : "");
  $("pos").textContent = `${i + 1} / ${view.length}`;
  $("state").textContent = LABEL[d]; $("state").className = "state s-" + (d || "none");
  $("path").textContent = x.path;
  $("hinttitle").textContent = `本類規則：${h.zh || x.label}`;
  $("hintok").textContent = h.ok ? "✅ " + h.ok : ""; $("hintno").textContent = h.no ? "❌ " + h.no : "";
  const s = Math.max(0, i - 5), strip = view.slice(s, s + 12);
  $("strip").innerHTML = "";
  strip.forEach((y, j) => { const el = document.createElement("div"); el.style.backgroundImage = `url("${PREFIX + y.path}")`;
    el.className = (s + j === i ? "cur " : "") + (store[y.path] ? "d-" + store[y.path] : ""); el.onclick = () => { i = s + j; render(); }; $("strip").appendChild(el); });
  [view[i + 1], view[i + 2]].forEach(y => { if (y) new Image().src = PREFIX + y.path; });
  stats();
}
function stats() {
  const rows = {}; ITEMS.forEach(x => { const r = rows[x.label] = rows[x.label] || {ok: 0, no: 0, ask: 0, n: 0}; r.n++; if (store[x.path]) r[store[x.path]]++; });
  $("stats").innerHTML = "<tr><td></td><td class=ok>可用</td><td class=no>不可</td><td style='color:var(--ask)'>待查</td><td>總數</td></tr>" +
    Object.entries(rows).map(([k, r]) => `<tr><td>${(HINTS[k] || {}).zh || k}</td><td>${r.ok}</td><td>${r.no}</td><td>${r.ask}</td><td>${r.n}</td></tr>`).join("");
}
function mark(d) {
  if (!view.length) return;
  const p = view[i].path; if (d) store[p] = d; else delete store[p]; save();
  if (d) i++; render();
}
document.querySelectorAll(".keys button").forEach(b => b.onclick = () => mark(b.dataset.d));
$("filter").onchange = () => rebuild(); $("cls").onchange = () => rebuild();
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.metaKey || e.ctrlKey) return;
  const k = e.key.toLowerCase();
  if (k === "y" || k === "1") mark("ok"); else if (k === "n" || k === "2") mark("no"); else if (k === "u" || k === "3") mark("ask");
  else if (k === "backspace") { e.preventDefault(); mark(""); }
  else if (k === "arrowright" || k === "j") { i++; render(); } else if (k === "arrowleft" || k === "k") { i--; render(); }
});
$("export").onclick = () => {
  const who = $("who").value.trim(); if (!who) { $("who").focus(); $("who").placeholder = "先填標註者"; return; }
  const t = new Date().toISOString(), esc = s => `"${String(s).replace(/"/g, '""')}"`;
  const lines = ["path,label,decision,annotator,time"].concat(ITEMS.filter(x => store[x.path]).map(x => [x.path, x.label, store[x.path], who, t].map(esc).join(",")));
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], {type: "text/csv"}));
  a.download = `labels_${who}_${NAME}.csv`; a.click();
};
rebuild();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("classes", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--split", action="append", help="test / val / train (needs splits/manifest.csv)")
    ap.add_argument("--new", action="store_true", help="only images not yet screened (labels/screen_*.csv)")
    ap.add_argument("--name", help="page name (default: derived from arguments)")
    ap.add_argument("--merge", metavar="CSV", help="fold an exported CSV into labels/ and exit")
    a = ap.parse_args()
    if a.merge:
        return merge(a.merge)
    if not (a.all or a.classes or a.split):
        ap.error("give class keys, --all, or --split")
    items, data = collect(a)
    name = a.name or ("_".join(a.split) if a.split else "all" if a.all else "_".join(a.classes)) + ("_new" if a.new else "")
    out_dir = ROOT / "review"
    out_dir.mkdir(exist_ok=True)
    prefix = (Path("..") / data.relative_to(ROOT)).as_posix()
    html = (PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
                .replace("__HINTS__", json.dumps(class_hints(), ensure_ascii=False))
                .replace("__NAME__", name).replace("__PREFIX__", str(prefix) + "/"))
    out = out_dir / f"review_{name}.html"
    out.write_text(html, encoding="utf-8")
    print(f"{len(items)} images -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
