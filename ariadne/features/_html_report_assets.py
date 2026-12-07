"""Static CSS and JavaScript inlined into the standalone HTML report (no external resources)."""
from __future__ import annotations

CSS = """
:root{--bg:#f7f7f5;--fg:#1d1d1f;--muted:#6b6b70;--card:#fff;--line:#e2e2e0;--accent:#3b5bdb;
--ok:#2b8a3e;--okbg:#e6f4ea;--bad:#c92a2a;--badbg:#fdecec;--warn:#b35c00;--warnbg:#fff4e0;
--neutral:#495057;--neutralbg:#eef0f2;--add:#e6ffec;--del:#ffebe9;--hunk:#ddf4ff;
--kw:#8250df;--str:#0a7d32;--num:#0550ae;--com:#6e7781;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#141417;--fg:#e6e6e9;--muted:#9a9aa2;--card:#1d1d22;--line:#2e2e35;
--accent:#8ea2ff;--ok:#69db7c;--okbg:#17301d;--bad:#ff8787;--badbg:#3a1c1c;--warn:#ffc078;--warnbg:#3a2a14;
--neutral:#ced4da;--neutralbg:#2a2d31;--add:#12301c;--del:#3d1b1b;--hunk:#16304a;
--kw:#d2a8ff;--str:#7ee787;--num:#79c0ff;--com:#8b949e}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
header{padding:28px 32px 12px}header h1{margin:0 0 4px;font-size:22px}
.meta{color:var(--muted);font-size:13px}.meta span{margin-right:14px}
nav{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:8px 32px}
nav a{color:var(--accent);text-decoration:none;margin-right:16px;font-size:13px}
main{padding:8px 32px 48px;max-width:1400px}
section{margin-top:28px}h2{font-size:17px;margin:0 0 10px}h3{font-size:14px;margin:14px 0 6px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card .k{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.card .v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}.card .s{color:var(--muted);font-size:12px}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.03em;background:var(--card)}
th.sortable{cursor:pointer;user-select:none}th.sortable:after{content:" \\2195";opacity:.4}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
code,pre,.mono{font-family:var(--mono);font-size:12.5px}
pre{margin:0;white-space:pre-wrap;word-break:break-word}
.badge{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:600;white-space:nowrap}
.b-ok{color:var(--ok);background:var(--okbg)}.b-bad{color:var(--bad);background:var(--badbg)}
.b-warn{color:var(--warn);background:var(--warnbg)}.b-neutral{color:var(--neutral);background:var(--neutralbg)}
.tag{display:inline-block;margin:0 4px 2px 0;padding:0 6px;border:1px solid var(--line);border-radius:4px;font-size:11px;color:var(--muted)}
.filters{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:10px}
.filters select,.filters input{font:inherit;padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
.filters .count{color:var(--muted);font-size:13px}
button{font:inherit;font-size:12px;padding:4px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
details{background:var(--card);border:1px solid var(--line);border-radius:8px;margin:6px 0}
details>summary{cursor:pointer;padding:6px 10px;font-family:var(--mono);font-size:13px}
details .body{padding:0 10px 10px}
.diff{border-top:1px solid var(--line);overflow-x:auto}
.diff .l{display:block;padding:0 10px;white-space:pre;font-family:var(--mono);font-size:12.5px;min-height:1.4em}
.diff .add{background:var(--add)}.diff .del{background:var(--del)}.diff .hunk{background:var(--hunk);color:var(--muted)}
.diff .meta{color:var(--muted)}
.tk-kw{color:var(--kw);font-weight:600}.tk-str{color:var(--str)}.tk-num{color:var(--num)}.tk-com{color:var(--com);font-style:italic}
.scroll{overflow-x:auto}td.snip{min-width:26ch;max-width:60ch}td.reason{min-width:30ch;max-width:52ch;font-size:13px}
.plus{color:var(--ok)}.minus{color:var(--bad)}.muted{color:var(--muted)}
.empty{color:var(--muted);font-style:italic;padding:8px 0}
ul.plain{margin:4px 0;padding-left:18px}
.hidden{display:none}
"""

JS = """
(function(){
  function $(s,r){return (r||document).querySelector(s)}
  function $$(s,r){return Array.prototype.slice.call((r||document).querySelectorAll(s))}
  var table=$('#sites-table');
  if(table){
    var ctl={risk:$('#f-risk'),status:$('#f-status'),tag:$('#f-tag'),q:$('#f-q')};
    var count=$('#f-count');
    function apply(){
      var risk=ctl.risk.value,status=ctl.status.value,tag=ctl.tag.value,q=ctl.q.value.toLowerCase();
      var shown=0;
      $$('tbody tr',table).forEach(function(tr){
        var ok=(!risk||tr.dataset.risk===risk)&&(!status||tr.dataset.status===status)
          &&(!tag||(' '+tr.dataset.tags+' ').indexOf(' '+tag+' ')>=0)
          &&(!q||tr.dataset.text.indexOf(q)>=0);
        tr.classList.toggle('hidden',!ok); if(ok){shown++}
      });
      count.textContent=shown+' of '+$$('tbody tr',table).length+' sites';
    }
    Object.keys(ctl).forEach(function(k){ctl[k].addEventListener('input',apply)});
    $('#f-reset').addEventListener('click',function(){Object.keys(ctl).forEach(function(k){ctl[k].value=''});apply()});
    apply();
  }
  $$('th.sortable').forEach(function(th){
    th.addEventListener('click',function(){
      var tb=th.closest('table').tBodies[0],idx=th.cellIndex,asc=th.dataset.dir!=='asc';
      th.dataset.dir=asc?'asc':'desc';
      var rows=Array.prototype.slice.call(tb.rows);
      rows.sort(function(a,b){
        var x=a.cells[idx].dataset.sort||a.cells[idx].textContent,y=b.cells[idx].dataset.sort||b.cells[idx].textContent;
        var nx=parseFloat(x),ny=parseFloat(y);
        var c=(!isNaN(nx)&&!isNaN(ny))?nx-ny:x.localeCompare(y);
        return asc?c:-c;
      });
      rows.forEach(function(r){tb.appendChild(r)});
    });
  });
  function toggleAll(sel,open){$$(sel).forEach(function(d){d.open=open})}
  var ex=$('#diff-expand'),co=$('#diff-collapse');
  if(ex){ex.addEventListener('click',function(){toggleAll('#diff details',true)})}
  if(co){co.addEventListener('click',function(){toggleAll('#diff details',false)})}
})();
"""
