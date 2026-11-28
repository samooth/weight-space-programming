"""Render tutorial/glosario.md into a responsive, offline bilingual HTML page.

The Markdown file is the single source of truth. This script has no external
dependencies and writes tutorial/glosario.html next to it.

Usage:
    python tutorial/render_glosario.py
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "glosario.md"
OUTPUT = HERE / "glosario.html"

SECTION_RE = re.compile(r"^##\s+(es|en)\s+·\s+(basico|intermedio|intro|intermediate)\s*$", re.I)
TERM_RE = re.compile(r"^###\s+(.+?)\s*$")
FIELD_RE = re.compile(r"^-\s+([^:]+):\s*(.*)$")

FIELD_ALIASES = {
    "corto": "short",
    "explicacion": "explanation",
    "ejemplo": "example",
    "en_wsp": "in_wsp",
}

LEVEL_FOR_LANG = {
    "es": {"basico": "Básico", "intermedio": "Intermedio"},
    "en": {"intro": "Intro", "intermediate": "Intermediate"},
}


def parse_glossary(text: str) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    data: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"es": {}, "en": {}}
    current_lang = None
    current_level = None
    current_term = None

    def flush() -> None:
        nonlocal current_term
        if current_term and current_lang and current_level:
            data[current_lang].setdefault(current_level, []).append(current_term)
        current_term = None

    for raw in text.splitlines():
        section = SECTION_RE.match(raw)
        if section:
            flush()
            current_lang = section.group(1).lower()
            raw_level = section.group(2).lower()
            current_level = raw_level if raw_level in ("basico", "intermedio") else (
                "intro" if raw_level == "intro" else "intermediate"
            )
            data[current_lang].setdefault(current_level, [])
            continue
        term = TERM_RE.match(raw)
        if term:
            flush()
            current_term = {"term": term.group(1).strip(), "fields": {}}
            continue
        if current_term is not None:
            field = FIELD_RE.match(raw)
            if field:
                key = unicodedata.normalize("NFKD", field.group(1).strip().lower())
                key = "".join(char for char in key if not unicodedata.combining(char))
                key = key.replace(" ", "_")
                key = FIELD_ALIASES.get(key, key)
                current_term["fields"][key] = field.group(2).strip()
    flush()
    return data


def build_html(data: Dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    labels = json.dumps(LEVEL_FOR_LANG, ensure_ascii=False)
    return TEMPLATE.replace("__WSP_GLOSSARY_DATA__", payload).replace("__WSP_LEVEL_LABELS__", labels)


TEMPLATE = r"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; img-src data:;">
<title>WSP Glosario / Glossary</title>
<style>
  :root{
    color-scheme:light;
    --ink:#18232c; --muted:#60707c; --faint:#8b969f;
    --line:#dce3e8; --paper:#f4f7f8; --panel:#fff;
    --accent:#0f766e; --accent-soft:#d9f0ec; --warm:#a35410;
    --shadow:0 8px 24px rgba(24,35,44,.06); --radius:12px;
    --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    --sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;
  }
  *{box-sizing:border-box}
  [hidden]{display:none!important}
  html{scroll-behavior:smooth}
  body{margin:0;font-family:var(--sans);color:var(--ink);line-height:1.55;
    background:radial-gradient(900px 420px at 8% -8%,#e3f3ef 0%,rgba(227,243,239,0) 55%),var(--paper)}
  button,input{font:inherit}
  button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
  header{position:sticky;top:0;z-index:20;border-bottom:1px solid rgba(198,208,216,.8);
    background:rgba(250,252,252,.92);backdrop-filter:blur(10px);padding:14px 18px}
  .head-inner{max-width:1180px;margin:0 auto;display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}
  .brand{display:flex;align-items:center;gap:10px;font-weight:750}
  .mark{width:34px;height:34px;border-radius:9px;display:grid;place-items:center;color:#fff;
    font-size:.75rem;letter-spacing:.04em;background:linear-gradient(135deg,#0f766e,#264f6b)}
  .brand small{display:block;color:var(--muted);font-weight:500;font-size:.72rem}
  .controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  .segmented{display:inline-flex;border:1px solid var(--line);border-radius:999px;background:#fff;padding:3px}
  .segmented button{border:0;background:transparent;color:var(--muted);padding:6px 12px;border-radius:999px;
    font-size:.78rem;cursor:pointer}
  .segmented button[aria-pressed="true"]{background:var(--accent);color:#fff}
  input[type=search]{border:1px solid var(--line);border-radius:999px;padding:8px 12px;min-width:190px;
    background:#fff;color:var(--ink);font-size:.8rem}
  main{max-width:1180px;margin:0 auto;padding:22px 18px 60px}
  .intro{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:18px 20px;
    box-shadow:var(--shadow);margin-bottom:18px}
  .intro h1{font-size:1.25rem;margin:0 0 6px}
  .intro p{margin:0;color:var(--muted);font-size:.85rem}
  .meta-line{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
  .chip{padding:4px 10px;border-radius:999px;background:var(--accent-soft);color:#0b4f49;font-size:.72rem}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}
  .term{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:16px;
    box-shadow:var(--shadow);display:flex;flex-direction:column;gap:8px}
  .term h2{font-size:1rem;margin:0;overflow-wrap:anywhere}
  .short{font-weight:650;color:var(--accent);font-size:.86rem}
  .field{font-size:.8rem;color:var(--ink)}
  .field b{display:block;font-size:.65rem;text-transform:uppercase;letter-spacing:.04em;color:var(--faint);margin-bottom:2px}
  .field.mono span{font-family:var(--mono);font-size:.78rem}
  .term:empty{display:none}
  .empty{padding:30px;text-align:center;color:var(--muted)}
  footer{max-width:1180px;margin:0 auto;padding:0 18px 40px;color:var(--faint);font-size:.72rem}
  .segmented button{min-height:38px}
  .term h2{font-size:1.05rem;overflow-wrap:anywhere}
  .term .field span{overflow-wrap:anywhere}

  @media(max-width:640px){
    header{padding:12px 14px}
    .head-inner{align-items:flex-start;gap:10px}
    .brand{font-size:.95rem}
    .controls{width:100%;gap:8px}
    .segmented button{padding:7px 11px;font-size:.74rem}
    input[type=search]{flex:1 1 100%;min-height:42px}
    main{padding:16px 14px 40px}
    .grid{grid-template-columns:1fr;gap:12px}
    .intro{padding:14px;margin-bottom:14px}
    .intro h1{font-size:1.1rem}
    .term{padding:14px}
  }
  @media(max-width:360px){
    .segmented button{padding:6px 8px;font-size:.7rem}
  }
  @media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
  @media print{
    header{position:static} .controls{display:none} .term{box-shadow:none;break-inside:avoid}
  }
</style>
</head>
<body>
<header>
  <div class="head-inner">
    <div class="brand"><span class="mark" aria-hidden="true">WSP</span>
      <span>Glosario / Glossary<small id="subtitle">bilingual · two levels</small></span></div>
    <div class="controls">
      <div class="segmented" role="group" aria-label="Language / Idioma">
        <button type="button" id="lang-es" aria-pressed="true">ES</button>
        <button type="button" id="lang-en" aria-pressed="false">EN</button>
      </div>
      <div class="segmented" role="group" aria-label="Level / Nivel" id="level-controls"></div>
      <input type="search" id="search" aria-label="Buscar / Search" placeholder="Buscar término…">
    </div>
  </div>
</header>

<main>
  <section class="intro" aria-live="polite">
    <h1 id="intro-title"></h1>
    <p id="intro-text"></p>
    <div class="meta-line"><span class="chip" id="count"></span><span class="chip" id="level-chip"></span></div>
  </section>
  <div id="cards" class="grid"></div>
  <div id="empty" class="empty" hidden></div>
  <noscript>
    <div class="card" style="margin-top:14px">
      <h2>Vista sin JavaScript</h2>
      <p>Este glosario necesita JavaScript para mostrar los términos y cambiar entre idiomas y niveles.
      Mientras tanto puedes leer la fuente completa en <a href="glosario.md">glosario.md</a>.</p>
    </div>
  </noscript>
</main>
<footer>Generated locally from <code>tutorial/glosario.md</code>. Offline, no network requests.</footer>

<script id="wsp-glossary" type="application/json">__WSP_GLOSSARY_DATA__</script>
<script>
(function(){
  "use strict";
  var DATA = JSON.parse(document.getElementById("wsp-glossary").textContent);
  var LABELS = __WSP_LEVEL_LABELS__;
  var DEFAULT_LEVEL = {es:"basico", en:"intro"};
  var STATE = {lang:"es", level:"basico", query:""};

  var I18N = {
    es:{
      subtitle:"bilingüe · dos niveles",
      introTitle:"Glosario de Weight-Space Programming",
      introText:"Empieza por el nivel básico si nunca has trabajado con modelos. Pasa al nivel intermedio cuando quieras entender cómo se mide y se intervene un modelo.",
      search:"Buscar término…", empty:"No hay términos que coincidan con la búsqueda.",
      terms:"términos", fields:{short:"En corto",explicacion:"Explicación",ejemplo:"Ejemplo",en_wsp:"En WSP"}
    },
    en:{
      subtitle:"bilingual · two levels",
      introTitle:"Weight-Space Programming glossary",
      introText:"Start with the intro level if you are new to models. Move to intermediate when you want to understand how a model is measured and intervened on.",
      search:"Search terms…", empty:"No terms match your search.",
      terms:"terms", fields:{short:"In short",explanation:"Explanation",example:"Example",in_wsp:"In WSP"}
    }
  };

  function $(id){ return document.getElementById(id); }
  function el(tag, cls, text){
    var node=document.createElement(tag);
    if(cls) node.className=cls;
    if(text!==undefined && text!==null) node.textContent=String(text);
    return node;
  }
  function clear(node){ while(node.firstChild) node.removeChild(node.firstChild); }

  function levelKey(raw){
    if(raw==="basico"||raw==="intermedio") return raw;
    return raw==="intro"?"intro":"intermediate";
  }

  function setLang(lang){
    STATE.lang=lang;
    STATE.level=DEFAULT_LEVEL[lang];
    STATE.query="";
    $("search").value="";
    document.documentElement.lang=lang;
    renderLevelControls();
    render();
  }

  function renderLevelControls(){
    var host=$("level-controls");
    clear(host);
    var keys=Object.keys(LABELS[STATE.lang]);
    keys.forEach(function(key){
      var btn=el("button",null,LABELS[STATE.lang][key]);
      btn.type="button";
      btn.setAttribute("aria-pressed",STATE.level===key?"true":"false");
      btn.addEventListener("click",function(){ STATE.level=key; renderLevelControls(); render(); });
      host.appendChild(btn);
    });
  }

  function render(){
    var t=I18N[STATE.lang];
    var items=(DATA[STATE.lang] && DATA[STATE.lang][STATE.level]) || [];
    var query=STATE.query.trim().toLowerCase();
    var shown=items.filter(function(item){
      if(!query) return true;
      return (item.term+" "+JSON.stringify(item.fields)).toLowerCase().indexOf(query)>=0;
    });
    $("subtitle").textContent=t.subtitle;
    $("intro-title").textContent=t.introTitle;
    $("intro-text").textContent=t.introText;
    $("search").placeholder=t.search;
    $("count").textContent=shown.length+" / "+items.length+" "+t.terms;
    $("level-chip").textContent=LABELS[STATE.lang][STATE.level];
    $("lang-es").setAttribute("aria-pressed",STATE.lang==="es"?"true":"false");
    $("lang-en").setAttribute("aria-pressed",STATE.lang==="en"?"true":"false");

    var host=$("cards");
    clear(host);
    shown.forEach(function(item){
      var card=el("article","term");
      card.appendChild(el("h2",null,item.term));
      var f=item.fields||{};
      var shortText=f.short||"";
      if(shortText) card.appendChild(el("div","short",shortText));

      [["explanation","explicacion"],["example","ejemplo"],["in_wsp","en_wsp"]].forEach(function(pair){
        var key=pair[0];
        var label=t.fields[STATE.lang==="es"?pair[1]:pair[0]];
        var value=f[key];
        if(!value) return;
        var box=el("div","field");
        if(value.indexOf("wsp ")>=0||value.indexOf("--")>=0) box.className="field mono";
        box.appendChild(el("b",null,label));
        box.appendChild(el("span",null,value));
        card.appendChild(box);
      });
      host.appendChild(card);
    });
    $("empty").hidden=shown.length>0;
    if(!shown.length) $("empty").textContent=t.empty;
  }

  $("lang-es").addEventListener("click",function(){ setLang("es"); });
  $("lang-en").addEventListener("click",function(){ setLang("en"); });
  $("search").addEventListener("input",function(e){ STATE.query=e.target.value; render(); });
  setLang("es");
})();
</script>
</body>
</html>
"""


def main() -> int:
    text = SOURCE.read_text(encoding="utf-8")
    data = parse_glossary(text)
    for lang, levels in data.items():
        for level, items in levels.items():
            if not items:
                raise SystemExit(f"no terms parsed for {lang}/{level}")
    OUTPUT.write_text(build_html(data), encoding="utf-8")
    counts = {lang: {level: len(items) for level, items in levels.items()} for lang, levels in data.items()}
    print(f"wrote {OUTPUT} ({counts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
