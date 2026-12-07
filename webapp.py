#!/usr/bin/env python3
"""
webapp.py
=========
Interface web **simple** et **sans dépendance supplémentaire** pour le moteur
CBIR « forme & squelette ».

Elle réutilise exactement la même logique que le reste du projet :

    indexing.ShapeIndex.from_features_dir(...)   # charge l'index (A/B/C)
    indexing.vectorize_image(...)                # descripteurs d'une requête
    indexing.ShapeIndex.search(...)              # top-k selon la distance

Le serveur s'appuie uniquement sur la bibliothèque standard
(``http.server``). Aucun Flask/FastAPI/Streamlit à installer.

Lancement
---------
    .venv/bin/python webapp.py                # http://127.0.0.1:8000
    .venv/bin/python webapp.py --port 8080
    .venv/bin/python webapp.py --host 0.0.0.0 --port 8000   # accessible réseau

L'interface permet de :
    - choisir le vecteur de caractéristiques (A forme / B squelette / C fusion) ;
    - choisir la distance (Manhattan L1 / Euclidienne L2 / Cosinus) ;
    - choisir le nombre de résultats (k) ;
    - fournir une image requête : soit une image du dataset, soit un upload ;
    - afficher les vignettes classées, la distance, la catégorie, et le mAP
      attendu (leave-one-out) pour la configuration choisie.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from indexing import METRICS, VECTOR_NAMES, ShapeIndex, vectorize_image  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration / chargement unique au démarrage
# ---------------------------------------------------------------------------
DATASET = ROOT / "Formes"
FEATURES = ROOT / "results" / "features"
UPLOADS = ROOT / "results" / "web_uploads"
SUMMARY_CSV = ROOT / "results" / "retrieval" / "evaluation_summary.csv"
UPLOADS.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 Mo

VECTORS = (
    ("A", "A — forme / contour (15D)"),
    ("B", "B — squelette (8D)"),
    ("C", "C — fusion forme + squelette (23D)"),
)


def category_of(stem: str) -> str:
    """Catégorie = préfixe du nom de fichier (ex. 'bat-3' -> 'bat')."""
    return stem.rsplit("-", 1)[0] if "-" in stem else stem


def list_images() -> list[dict]:
    """Liste les images du dataset (nom, catégorie, URL de vignette)."""
    images = []
    for p in sorted(DATASET.iterdir(), key=lambda q: q.name.lower()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            images.append({
                "filename": p.name,
                "category": category_of(p.stem),
                "url": f"/dataset/{quote(p.name)}",
            })
    return images


def _num(x):
    """Convertit en float JSON-safe (NaN/inf -> None)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if (v == v and abs(v) != float("inf")) else None


def load_stats() -> dict:
    """Charge le mAP / P@K précalculés par evaluation.py (leave-one-out)."""
    out: dict = {}
    if not SUMMARY_CSV.is_file():
        return out
    with open(SUMMARY_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = f"{row.get('vecteur')}|{row.get('metrique')}"
            out[key] = {
                "mAP": _num(row.get("mAP")),
                "P1": _num(row.get("P@1")),
                "P10": _num(row.get("P@10")),
                "P20": _num(row.get("P@20")),
                "n": int(row["n_requetes"]) if row.get("n_requetes") else None,
            }
    return out


print("[webapp] Chargement de l'index ...", flush=True)
INDEX = ShapeIndex.from_features_dir(FEATURES)
IMAGES = list_images()
STATS = load_stats()
print(f"[webapp] {len(INDEX)} images indexées, {len(IMAGES)} fichiers dataset.", flush=True)


# ---------------------------------------------------------------------------
# Utilitaires HTTP
# ---------------------------------------------------------------------------
def safe_resolve(base: Path, name: str) -> Path | None:
    """Résout ``base/name`` en empêchant toute évasion de répertoire."""
    base = base.resolve()
    try:
        target = (base / name).resolve()
    except (OSError, ValueError):
        return None
    if target != base and base not in target.parents:
        return None
    return target if target.is_file() else None


def decode_data_url(payload: str) -> tuple[bytes, str]:
    """Décode une chaîne base64 (data-URL ou brute) en (octets, extension)."""
    mime = "image/jpeg"
    b64 = payload.strip()
    if b64.lower().startswith("data:") and "," in b64:
        header, b64 = b64.split(",", 1)
        mime = header[5:].split(";")[0] or "image/jpeg"
    raw = base64.b64decode(b64, validate=False)
    ext = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/bmp": ".bmp",
        "image/webp": ".webp",
        "image/tiff": ".tif",
    }.get(mime, ".jpg")
    return raw, ext


# ---------------------------------------------------------------------------
# Gestionnaire de requêtes
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "CBIR/1.0"

    # -- helpers d'envoi --------------------------------------------------
    def _send(self, body: bytes, status: int = 200,
              ctype: str = "application/octet-stream") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, status: int = 200) -> None:
        self._send(json.dumps(obj).encode("utf-8"), status,
                   "application/json; charset=utf-8")

    def _html(self, text: str) -> None:
        self._send(text.encode("utf-8"), 200, "text/html; charset=utf-8")

    def _file(self, path: Path) -> None:
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(path.read_bytes(), 200, ctype)

    def _error(self, msg: str, status: int = 400) -> None:
        self._json({"error": msg}, status)

    # -- GET --------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._html(PAGE_HTML)
        if path == "/api/images":
            return self._json({
                "images": IMAGES,
                "stats": STATS,
                "vectors": [{"id": v, "label": lbl} for v, lbl in VECTORS],
                "metrics": [{"id": k, "label": v} for k, v in METRICS.items()],
            })
        if path.startswith("/dataset/"):
            f = safe_resolve(DATASET, unquote(path[len("/dataset/"):]))
            return self._file(f) if f else self._error("Image introuvable.", 404)
        if path.startswith("/upload/"):
            f = safe_resolve(UPLOADS, unquote(path[len("/upload/"):]))
            return self._file(f) if f else self._error("Image introuvable.", 404)
        if path == "/favicon.ico":
            return self._send(b"", 204)
        return self._error("Route inconnue.", 404)

    # -- POST -------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/search":
            return self._error("Route inconnue.", 404)

        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._error("Corps de requête vide.")
        if length > MAX_UPLOAD_BYTES:
            return self._error("Image trop volumineuse (max 25 Mo).", 413)
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._error("JSON invalide.")

        vector = str(data.get("vector", "C")).upper()
        metric = str(data.get("metric", "manhattan")).lower()
        try:
            k = max(1, min(50, int(data.get("k", 10))))
        except (TypeError, ValueError):
            k = 10

        if vector not in ("A", "B", "C"):
            return self._error("Vecteur invalide (attendu A, B ou C).")
        if metric not in METRICS:
            return self._error(f"Distance invalide (attendu {list(METRICS)}).")

        # --- déterminer l'image requête ---------------------------------
        uploaded = False
        try:
            if data.get("filename"):
                qpath = safe_resolve(DATASET, str(data["filename"]))
                if qpath is None:
                    return self._error("Image du dataset introuvable.", 404)
                query_url = f"/dataset/{quote(qpath.name)}"
                query_category = category_of(qpath.stem)
            elif data.get("image_base64"):
                raw, ext = decode_data_url(str(data["image_base64"]))
                if not raw:
                    return self._error("Image téléversée illisible.")
                fname = f"{uuid.uuid4().hex}{ext}"
                qpath = UPLOADS / fname
                qpath.write_bytes(raw)
                uploaded = True
                query_url = f"/upload/{quote(fname)}"
                query_category = None
            else:
                return self._error("Aucune image requête fournie.")
        except (base64.binascii.Error, ValueError) as exc:  # type: ignore[attr-defined]
            return self._error(f"Image invalide : {exc}")

        # --- recherche ---------------------------------------------------
        try:
            q_vec = vectorize_image(qpath, INDEX.scalers, vector=vector)
            results = INDEX.search(q_vec, vector=vector, metric=metric, k=k,
                                   exclude=qpath)
        except Exception as exc:  # image corrompue, prétraitement impossible...
            return self._error(f"Échec de la recherche : {exc}", 500)

        payload = {
            "vector": vector,
            "metric": metric,
            "k": k,
            "uploaded": uploaded,
            "query_url": query_url,
            "query_category": query_category,
            "stats": STATS.get(f"{vector}|{metric}"),
            "results": [
                {
                    "rank": r["rank"],
                    "filename": r["filename"],
                    "category": r["category"],
                    "distance": r["distance"],
                    "url": f"/dataset/{quote(r['filename'])}",
                }
                for r in results
            ],
        }
        return self._json(payload)

    # -- log concis -------------------------------------------------------
    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        sys.stderr.write("[webapp] %s\n" % (fmt % args))


# ---------------------------------------------------------------------------
# Page HTML (UI mono-fichier)
# ---------------------------------------------------------------------------
PAGE_HTML = """<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CBIR — Recherche par la forme</title>
<style>
  :root{
    --bg:#0f1220; --panel:#171a2b; --card:#1e2238; --line:#2a2f4a;
    --txt:#e7e9f3; --muted:#9aa0bd; --accent:#6c8cff; --hit:#39c07a; --miss:#ff6b6b;
  }
  *{box-sizing:border-box}
  body{margin:0;font-family:system-ui,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
       background:var(--bg);color:var(--txt)}
  header{padding:26px 32px 8px}
  header h1{margin:0;font-size:23px;letter-spacing:.2px}
  header p{margin:6px 0 0;color:var(--muted);font-size:14px}
  main{display:grid;grid-template-columns:340px 1fr;gap:20px;
       padding:16px 32px 44px;align-items:start}
  @media(max-width:900px){main{grid-template-columns:1fr}}
  .panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px}
  .field{margin-bottom:14px}
  label{display:block;font-size:12px;text-transform:uppercase;letter-spacing:.04em;
        color:var(--muted);margin-bottom:6px}
  select,input[type=number]{width:100%;padding:9px 10px;background:var(--card);
        color:var(--txt);border:1px solid var(--line);border-radius:9px;font-size:14px}
  input[type=range]{width:100%;accent-color:var(--accent)}
  .stat{background:var(--card);border:1px solid var(--line);border-radius:9px;
        padding:10px 12px;font-size:13px;color:var(--muted)}
  .stat b{color:var(--txt)}
  hr{border:none;border-top:1px solid var(--line);margin:16px 0}
  .tabs{display:flex;gap:8px;margin-bottom:10px}
  .tab{flex:1;padding:8px;border:1px solid var(--line);background:var(--card);
       color:var(--muted);border-radius:9px;cursor:pointer;font-size:13px}
  .tab.active{background:var(--accent);color:#fff;border-color:var(--accent)}
  .mode.hidden{display:none}
  #pick{height:168px}
  .preview{margin-top:10px;display:flex;justify-content:center;background:#000;
           border-radius:10px;min-height:130px;overflow:hidden}
  .preview img{max-height:180px;max-width:100%;object-fit:contain;display:block}
  .primary{margin-top:16px;width:100%;padding:12px;border:none;border-radius:10px;
           background:var(--accent);color:#fff;font-size:15px;font-weight:600;cursor:pointer}
  .primary:disabled{opacity:.6;cursor:default}
  .error{margin-top:12px;padding:10px;border-radius:9px;background:#3a1f27;
         color:#ffb3b3;font-size:13px}
  .error.hidden{display:none}
  .results h2{margin:0 0 14px;font-size:16px;display:flex;gap:10px;align-items:baseline;
              flex-wrap:wrap}
  .muted{color:var(--muted);font-weight:400;font-size:13px}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(148px,1fr));gap:14px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden}
  .card.query{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent) inset}
  .thumb{background:#000;aspect-ratio:1/1;display:flex;align-items:center;justify-content:center}
  .thumb img{max-width:100%;max-height:100%;object-fit:contain}
  .meta{display:flex;align-items:center;gap:6px;padding:8px 10px 4px;flex-wrap:wrap}
  .rank{font-size:12px;color:var(--muted);font-weight:700}
  .cat{font-size:12px;padding:2px 8px;border-radius:20px;background:#2a2f4a;color:#cfd4ea}
  .cat.hit{background:rgba(57,192,122,.18);color:#7fe0aa}
  .cat.miss{background:rgba(255,107,107,.15);color:#ff9d9d}
  .query-badge{background:var(--accent);color:#fff;font-size:11px;padding:2px 8px;
               border-radius:20px}
  .dist{font-size:12px;color:var(--muted);margin-left:auto}
  .fname{padding:0 10px 10px;font-size:11px;color:var(--muted);word-break:break-all}
  .empty{color:var(--muted);font-size:14px;padding:8px 0}
</style>
</head>
<body>
<header>
  <h1>Recherche d'images par la forme</h1>
  <p>CBIR basé sur les descripteurs de forme/contour (A), de squelette (B) et leur fusion (C).</p>
</header>
<main>
  <section class="panel controls">
    <div class="field">
      <label>Vecteur de caractéristiques</label>
      <select id="vector">
        <option value="C" selected>C — fusion forme + squelette (23D)</option>
        <option value="A">A — forme / contour (15D)</option>
        <option value="B">B — squelette (8D)</option>
      </select>
    </div>
    <div class="field">
      <label>Distance</label>
      <select id="metric">
        <option value="manhattan" selected>Manhattan (L1)</option>
        <option value="euclidean">Euclidienne (L2)</option>
        <option value="cosine">Cosinus</option>
      </select>
    </div>
    <div class="field">
      <label>Nombre de résultats : <span id="kval">10</span></label>
      <input id="k" type="range" min="1" max="30" value="10">
    </div>
    <div class="stat" id="stat">mAP attendu : —</div>
    <hr>
    <div class="field">
      <label>Image requête</label>
      <div class="tabs">
        <button type="button" class="tab active" data-mode="dataset">Depuis le dataset</button>
        <button type="button" class="tab" data-mode="upload">Téléverser</button>
      </div>
    </div>
    <div id="mode-dataset" class="mode">
      <select id="pick" size="8"></select>
      <div class="preview"><img id="pick-preview" alt="aperçu"></div>
    </div>
    <div id="mode-upload" class="mode hidden">
      <input id="file" type="file" accept="image/*">
      <div class="preview"><img id="file-preview" alt="aperçu"></div>
    </div>
    <button id="go" class="primary">Rechercher</button>
    <div id="error" class="error hidden"></div>
  </section>

  <section class="panel results">
    <h2>Résultats <span id="query-label" class="muted"></span></h2>
    <div id="grid" class="grid"></div>
    <p id="empty" class="empty">Choisissez une requête puis lancez la recherche.</p>
  </section>
</main>

<script>
const $ = (id) => document.getElementById(id);
let MODE = "dataset";
let IMAGES = [];
let STATS = {};

function showError(msg){ const e = $("error"); e.textContent = msg; e.classList.remove("hidden"); }
function clearError(){ $("error").classList.add("hidden"); }

async function boot(){
  try{
    const data = await (await fetch("/api/images")).json();
    IMAGES = data.images || [];
    STATS = data.stats || {};
    renderPick();
    const preferred = IMAGES.find(i => i.filename === "bat-3.jpg") || IMAGES[0];
    if (preferred){ $("pick").value = preferred.filename; updatePickPreview(); }
    updateStat();
  }catch(err){ showError("Impossible de charger la liste des images : " + err.message); }
}

function renderPick(){
  const groups = {};
  for (const im of IMAGES){ (groups[im.category] = groups[im.category] || []).push(im); }
  const sel = $("pick"); sel.innerHTML = "";
  Object.keys(groups).sort().forEach(cat => {
    const og = document.createElement("optgroup"); og.label = cat;
    groups[cat]
      .sort((a,b)=>a.filename.localeCompare(b.filename, undefined, {numeric:true}))
      .forEach(im => {
        const o = document.createElement("option");
        o.value = im.filename; o.textContent = im.filename; og.appendChild(o);
      });
    sel.appendChild(og);
  });
}

function updatePickPreview(){ $("pick-preview").src = "/dataset/" + encodeURIComponent($("pick").value); }

function updateStat(){
  const s = STATS[$("vector").value + "|" + $("metric").value];
  if (s && s.mAP != null){
    const p10 = (s.P10 != null) ? s.P10.toFixed(3) : "—";
    $("stat").innerHTML = "mAP attendu (leave-one-out) : <b>" + s.mAP.toFixed(3) +
                          "</b> · P@10 : <b>" + p10 + "</b>";
  } else {
    $("stat").textContent = "mAP attendu : — (configuration non évaluée)";
  }
}

function setMode(mode){
  MODE = mode;
  document.querySelectorAll(".tab").forEach(t =>
    t.classList.toggle("active", t.dataset.mode === mode));
  $("mode-dataset").classList.toggle("hidden", mode !== "dataset");
  $("mode-upload").classList.toggle("hidden", mode !== "upload");
}

function fileToDataURL(file){
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(new Error("Lecture du fichier impossible."));
    r.readAsDataURL(file);
  });
}

async function search(){
  clearError();
  const vector = $("vector").value, metric = $("metric").value, k = +$("k").value;
  const body = { vector, metric, k };

  if (MODE === "upload"){
    const f = $("file").files[0];
    if (!f){ showError("Choisissez une image à téléverser."); return; }
    body.image_base64 = await fileToDataURL(f);
  } else {
    body.filename = $("pick").value;
  }

  const btn = $("go"); btn.disabled = true; btn.textContent = "Recherche…";
  try{
    const resp = await fetch("/api/search", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Erreur serveur.");
    renderResults(data);
  }catch(err){ showError(err.message); }
  finally { btn.disabled = false; btn.textContent = "Rechercher"; }
}

function renderResults(data){
  const grid = $("grid"); grid.innerHTML = "";
  $("empty").style.display = "none";

  // carte de la requête
  const q = document.createElement("div"); q.className = "card query";
  q.innerHTML =
    '<div class="thumb"><img src="' + data.query_url + '" alt="requête"></div>' +
    '<div class="meta"><span class="query-badge">Requête</span>' +
    (data.query_category ? '<span class="cat">' + data.query_category + '</span>' : '') +
    '</div><div class="fname">' + (data.uploaded ? 'image téléversée' : (data.query_category || '')) + '</div>';
  grid.appendChild(q);

  const known = !!data.query_category;
  for (const r of data.results){
    const hit = known && r.category === data.query_category;
    const miss = known && r.category !== data.query_category;
    const c = document.createElement("div"); c.className = "card";
    c.innerHTML =
      '<div class="thumb"><img loading="lazy" src="' + r.url + '" alt=""></div>' +
      '<div class="meta"><span class="rank">#' + r.rank + '</span>' +
      '<span class="cat ' + (hit ? 'hit' : (miss ? 'miss' : '')) + '">' + r.category + '</span>' +
      '<span class="dist">d=' + r.distance.toFixed(3) + '</span></div>' +
      '<div class="fname">' + r.filename + '</div>';
    grid.appendChild(c);
  }

  $("query-label").textContent = data.vector + " · " + data.metric + " · k=" + data.k;
  if (data.stats && data.stats.mAP != null){
    $("stat").innerHTML = "mAP attendu (leave-one-out) : <b>" + data.stats.mAP.toFixed(3) + "</b>";
  }
}

document.querySelectorAll(".tab").forEach(t =>
  t.addEventListener("click", () => setMode(t.dataset.mode)));
$("pick").addEventListener("change", updatePickPreview);
$("file").addEventListener("change", () => {
  const f = $("file").files[0];
  if (f) $("file-preview").src = URL.createObjectURL(f);
});
$("k").addEventListener("input", () => { $("kval").textContent = $("k").value; });
$("vector").addEventListener("change", updateStat);
$("metric").addEventListener("change", updateStat);
$("go").addEventListener("click", search);

boot();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Interface web CBIR (stdlib)")
    parser.add_argument("--host", default="127.0.0.1", help="adresse d'écoute")
    parser.add_argument("--port", type=int, default=8000, help="port d'écoute")
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"[webapp] Interface prête : {url}", flush=True)
    print("[webapp] Ctrl+C pour arrêter.", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[webapp] Arrêt.", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
