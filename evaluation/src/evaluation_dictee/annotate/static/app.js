/**
 * Annotation — Dictées manuscrites
 * Application frontend : découpage en lignes + transcription.
 *
 * Aucune dépendance externe (vanilla JS). L'interaction principale :
 * - Glisser les bords d'une ligne (canvas) pour ajuster la boîte
 * - Cliquer sur une ligne pour la sélectionner
 * - Taper la transcription dans le panneau latéral
 * - Raccourcis clavier pour la navigation
 */

// =====================================================================
// État global
// =====================================================================

const state = {
  pages: [],           // [{page_id, annotated, n_lines, complete}]
  currentIndex: -1,    // index de la page courante
  lines: [],           // [{bbox: [x0,y0,x1,y1], y, text, polygon}]
  selectedLine: -1,    // index de la ligne sélectionnée
  zoom: 1.0,           // facteur de zoom
  imgWidth: 0,         // largeur native de l'image
  imgHeight: 0,        // hauteur native de l'image
  dirty: false,        // modifications non sauvegardées
};

// Coefficients de conversion écran ↔ pixels image
let imgOffsetX = 0, imgOffsetY = 0, imgScale = 1;

// =====================================================================
// Éléments DOM
// =====================================================================

const $ = (id) => document.getElementById(id);
const pageImage = $("page-image");
const canvas = $("line-canvas");
const ctx = canvas.getContext("2d");
const linesList = $("lines-list");
const imageContainer = $("image-container");

// =====================================================================
// Initialisation
// =====================================================================

async function init() {
  // Charger la liste des pages.
  const res = await fetch("/api/pages");
  const data = await res.json();
  state.pages = data.pages;

  // Afficher le jeu de données.
  $("dataset-label").textContent = state.pages.length + " pages";

  // Naviguer vers la première page non annotée (ou la première).
  const firstUnannotated = state.pages.findIndex((p) => !p.annotated);
  state.currentIndex = firstUnannotated >= 0 ? firstUnannotated : 0;

  bindEvents();
  await loadPage(state.currentIndex);
  updateProgress();
}

// =====================================================================
// Chargement d'une page
// =====================================================================

async function loadPage(index) {
  if (index < 0 || index >= state.pages.length) return;

  // Sauvegarder la page courante si modifiée.
  if (state.dirty) await saveCurrent();

  state.currentIndex = index;
  state.selectedLine = -1;
  state.dirty = false;

  const page = state.pages[index];
  $("page-indicator").textContent = `${index + 1} / ${state.pages.length}`;
  $("page-jump").value = index + 1;

  // Charger l'image.
  const imgUrl = `/api/pages/${encodeURIComponent(page.page_id)}/image`;
  pageImage.onload = () => {
    state.imgWidth = pageImage.naturalWidth;
    state.imgHeight = pageImage.naturalHeight;
    fitImage();
  };
  pageImage.src = imgUrl;

  // Charger l'annotation existante.
  const res = await fetch(`/api/pages/${encodeURIComponent(page.page_id)}/annotation`);
  const data = await res.json();
  if (data.annotation) {
    state.lines = data.annotation.lines.map((l) => ({
      bbox: l.bbox,
      y: l.y,
      text: l.text,
      polygon: l.polygon || null,
    }));
  } else {
    state.lines = [];
  }

  renderLines();
  drawCanvas();
}

// =====================================================================
// Zoom & ajustement
// =====================================================================

function fitImage() {
  const container = imageContainer;
  const cw = container.clientWidth;
  const ch = container.clientHeight;
  const scale = Math.min(cw / state.imgWidth, ch / state.imgHeight) * 0.95;
  state.zoom = scale;
  applyZoom();
}

function applyZoom() {
  pageImage.style.width = state.imgWidth * state.zoom + "px";
  pageImage.style.height = state.imgHeight * state.zoom + "px";
  syncCanvasSize();
  $("zoom-level").textContent = Math.round(state.zoom * 100) + "%";
}

function syncCanvasSize() {
  const rect = pageImage.getBoundingClientRect();
  const containerRect = imageContainer.getBoundingClientRect();
  canvas.width = pageImage.offsetWidth;
  canvas.height = pageImage.offsetHeight;
  // Positionner le canvas au-dessus de l'image.
  canvas.style.left = (rect.left - containerRect.left) + "px";
  canvas.style.top = (rect.top - containerRect.top) + "px";
  canvas.style.width = pageImage.offsetWidth + "px";
  canvas.style.height = pageImage.offsetHeight + "px";
  // Facteur de conversion : pixels écran → pixels image.
  imgScale = state.zoom;
  imgOffsetX = 0;
  imgOffsetY = 0;
  drawCanvas();
}

function zoomIn() {
  state.zoom *= 1.2;
  applyZoom();
}

function zoomOut() {
  state.zoom /= 1.2;
  applyZoom();
}

// =====================================================================
// Dessin du canvas (lignes)
// =====================================================================

function drawCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!state.imgWidth) return;

  const s = imgScale;
  const COLORS = {
    normal: "rgba(233, 69, 96, 0.15)",
    normalBorder: "rgba(233, 69, 96, 0.7)",
    selected: "rgba(78, 205, 196, 0.25)",
    selectedBorder: "rgba(78, 205, 196, 0.9)",
  };

  state.lines.forEach((line, i) => {
    const [x0, y0, x1, y1] = line.bbox;
    const px = x0 * s, py = y0 * s;
    const pw = (x1 - x0) * s, ph = (y1 - y0) * s;
    const selected = i === state.selectedLine;

    // Fond semi-transparent.
    ctx.fillStyle = selected ? COLORS.selected : COLORS.normal;
    ctx.fillRect(px, py, pw, ph);

    // Bordure.
    ctx.strokeStyle = selected ? COLORS.selectedBorder : COLORS.normalBorder;
    ctx.lineWidth = selected ? 2.5 : 1.5;
    ctx.strokeRect(px, py, pw, ph);

    // Numéro de ligne.
    ctx.fillStyle = selected ? "#4ecdc4" : "#e94560";
    ctx.font = `${Math.max(11, 12 * s * 2)}px monospace`;
    ctx.fillText(String(i + 1), px + 4, py + Math.max(12, 14 * s * 2));

    // Poignées de redimensionnement (bords haut/bas).
    const handleSize = 6;
    ctx.fillStyle = selected ? "#4ecdc4" : "#e94560";
    // Haut-gauche, haut-droite
    ctx.fillRect(px - handleSize / 2, py - handleSize / 2, handleSize, handleSize);
    ctx.fillRect(px + pw - handleSize / 2, py - handleSize / 2, handleSize, handleSize);
    // Bas-gauche, bas-droite
    ctx.fillRect(px - handleSize / 2, py + ph - handleSize / 2, handleSize, handleSize);
    ctx.fillRect(px + pw - handleSize / 2, py + ph - handleSize / 2, handleSize, handleSize);
    // Centre haut/bas
    ctx.fillRect(px + pw / 2 - handleSize / 2, py - handleSize / 2, handleSize, handleSize);
    ctx.fillRect(px + pw / 2 - handleSize / 2, py + ph - handleSize / 2, handleSize, handleSize);
  });
}

// =====================================================================
// Interactions canvas (drag pour redimensionner)
// =====================================================================

let dragging = null; // {lineIndex, edge: 'top'|'bottom'|'left'|'right'|'move'}

function screenToImage(mx, my) {
  const rect = canvas.getBoundingClientRect();
  return [
    (mx - rect.left) / imgScale,
    (my - rect.top) / imgScale,
  ];
}

function hitTestLine(mx, my) {
  const [ix, iy] = screenToImage(mx, my);
  for (let i = state.lines.length - 1; i >= 0; i--) {
    const [x0, y0, x1, y1] = state.lines[i].bbox;
    if (ix >= x0 && ix <= x1 && iy >= y0 && iy <= y1) return i;
  }
  return -1;
}

function hitTestHandle(mx, my, lineIdx) {
  const [ix, iy] = screenToImage(mx, my);
  const [x0, y0, x1, y1] = state.lines[lineIdx].bbox;
  const tolerance = 8 / imgScale;
  const cx = (x0 + x1) / 2;

  // Bord haut.
  if (Math.abs(iy - y0) < tolerance) {
    if (Math.abs(ix - cx) < tolerance * 2) return "move-top";
    if (Math.abs(ix - x0) < tolerance * 2) return "top-left";
    if (Math.abs(ix - x1) < tolerance * 2) return "top-right";
    return "top";
  }
  // Bord bas.
  if (Math.abs(iy - y1) < tolerance) {
    if (Math.abs(ix - cx) < tolerance * 2) return "move-bottom";
    if (Math.abs(ix - x0) < tolerance * 2) return "bottom-left";
    if (Math.abs(ix - x1) < tolerance * 2) return "bottom-right";
    return "bottom";
  }
  // Bord gauche.
  if (Math.abs(ix - x0) < tolerance && iy > y0 + tolerance && iy < y1 - tolerance) return "left";
  // Bord droit.
  if (Math.abs(ix - x1) < tolerance && iy > y0 + tolerance && iy < y1 - tolerance) return "right";
  return null;
}

canvas.addEventListener("mousedown", (e) => {
  const mx = e.clientX, my = e.clientY;

  // Vérifier d'abord les poignées des lignes.
  for (let i = 0; i < state.lines.length; i++) {
    const handle = hitTestHandle(mx, my, i);
    if (handle) {
      dragging = { lineIndex: i, edge: handle, startX: mx, startY: my, origBbox: [...state.lines[i].bbox] };
      e.preventDefault();
      return;
    }
  }

  // Vérifier si on clique sur une ligne (sélection + déplacement).
  const lineIdx = hitTestLine(mx, my);
  if (lineIdx >= 0) {
    state.selectedLine = lineIdx;
    dragging = { lineIndex: lineIdx, edge: "move", startX: mx, startY: my, origBbox: [...state.lines[lineIdx].bbox] };
    renderLines();
    drawCanvas();
    e.preventDefault();
  } else {
    // Clic dans le vide : désélectionner.
    state.selectedLine = -1;
    renderLines();
    drawCanvas();
  }
});

canvas.addEventListener("mousemove", (e) => {
  if (!dragging) return;
  const dx = (e.clientX - dragging.startX) / imgScale;
  const dy = (e.clientY - dragging.startY) / imgScale;
  const [ox0, oy0, ox1, oy1] = dragging.origBbox;
  let [x0, y0, x1, y1] = [ox0, oy0, ox1, oy1];
  const edge = dragging.edge;
  const minW = 20, minH = 10;

  if (edge === "top" || edge === "top-left" || edge === "top-right" || edge === "move-top") {
    y0 = Math.min(oy0 + dy, y1 - minH);
  }
  if (edge === "bottom" || edge === "bottom-left" || edge === "bottom-right" || edge === "move-bottom") {
    y1 = Math.max(oy1 + dy, y0 + minH);
  }
  if (edge === "left" || edge === "top-left" || edge === "bottom-left") {
    x0 = Math.min(ox0 + dx, x1 - minW);
  }
  if (edge === "right" || edge === "top-right" || edge === "bottom-right") {
    x1 = Math.max(ox1 + dx, x0 + minW);
  }
  if (edge === "move") {
    const dw = ox1 - ox0, dh = oy1 - oy0;
    x0 = ox0 + dx; y0 = oy0 + dy;
    x1 = x0 + dw; y1 = y0 + dh;
    // Contraintes aux bords de l'image.
    if (x0 < 0) { x0 = 0; x1 = dw; }
    if (y0 < 0) { y0 = 0; y1 = dh; }
    if (x1 > state.imgWidth) { x1 = state.imgWidth; x0 = x1 - dw; }
    if (y1 > state.imgHeight) { y1 = state.imgHeight; y0 = y1 - dh;
  }

  state.lines[dragging.lineIndex].bbox = [
    Math.round(x0), Math.round(y0), Math.round(x1), Math.round(y1),
  ];
  state.lines[dragging.lineIndex].y = (state.lines[dragging.lineIndex].bbox[1] + state.lines[dragging.lineIndex].bbox[3]) / 2;
  state.dirty = true;
  drawCanvas();
});

canvas.addEventListener("mouseup", () => {
  if (dragging) {
    dragging = null;
    // Retrier les lignes par ordonnée.
    state.lines.sort((a, b) => a.y - b.y);
    state.selectedLine = -1;
    renderLines();
    drawCanvas();
  }
});

// =====================================================================
// Panneau latéral (liste des lignes)
// =====================================================================

function renderLines() {
  linesList.innerHTML = "";
  if (state.lines.length === 0) {
    linesList.innerHTML = `<div class="empty-state">Aucune ligne.<br>Cliquez sur « + Ligne » ou sur l'image.</div>`;
    $("line-count").textContent = "0";
    return;
  }
  $("line-count").textContent = String(state.lines.length);

  state.lines.forEach((line, i) => {
    const card = document.createElement("div");
    card.className = "line-card" + (i === state.selectedLine ? " selected" : "");
    card.innerHTML = `
      <div class="line-num">${i + 1}</div>
      <div class="line-text">
        <input type="text" value="${escapeHtml(line.text)}" placeholder="Transcription…"
               data-line="${i}" />
        <div class="line-meta">y=${Math.round(line.y)} | h=${line.bbox[3] - line.bbox[1]}px</div>
      </div>
      <button class="line-delete" data-line="${i}" title="Supprimer">✕</button>
    `;

    // Clic sur la carte → sélectionner.
    card.addEventListener("click", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "BUTTON") return;
      state.selectedLine = i;
      renderLines();
      drawCanvas();
    });

    // Input texte.
    const input = card.querySelector("input");
    input.addEventListener("input", (e) => {
      state.lines[i].text = e.target.value;
      state.dirty = true;
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        // Passer à la ligne suivante.
        const next = linesList.querySelectorAll("input")[i + 1];
        if (next) next.focus();
      }
      if (e.key === "ArrowUp" && i > 0) {
        e.preventDefault();
        const prev = linesList.querySelectorAll("input")[i - 1];
        if (prev) prev.focus();
      }
      if (e.key === "ArrowDown") {
        const next = linesList.querySelectorAll("input")[i + 1];
        if (next) { e.preventDefault(); next.focus(); }
      }
    });

    // Bouton supprimer.
    card.querySelector(".line-delete").addEventListener("click", (e) => {
      e.stopPropagation();
      removeLine(i);
    });

    linesList.appendChild(card);
  });
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// =====================================================================
// Ajout / suppression de lignes
// =====================================================================

function addLine() {
  // Ajouter une ligne au centre de l'image (ou sous la dernière).
  const y = state.lines.length > 0
    ? state.lines[state.lines.length - 1].bbox[3] + 5
    : Math.round(state.imgHeight / 2);
  const x0 = 50, x1 = state.imgWidth - 50;
  const lineH = 40;
  state.lines.push({
    bbox: [x0, y, x1, y + lineH],
    y: y + lineH / 2,
    text: "",
    polygon: null,
  });
  state.lines.sort((a, b) => a.y - b.y);
  state.selectedLine = state.lines.findIndex((l) => l.bbox[1] === y);
  state.dirty = true;
  renderLines();
  drawCanvas();
  // Focus sur le dernier input.
  const inputs = linesList.querySelectorAll("input");
  if (inputs.length) inputs[inputs.length - 1].focus();
}

function removeLine(index) {
  if (index < 0 || index >= state.lines.length) return;
  state.lines.splice(index, 1);
  state.selectedLine = -1;
  state.dirty = true;
  renderLines();
  drawCanvas();
}

function clearAll() {
  if (!confirm("Effacer toutes les lignes de cette page ?")) return;
  state.lines = [];
  state.selectedLine = -1;
  state.dirty = true;
  renderLines();
  drawCanvas();
}

// =====================================================================
// Sauvegarde
// =====================================================================

async function saveCurrent() {
  if (state.currentIndex < 0) return;
  const page = state.pages[state.currentIndex];
  const body = {
    page_id: page.page_id,
    student: page.page_id,  // par défaut : même que page_id
    source_image: "",       // rempli par le serveur
    lines: state.lines.map((l) => ({
      bbox: l.bbox,
      y: l.y,
      text: l.text,
      ...(l.polygon ? { polygon: l.polygon } : {}),
    })),
  };

  const res = await fetch(`/api/pages/${encodeURIComponent(page.page_id)}/annotation`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (res.ok) {
    state.dirty = false;
    $("save-status").textContent = "✓ Sauvegardé";
    setTimeout(() => ($("save-status").textContent = ""), 2000);
    // Mettre à jour le statut dans la liste de pages.
    page.annotated = true;
    page.n_lines = state.lines.length;
    page.complete = state.lines.every((l) => l.text.trim());
    updateProgress();
  } else {
    $("save-status").textContent = "✗ Erreur";
  }
}

// =====================================================================
// Navigation
// =====================================================================

function goPrev() {
  if (state.currentIndex > 0) loadPage(state.currentIndex - 1);
}

function goNext() {
  if (state.currentIndex < state.pages.length - 1) loadPage(state.currentIndex + 1);
}

function goJump() {
  const n = parseInt($("page-jump").value, 10) - 1;
  if (!isNaN(n) && n >= 0 && n < state.pages.length) loadPage(n);
}

function updateProgress() {
  const annotated = state.pages.filter((p) => p.annotated).length;
  const total = state.pages.length;
  $("progress").textContent = `${annotated}/${total} (${Math.round(100 * annotated / total)}%)`;
}

// =====================================================================
// Export
// =====================================================================

function showExportModal(format) {
  $("modal-export").classList.remove("hidden");
  $("export-format").value = format;
  $("export-result").textContent = "";
  // Dossier par défaut.
  const dirMap = { pairs: "pairs", kraken: "kraken", reference: "reference" };
  $("export-dir").value = `~/annotations/export/${dirMap[format] || format}`;
}

async function doExport() {
  const format = $("export-format").value;
  const outDir = $("export-dir").value;
  const scansDir = $("export-scans-dir").value;

  const params = new URLSearchParams({ out_dir: outDir });
  if (scansDir) params.set("scans_dir", scansDir);

  const urlMap = {
    pairs: "/api/export/pairs",
    kraken: "/api/export/kraken",
    reference: "/api/export/reference",
  };

  const res = await fetch(urlMap[format] + "?" + params.toString());
  const data = await res.json();
  if (res.ok) {
    $("export-result").textContent = "✓ Exporté : " + data.exported;
    $("export-result").style.color = "var(--success)";
  } else {
    $("export-result").textContent = "✗ " + (data.error || "Erreur");
    $("export-result").style.color = "var(--danger)";
  }
}

// =====================================================================
// Événements
// =====================================================================

function bindEvents() {
  // Navigation.
  $("btn-prev").addEventListener("click", goPrev);
  $("btn-next").addEventListener("click", goNext);
  $("btn-jump").addEventListener("click", goJump);
  $("page-jump").addEventListener("keydown", (e) => { if (e.key === "Enter") goJump(); });

  // Zoom.
  $("btn-zoom-in").addEventListener("click", zoomIn);
  $("btn-zoom-out").addEventListener("click", zoomOut);
  $("btn-zoom-fit").addEventListener("click", fitImage);

  // Lignes.
  $("btn-add-line").addEventListener("click", addLine);
  $("btn-remove-selected").addEventListener("click", () => removeLine(state.selectedLine));
  $("btn-clear").addEventListener("click", clearAll);

  // Sauvegarde.
  $("btn-save").addEventListener("click", saveCurrent);

  // Export.
  $("btn-export-pairs").addEventListener("click", () => showExportModal("pairs"));
  $("btn-export-kraken").addEventListener("click", () => showExportModal("kraken"));
  $("btn-export-ref").addEventListener("click", () => showExportModal("reference"));
  $("btn-export-go").addEventListener("click", doExport);
  $("btn-export-cancel").addEventListener("click", () => $("modal-export").classList.add("hidden"));

  // Raccourcis clavier.
  document.addEventListener("keydown", (e) => {
    // Ne pas intercepter quand on tape dans un input.
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") return;

    if (e.key === "ArrowLeft") { e.preventDefault(); goPrev(); }
    if (e.key === "ArrowRight") { e.preventDefault(); goNext(); }
    if (e.key === "a" || e.key === "A") { e.preventDefault(); addLine(); }
    if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); removeLine(state.selectedLine); }
    if (e.key === "s" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); saveCurrent(); }
    if (e.key === "=" || e.key === "+") { e.preventDefault(); zoomIn(); }
    if (e.key === "-" || e.key === "_") { e.preventDefault(); zoomOut(); }
    if (e.key === "0") { e.preventDefault(); fitImage(); }
  });

  // Redimensionnement de la fenêtre.
  window.addEventListener("resize", () => {
    syncCanvasSize();
  });
}

// =====================================================================
// Démarrage
// =====================================================================

init();
