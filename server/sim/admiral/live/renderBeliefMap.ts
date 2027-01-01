#!/usr/bin/env node
// Interactive HTML map renderer for Live Admiral `--debug-trace` JSONL files.
//
// Usage:
//   npx tsx server/sim/admiral/live/renderBeliefMap.ts <trace.jsonl> [--out belief_map.html] [--last 30]
//
// Opens a zero-dependency standalone HTML file showing:
//   - Galaxy map with Nebula halos, Warp Gates, carriers, and pan/zoom
//   - Overlay modes: Belief Ships (?~N on Nebulae / ~N on Hidden / N on Visible),
//     Attack Desire heatmap, and Offense Sizing (avail/req + reserve links + launchers)
//   - Click-to-inspect star & offense sizing panel + Enemy Unseen-Ship conservation table

import fs from "fs";
import path from "path";
import { LiveDebugTraceRecord } from "./types";

export function parseDebugTraceJsonl(
    content: string,
    lastN?: number,
): LiveDebugTraceRecord[] {
    const records: LiveDebugTraceRecord[] = [];
    for (const line of content.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        try {
            const parsed = JSON.parse(trimmed);
            if (parsed && Array.isArray(parsed.stars)) {
                records.push(parsed as LiveDebugTraceRecord);
            }
        } catch {
            // Skip partial/corrupt trailing lines if daemon is mid-write.
        }
    }
    if (lastN != null && lastN > 0 && records.length > lastN) {
        return records.slice(records.length - lastN);
    }
    return records;
}

export function renderBeliefMapHtml(records: LiveDebugTraceRecord[]): string {
    // Safely embed JSON into <script> without allowing `</script>` breakout.
    const safeJson = JSON.stringify(records).replace(/</g, "\\u003c");
    const gameId = records[records.length - 1]?.gameId ?? "unknown";
    const tickRange =
        records.length > 0
            ? records.length === 1
                ? `Tick ${records[0].tick}`
                : `Ticks ${records[0].tick}..${records[records.length - 1].tick}`
            : "No Ticks";

    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Solaris Admiral Belief & Offense Map — ${gameId} (${tickRange})</title>
<style>
  :root {
    --bg: #0b1020;
    --panel: #11182c;
    --panel2: #17213b;
    --border: #273459;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --nebula: #c084fc;
    --good: #34d399;
    --warn: #fbbf24;
    --bad: #f87171;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-size: 13px; overflow: hidden;
  }
  .app { display: flex; flex-direction: column; height: 100%; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 8px 12px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .title { font-weight: 700; color: var(--accent); margin-right: 6px; }
  .group { display: inline-flex; align-items: center; gap: 6px; }
  select, input[type="text"], button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 5px; padding: 4px 8px; font-size: 12px;
  }
  button { cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.active { background: #1d4ed8; border-color: #60a5fa; color: #fff; }
  label.chk { display: inline-flex; align-items: center; gap: 4px; color: var(--muted); cursor: pointer; font-size: 12px; }
  .main { display: flex; flex: 1; min-height: 0; }
  .canvas-wrap { position: relative; flex: 1; min-width: 0; overflow: hidden; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .legend {
    position: absolute; left: 10px; bottom: 10px; pointer-events: none;
    background: rgba(17, 24, 44, 0.88); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px 10px; font-size: 11px; color: var(--muted);
    line-height: 1.5;
  }
  .legend span.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }
  .sidebar {
    width: 380px; max-width: 44vw; background: var(--panel);
    border-left: 1px solid var(--border); display: flex; flex-direction: column;
    overflow-y: auto; padding: 10px; gap: 10px;
  }
  .card {
    background: var(--panel2); border: 1px solid var(--border);
    border-radius: 6px; padding: 9px 10px;
  }
  .card h3 {
    margin: 0 0 6px 0; font-size: 12px; text-transform: uppercase;
    letter-spacing: 0.05em; color: var(--accent);
    display: flex; justify-content: space-between; align-items: center;
  }
  .kv { display: grid; grid-template-columns: 128px 1fr; gap: 3px 8px; font-size: 12px; }
  .kv .k { color: var(--muted); }
  .badge {
    display: inline-block; padding: 1px 6px; border-radius: 999px;
    font-size: 11px; font-weight: 600; background: #1e293b; border: 1px solid var(--border);
  }
  .badge.neb { color: var(--nebula); border-color: #7e22ce; background: rgba(126,34,206,0.2); }
  .badge.good { color: var(--good); border-color: #059669; background: rgba(5,150,105,0.2); }
  .badge.warn { color: var(--warn); border-color: #b45309; background: rgba(180,83,9,0.2); }
  .badge.bad { color: var(--bad); border-color: #b91c1c; background: rgba(185,28,28,0.2); }
  table { width: 100%; border-collapse: collapse; font-size: 11px; }
  th, td { padding: 3px 5px; text-align: right; border-bottom: 1px solid rgba(39,52,89,0.55); }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  tr.clickable { cursor: pointer; }
  tr.clickable:hover { background: rgba(56,189,248,0.12); }
  tr.selected-row { background: rgba(56,189,248,0.22); }
  .sublist { margin-top: 6px; max-height: 160px; overflow-y: auto; }
  .muted { color: var(--muted); }
  .swatch { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }
</style>
</head>
<body>
<div class="app">
  <div class="topbar">
    <span class="title">Admiral Belief Map</span>
    <div class="group">
      <button id="prevTick">&lt;</button>
      <select id="tickSelect"></select>
      <button id="nextTick">&gt;</button>
    </div>
    <div class="group" id="modeBtns">
      <button data-mode="belief" class="active">Belief Ships</button>
      <button data-mode="desire">Attack Desire</button>
      <button data-mode="offense">Offense Sizing</button>
      <button data-mode="garrison">Garrison</button>
    </div>
    <div class="group">
      <input id="searchStar" type="text" placeholder="Jump to star..." style="width:130px" />
      <button id="resetView">Reset View</button>
    </div>
    <div class="group">
      <label class="chk"><input id="chkNeb" type="checkbox" checked /> Nebulae</label>
      <label class="chk"><input id="chkArrows" type="checkbox" checked /> Attacks</label>
      <label class="chk"><input id="chkCarriers" type="checkbox" checked /> Carriers</label>
      <label class="chk"><input id="chkNames" type="checkbox" /> Names</label>
      <label class="chk"><input id="chkHs" type="checkbox" checked /> Selected Range</label>
    </div>
  </div>
  <div class="main">
    <div class="canvas-wrap">
      <canvas id="map"></canvas>
      <div class="legend">
        <div><span class="dot" style="background:#fff"></span>Visible exact ships &nbsp;
             <span class="dot" style="background:#c084fc"></span>Nebula (?~believed) &nbsp;
             <span class="dot" style="background:#64748b"></span>Hidden (~believed)</div>
        <div><span class="dot" style="background:#34d399"></span>Launched / Garrison met &nbsp;
             <span class="dot" style="background:#fbbf24"></span>Insufficient surplus / Garrison deficit &nbsp;
             <span class="dot" style="background:#60a5fa"></span>Defense lock (L) &nbsp;
             <span class="dot" style="background:#f87171"></span>Reserve link / Doomed</div>
      </div>
    </div>
    <div class="sidebar">
      <div class="card" id="starCard">
        <h3>Selected Star <span class="muted" id="metaInfo"></span></h3>
        <div id="starDetails" class="muted">Click any star on the map or in the tables below to inspect beliefs, reserves, and launch sizing.</div>
      </div>
      <div class="card">
        <h3>Offense Sizing Targets <span class="muted" id="offenseCount"></span></h3>
        <div class="sublist" style="max-height:210px">
          <table>
            <thead><tr><th>Star</th><th>Vis</th><th>Bel</th><th>Res</th><th>Avl/Req</th><th>Status</th></tr></thead>
            <tbody id="offenseTable"></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h3>Enemy Unseen-Ship Conservation</h3>
        <div class="sublist" style="max-height:190px">
          <table>
            <thead><tr><th>Player</th><th>Pub</th><th>Vis</th><th>Unseen</th><th>Hid/Neb</th><th>W/H/S</th></tr></thead>
            <tbody id="playerTable"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const RECORDS = ${safeJson};
let recIdx = Math.max(0, RECORDS.length - 1);
let mode = "belief";
let selectedStar = -1;
let highlightPlayer = -1;
let hoveredStar = -1;

// Pan & zoom transform: world -> screen
let camX = 0, camY = 0, camScale = 1;
let dragging = false, dragMoved = false, lastMX = 0, lastMY = 0;

const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");
const tickSelect = document.getElementById("tickSelect");

const VIS_LABEL = ["HIDDEN", "VISIBLE", "VISIBLE_NO_SHIPS"];
const VIS_SHORT = ["HID", "VIS", "NEB?"];

function curRec() { return RECORDS[recIdx]; }

function populateTickSelect() {
  tickSelect.innerHTML = "";
  RECORDS.forEach((r, idx) => {
    const opt = document.createElement("option");
    opt.value = idx;
    opt.textContent = "Tick " + r.tick + " (" + r.mode + ", " + (r.offenseTrace?.length || 0) + " targets)";
    if (idx === recIdx) opt.selected = true;
    tickSelect.appendChild(opt);
  });
}

function fitCamera() {
  const rec = curRec();
  if (!rec || !rec.stars.length) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const s of rec.stars) {
    if (s.x < minX) minX = s.x;
    if (s.x > maxX) maxX = s.x;
    if (s.y < minY) minY = s.y;
    if (s.y > maxY) maxY = s.y;
  }
  const pad = 60;
  const w = Math.max(1, canvas.clientWidth - pad * 2);
  const h = Math.max(1, canvas.clientHeight - pad * 2);
  const spanX = Math.max(1e-3, maxX - minX);
  const spanY = Math.max(1e-3, maxY - minY);
  camScale = Math.min(w / spanX, h / spanY);
  camX = (minX + maxX) / 2;
  camY = (minY + maxY) / 2;
}

function w2s(x, y) {
  return [
    (x - camX) * camScale + canvas.clientWidth / 2,
    (y - camY) * camScale + canvas.clientHeight / 2,
  ];
}

function s2w(sx, sy) {
  return [
    (sx - canvas.clientWidth / 2) / camScale + camX,
    (sy - canvas.clientHeight / 2) / camScale + camY,
  ];
}

function offenseMap(rec) {
  const m = new Map();
  for (const e of (rec.offenseTrace || [])) m.set(e.starIndex, e);
  return m;
}

function outcomeBadgeClass(out) {
  if (out === "launched" || out === "launched_rear" || out === "launched_feint") return "good";
  if (out === "deferred_feint" || out === "deferred_schedule") return "warn";
  if (out === "skipped_insufficient_surplus" || out === "skipped_no_surplus") return "bad";
  return "";
}

function outcomeShort(out) {
  const m = {
    launched: "LAUNCH",
    launched_rear: "REAR",
    launched_feint: "FEINT",
    deferred_feint: "DEF-F",
    deferred_schedule: "SCHED",
    skipped_insufficient_surplus: "SHORT",
    skipped_no_surplus: "NO-SUR",
    skipped_out_of_range: "OOR",
    skipped_already_committed: "COMM",
  };
  return m[out] || out;
}

function playerColor(rec, ownerIdx) {
  if (ownerIdx < 0 || ownerIdx >= rec.players.length) return "#475569";
  return rec.players[ownerIdx].colour || "#94a3b8";
}

function drawArrow(x1, y1, x2, y2, color, width, dashed, label) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  if (dashed) ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.setLineDash([]);
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const hl = 8;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - hl * Math.cos(ang - 0.35), y2 - hl * Math.sin(ang - 0.35));
  ctx.lineTo(x2 - hl * Math.cos(ang + 0.35), y2 - hl * Math.sin(ang + 0.35));
  ctx.closePath();
  ctx.fill();
  if (label) {
    const mx = (x1 + x2) / 2;
    const my = (y1 + y2) / 2;
    ctx.font = "bold 10px ui-monospace, monospace";
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = "rgba(11,16,32,0.85)";
    ctx.fillRect(mx - tw / 2 - 3, my - 7, tw + 6, 13);
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, mx, my);
  }
  ctx.restore();
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  const cw = canvas.clientWidth, ch = canvas.clientHeight;
  if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
    canvas.width = Math.round(cw * dpr);
    canvas.height = Math.round(ch * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0b1020";
  ctx.fillRect(0, 0, cw, ch);

  const rec = curRec();
  if (!rec) return;
  const oMap = offenseMap(rec);
  const showNeb = document.getElementById("chkNeb").checked;
  const showArrows = document.getElementById("chkArrows").checked;
  const showCarriers = document.getElementById("chkCarriers").checked;
  const showNames = document.getElementById("chkNames").checked;
  const showHs = document.getElementById("chkHs").checked;

  // Max desire for normalization in Attack Desire mode
  let maxDesire = 0.001;
  for (const s of rec.stars) {
    if (s.attackDesire != null && s.attackDesire > maxDesire) maxDesire = s.attackDesire;
  }

  // Optional hyperspace + scanning circles around selected star
  if (showHs && selectedStar >= 0 && selectedStar < rec.stars.length) {
    const sel = rec.stars[selectedStar];
    const [sx, sy] = w2s(sel.x, sel.y);
    ctx.save();
    ctx.strokeStyle = "rgba(56,189,248,0.28)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(sx, sy, rec.hyperspaceDistance * camScale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = "rgba(192,132,252,0.22)";
    ctx.beginPath();
    ctx.arc(sx, sy, rec.scanningDistance * camScale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // Nebula halos
  if (showNeb) {
    for (const s of rec.stars) {
      if (!s.isNebula) continue;
      const [sx, sy] = w2s(s.x, s.y);
      ctx.save();
      const grad = ctx.createRadialGradient(sx, sy, 4, sx, sy, 22);
      grad.addColorStop(0, "rgba(192,132,252,0.34)");
      grad.addColorStop(1, "rgba(192,132,252,0.0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(sx, sy, 22, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "rgba(192,132,252,0.55)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(sx, sy, 13, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  // Planned attack arrows (from offenseTrace launched targets)
  if (showArrows) {
    for (const e of (rec.offenseTrace || [])) {
      if (e.outcome === "launched" || e.outcome === "launched_rear" || e.outcome === "launched_feint") {
        const dst = rec.stars[e.starIndex];
        const [dx, dy] = w2s(dst.x, dst.y);
        for (const l of (e.launchers || []).slice(0, 3)) {
          const src = rec.stars[l.starIndex];
          const [sx, sy] = w2s(src.x, src.y);
          drawArrow(sx, sy, dx, dy, "#34d399", 2, false, (e.sentShips || l.surplus) + " (" + l.eta + "t)");
        }
      }
    }
  }

  // Highlight reserve & launcher links for active (selected or hovered) target
  const focusIdx = selectedStar >= 0 ? selectedStar : hoveredStar;
  if (focusIdx >= 0 && oMap.has(focusIdx)) {
    const e = oMap.get(focusIdx);
    const dst = rec.stars[focusIdx];
    const [dx, dy] = w2s(dst.x, dst.y);
    for (const r of (e.reserveBreakdown || [])) {
      const rs = rec.stars[r.starIndex];
      const [rx, ry] = w2s(rs.x, rs.y);
      drawArrow(rx, ry, dx, dy, "#f87171", 1.8, true, "+" + r.ships + (r.isNebula ? " NEB" : ""));
    }
    for (const l of (e.launchers || [])) {
      const ls = rec.stars[l.starIndex];
      const [lx, ly] = w2s(ls.x, ls.y);
      drawArrow(lx, ly, dx, dy, "#38bdf8", 1.5, true, l.surplus + " (" + l.eta + "t)");
    }
  }

  // In-flight carriers
  if (showCarriers) {
    for (const c of (rec.carriers || [])) {
      if (c.orbitingIndex >= 0) continue;
      const [cx, cy] = w2s(c.x, c.y);
      const col = playerColor(rec, c.ownerIndex);
      if (c.destIndex >= 0 && c.destIndex < rec.stars.length) {
        const dst = rec.stars[c.destIndex];
        const [dx, dy] = w2s(dst.x, dst.y);
        ctx.save();
        ctx.strokeStyle = col;
        ctx.globalAlpha = 0.45;
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(dx, dy);
        ctx.stroke();
        ctx.restore();
      }
      ctx.save();
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.moveTo(cx, cy - 4);
      ctx.lineTo(cx + 4, cy + 3);
      ctx.lineTo(cx - 4, cy + 3);
      ctx.closePath();
      ctx.fill();
      if (c.ships != null && c.ships > 0) {
        ctx.font = "9px ui-monospace, monospace";
        ctx.fillStyle = "#cbd5e1";
        ctx.textAlign = "center";
        ctx.fillText(String(c.ships), cx, cy - 6);
      }
      ctx.restore();
    }
  }

  // Precompute orbiting carrier ship totals per star so visible star labels
  // reflect both garrison and orbiting carrier strength (e.g. "1+17").
  const orbitingShipsByStar = new Map();
  for (const c of (rec.carriers || [])) {
    if (c.orbitingIndex >= 0 && (c.ships || 0) > 0) {
      orbitingShipsByStar.set(
        c.orbitingIndex,
        (orbitingShipsByStar.get(c.orbitingIndex) || 0) + Math.floor(c.ships),
      );
    }
  }

  // Stars
  for (const s of rec.stars) {
    const [sx, sy] = w2s(s.x, s.y);
    if (sx < -40 || sx > cw + 40 || sy < -40 || sy > ch + 40) continue;
    const isMe = s.ownerIndex === rec.mySeatIndex;
    const col = playerColor(rec, s.ownerIndex);
    const dimmed = highlightPlayer >= 0 && s.ownerIndex !== highlightPlayer && !isMe;
    const infra = (s.economy || 0) + (s.industry || 0) + (s.science || 0);
    const radius = Math.max(4, Math.min(11, 4 + Math.sqrt(infra) * 0.9));

    ctx.save();
    if (dimmed) ctx.globalAlpha = 0.25;

    // Mode overlays
    if (mode === "desire" && !isMe && s.ownerIndex >= 0 && s.attackDesire != null && s.attackDesire > 0) {
      const frac = Math.min(1, s.attackDesire / maxDesire);
      ctx.fillStyle = "rgba(251, 146, 60, " + (0.15 + 0.55 * frac).toFixed(2) + ")";
      ctx.beginPath();
      ctx.arc(sx, sy, radius + 5 + 10 * frac, 0, Math.PI * 2);
      ctx.fill();
    }
    if (mode === "offense" && oMap.has(s.index)) {
      const e = oMap.get(s.index);
      const ringCol =
        e.outcome === "launched" || e.outcome === "launched_rear" || e.outcome === "launched_feint"
          ? "#34d399"
          : e.outcome === "skipped_insufficient_surplus" || e.outcome === "skipped_no_surplus"
            ? "#fbbf24"
            : e.outcome === "deferred_feint" || e.outcome === "deferred_schedule"
              ? "#f87171"
              : "#64748b";
      ctx.strokeStyle = ringCol;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(sx, sy, radius + 5, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (mode === "garrison" && isMe) {
      const orbShipsRing = orbitingShipsByStar.get(s.index) || 0;
      const curShipsRing = Math.floor(s.rawShips || 0) + orbShipsRing;
      const minGarRing = Math.max(Math.round(s.garrisonTarget || 0), Math.round(s.lockedShips || 0));
      let ringCol = null;
      if (s.isDoomed) {
        ringCol = "#f87171";
      } else if ((s.lockedShips || 0) > 0) {
        ringCol = "#60a5fa";
      } else if (minGarRing > 0) {
        ringCol = curShipsRing < minGarRing ? "#fbbf24" : "#34d399";
      }
      if (ringCol) {
        ctx.strokeStyle = ringCol;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(sx, sy, radius + 5, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // Star body
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(sx, sy, radius, 0, Math.PI * 2);
    ctx.fill();

    // Warp gate golden ring
    if (s.warpGate) {
      ctx.strokeStyle = "#fde047";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(sx, sy, radius + 2.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Selected / hovered highlight
    if (s.index === selectedStar || s.index === hoveredStar) {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx, sy, radius + 4.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Numeric label on star
    const orbShips = orbitingShipsByStar.get(s.index) || 0;
    let topText = "";
    let topColor = "#f8fafc";
    if (mode === "belief") {
      if (s.visibility === 1 && s.rawShips != null) {
        topText = orbShips > 0
          ? (Math.floor(s.rawShips) + "+" + orbShips)
          : String(Math.floor(s.rawShips));
        topColor = isMe ? "#bae6fd" : "#ffffff";
      } else if (s.ownerIndex >= 0 && s.believedShips != null) {
        topText = (s.visibility === 2 ? "?~" : "~") + Math.round(s.believedShips);
        topColor = s.isNebula || s.visibility === 2 ? "#e9d5ff" : "#94a3b8";
      }
    } else if (mode === "desire") {
      if (s.attackDesire != null && !isMe && s.ownerIndex >= 0) {
        topText = s.attackDesire.toFixed(2);
        topColor = "#fdba74";
      }
    } else if (mode === "offense") {
      if (oMap.has(s.index)) {
        const e = oMap.get(s.index);
        topText = e.req != null ? (e.cumAvailSurplus + "/" + e.req) : outcomeShort(e.outcome);
        topColor = e.outcome.startsWith("launched") ? "#6ee7b7" : "#fde68a";
      } else if (isMe && s.rawShips != null) {
        topText = orbShips > 0
          ? (Math.floor(s.rawShips) + "+" + orbShips)
          : String(Math.floor(s.rawShips));
        topColor = "#93c5fd";
      }
    } else if (mode === "garrison") {
      if (isMe) {
        const curShips = Math.floor(s.rawShips || 0) + orbShips;
        const minGar = Math.max(Math.round(s.garrisonTarget || 0), Math.round(s.lockedShips || 0));
        if (s.isDoomed) {
          topText = "DOOM (" + curShips + ")";
          topColor = "#f87171";
        } else if ((s.lockedShips || 0) > 0) {
          topText = curShips + "/" + minGar + "L";
          topColor = "#93c5fd";
        } else if (minGar > 0) {
          topText = curShips + "/" + minGar;
          topColor = curShips < minGar ? "#fde68a" : "#6ee7b7";
        } else {
          topText = curShips + "/0";
          topColor = "#94a3b8";
        }
      }
    }

    if (topText) {
      ctx.font = "bold 10px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillStyle = "rgba(11,16,32,0.8)";
      const tw = ctx.measureText(topText).width;
      ctx.fillRect(sx - tw / 2 - 2, sy - radius - 13, tw + 4, 12);
      ctx.fillStyle = topColor;
      ctx.fillText(topText, sx, sy - radius - 2);
    }

    if (showNames || s.index === selectedStar || s.index === hoveredStar) {
      ctx.font = "10px ui-sans-serif, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(s.name, sx, sy + radius + 3);
    }

    ctx.restore();
  }
}

function renderSidebar() {
  const rec = curRec();
  if (!rec) return;
  const oMap = offenseMap(rec);
  document.getElementById("metaInfo").textContent =
    "Margin=" + (rec.attackMargin != null ? rec.attackMargin.toFixed(2) : "default");

  // Player conservation table
  const pt = document.getElementById("playerTable");
  pt.innerHTML = "";
  for (const p of rec.players) {
    if (p.defeated) continue;
    const tr = document.createElement("tr");
    tr.className = "clickable" + (highlightPlayer === p.seatIndex ? " selected-row" : "");
    tr.innerHTML =
      "<td><span class='swatch' style='background:" + p.colour + "'></span>" +
      (p.isMe ? "<b>" + p.alias + " (ME)</b>" : p.alias) +
      (p.tier !== "SELF" && p.tier !== "HOSTILE" ? " <span class='muted'>(" + p.tier[0] + ")</span>" : "") + "</td>" +
      "<td>" + p.publicShips + "</td>" +
      "<td>" + p.visibleShips + "</td>" +
      "<td style='color:" + (p.unseenShips > 0 && !p.isMe ? "#e9d5ff;font-weight:700" : "#94a3b8") + "'>" + p.unseenShips + "</td>" +
      "<td>" + p.hiddenStarCount + "/" + p.nebulaStarCount + "</td>" +
      "<td>" + p.weapons + "/" + p.hyperspace + "/" + p.scanning + "</td>";
    tr.onclick = () => {
      highlightPlayer = highlightPlayer === p.seatIndex ? -1 : p.seatIndex;
      renderSidebar();
      draw();
    };
    pt.appendChild(tr);
  }

  // Precompute orbiting carriers per star for the offense table & star inspector
  const orbitingByStar = new Map();
  for (const c of (rec.carriers || [])) {
    if (c.orbitingIndex >= 0) {
      let arr = orbitingByStar.get(c.orbitingIndex);
      if (!arr) { arr = []; orbitingByStar.set(c.orbitingIndex, arr); }
      arr.push(c);
    }
  }

  // Offense sizing table
  const ot = document.getElementById("offenseTable");
  ot.innerHTML = "";
  const sortedOff = [...(rec.offenseTrace || [])].sort((a, b) => (b.score || 0) - (a.score || 0));
  document.getElementById("offenseCount").textContent = sortedOff.length + " evaluated";
  for (const e of sortedOff) {
    const tr = document.createElement("tr");
    tr.className = "clickable" + (selectedStar === e.starIndex ? " selected-row" : "");
    const visTag = e.isNebula ? "<span class='badge neb'>NEB</span>" : (VIS_SHORT[e.visibility ?? 1] || "?");
    const orbTotal = (orbitingByStar.get(e.starIndex) || []).reduce((acc, c) => acc + Math.floor(c.ships || 0), 0);
    const belVal = e.believedShips != null
      ? "~" + Math.round(e.believedShips)
      : (e.starShipsInShadow != null
          ? (orbTotal > 0 ? Math.round(e.starShipsInShadow) + "+" + orbTotal : Math.round(e.starShipsInShadow))
          : "?");
    tr.innerHTML =
      "<td>" + e.starName + "</td>" +
      "<td>" + visTag + "</td>" +
      "<td>" + belVal + "</td>" +
      "<td style='color:" + (e.extraEnemyReserves > 0 ? "#f87171;font-weight:700" : "#64748b") + "'>" + (e.extraEnemyReserves > 0 ? "+" + e.extraEnemyReserves : "0") + "</td>" +
      "<td>" + (e.req != null ? (e.cumAvailSurplus + "/" + e.req) : "-") + "</td>" +
      "<td><span class='badge " + outcomeBadgeClass(e.outcome) + "'>" + outcomeShort(e.outcome) + "</span></td>";
    tr.onclick = () => selectAndCenter(e.starIndex);
    ot.appendChild(tr);
  }

  // Selected star card
  const sd = document.getElementById("starDetails");
  if (selectedStar < 0 || selectedStar >= rec.stars.length) {
    sd.innerHTML = "<span class='muted'>Click any star on the map or in the tables below to inspect beliefs, reserves, and launch sizing.</span>";
    return;
  }
  const s = rec.stars[selectedStar];
  const owner = s.ownerIndex >= 0 ? rec.players[s.ownerIndex] : null;
  const off = oMap.get(s.index);
  const orbCarriers = orbitingByStar.get(s.index) || [];
  const orbShipsTotal = orbCarriers.reduce((acc, c) => acc + Math.floor(c.ships || 0), 0);
  let html = "<div style='margin-bottom:6px;display:flex;gap:6px;align-items:center;flex-wrap:wrap'>" +
    "<b style='font-size:14px'>" + s.name + "</b>" +
    (s.isNebula ? "<span class='badge neb'>NEBULA</span>" : "") +
    (s.isAsteroidField ? "<span class='badge warn'>ASTEROID +1</span>" : "") +
    (s.warpGate ? "<span class='badge good'>WARP GATE</span>" : "") +
    (s.hostileBorder ? "<span class='badge warn'>HOSTILE BORDER</span>" : "") +
    (s.isDoomed ? "<span class='badge bad'>DOOMED</span>" : "") +
    "<span class='badge'>" + (VIS_LABEL[s.visibility] || s.visibility) + "</span>" +
    "</div>";
  html += "<div class='kv'>" +
    "<div class='k'>Owner</div><div>" + (owner ? ("<span class='swatch' style='background:" + owner.colour + "'></span>" + owner.alias + " (" + owner.tier + ")") : "Unowned") + "</div>" +
    "<div class='k'>Raw / Believed Ships</div><div>" + (s.rawShips ?? "null") + (orbShipsTotal > 0 && s.rawShips != null ? (" + " + orbShipsTotal + " orb = <b>" + (Math.floor(s.rawShips) + orbShipsTotal) + "</b>") : "") + " / <b style='color:#e9d5ff'>" + (s.believedShips ?? "—") + "</b> (mem=" + s.memShips + ", seenTick=" + s.seenTick + ")</div>";
  if (orbCarriers.length > 0) {
    html += "<div class='k'>Orbiting Carriers</div><div>" +
      orbCarriers.map((c) => c.name + " (" + Math.floor(c.ships || 0) + ")").join(", ") +
      "</div>";
  }
  if (s.ownerIndex === rec.mySeatIndex) {
    const baseGar = s.garrisonTarget != null ? Math.round(s.garrisonTarget) : null;
    const lockSh = s.lockedShips != null ? Math.round(s.lockedShips) : null;
    const effMin = (baseGar != null || lockSh != null) ? Math.max(baseGar || 0, lockSh || 0) : null;
    const curTotal = s.rawShips != null ? (Math.floor(s.rawShips) + orbShipsTotal) : null;
    const delta = (effMin != null && curTotal != null) ? (curTotal - effMin) : null;
    const deltaHtml = delta == null ? "" : (delta >= 0
      ? (" (<span style='color:#6ee7b7'>+" + delta + " surplus</span>)")
      : (" (<span style='color:#fbbf24'>" + delta + " deficit</span>)"));
    html += "<div class='k'>Garrison / Lock</div><div>" +
      (effMin != null ? ("<b>min=" + effMin + "</b> (base=" + (baseGar ?? 0) + ", lock=" + (lockSh ?? 0) + ")" + deltaHtml) : "—") +
      "</div>";
  }
  html += "<div class='k'>Infra (E/I/S)</div><div>" + s.economy + " / " + s.industry + " / " + s.science + (s.believedIndustry != null ? " (belInd=" + s.believedIndustry + ")" : "") + "</div>" +
    "<div class='k'>Attack Desire</div><div>" + (s.attackDesire != null ? s.attackDesire.toFixed(3) : "—") + "</div>";

  if (rec.lookaheadWorlds && rec.lookaheadWorlds.length > 0 && s.visibility !== 1 && s.ownerIndex >= 0 && s.ownerIndex !== rec.mySeatIndex) {
    const wVals = rec.lookaheadWorlds.map((w) => "W" + w.worldIndex + ":" + (w.starShips[s.index] ?? "—")).join(", ");
    html += "<div class='k'>Search Worlds</div><div>" + wVals + "</div>";
  }
  html += "</div>";

  if (off) {
    html += "<hr style='border:none;border-top:1px solid var(--border);margin:8px 0' />";
    html += "<div class='kv'>" +
      "<div class='k'>Offense Outcome</div><div><span class='badge " + outcomeBadgeClass(off.outcome) + "'>" + off.outcome + "</span>" + (off.sentShips ? " (sent " + off.sentShips + ")" : "") + "</div>" +
      "<div class='k'>Score / Margin</div><div>" + off.score.toFixed(3) + " / " + off.effMargin.toFixed(2) + "x (minEta=" + (off.minEta ?? "—") + "t, tSync=" + (off.tSync ?? "—") + "t)</div>" +
      "<div class='k'>Req (Base → Final)</div><div>base1x=" + off.baseRequired + " → reqBase=" + (off.reqBase ?? "—") + " → <b>req=" + (off.req ?? "—") + "</b></div>" +
      "<div class='k'>Avail Surplus</div><div><b>" + off.cumAvailSurplus + "</b> across " + (off.launchers?.length || 0) + " launcher(s)</div>" +
      "<div class='k'>Enemy Reserves</div><div style='color:#f87171'><b>+" + off.extraEnemyReserves + "</b></div>" +
      "</div>";
    if (off.reserveBreakdown && off.reserveBreakdown.length > 0) {
      html += "<div style='margin-top:5px;font-size:11px'><span class='muted'>Reserve neighbors (red lines):</span> " +
        off.reserveBreakdown.map((r) => "<a href='#' style='color:#fca5a5' onclick='selectAndCenter(" + r.starIndex + ");return false'>" + r.starName + " (+" + r.ships + (r.isNebula ? " NEB" : "") + ")</a>").join(", ") + "</div>";
    }
    if (off.launchers && off.launchers.length > 0) {
      html += "<div style='margin-top:4px;font-size:11px'><span class='muted'>Launchers (cyan lines):</span> " +
        off.launchers.map((l) => "<a href='#' style='color:#7dd3fc' onclick='selectAndCenter(" + l.starIndex + ");return false'>" + l.starName + " (" + l.surplus + " sur, " + l.guard + " grd, " + l.eta + "t)</a>").join(", ") + "</div>";
    }
  }
  sd.innerHTML = html;
}

function selectAndCenter(idx) {
  const rec = curRec();
  if (!rec || idx < 0 || idx >= rec.stars.length) return;
  selectedStar = idx;
  camX = rec.stars[idx].x;
  camY = rec.stars[idx].y;
  renderSidebar();
  draw();
}
window.selectAndCenter = selectAndCenter;

function findStarAt(mx, my) {
  const rec = curRec();
  if (!rec) return -1;
  let best = -1, bestD = 16;
  for (const s of rec.stars) {
    const [sx, sy] = w2s(s.x, s.y);
    const d = Math.hypot(sx - mx, sy - my);
    if (d < bestD) { bestD = d; best = s.index; }
  }
  return best;
}

canvas.addEventListener("mousedown", (e) => {
  dragging = true; dragMoved = false; lastMX = e.offsetX; lastMY = e.offsetY;
});
window.addEventListener("mouseup", () => { dragging = false; });
canvas.addEventListener("mousemove", (e) => {
  if (dragging) {
    const dx = e.offsetX - lastMX, dy = e.offsetY - lastMY;
    if (Math.abs(dx) + Math.abs(dy) > 2) dragMoved = true;
    camX -= dx / camScale;
    camY -= dy / camScale;
    lastMX = e.offsetX; lastMY = e.offsetY;
    draw();
  } else {
    const hit = findStarAt(e.offsetX, e.offsetY);
    if (hit !== hoveredStar) { hoveredStar = hit; draw(); }
  }
});
canvas.addEventListener("click", (e) => {
  if (dragMoved) return;
  const hit = findStarAt(e.offsetX, e.offsetY);
  selectedStar = hit;
  renderSidebar();
  draw();
});
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const [wx, wy] = s2w(e.offsetX, e.offsetY);
  const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
  camScale *= factor;
  const [nx, ny] = s2w(e.offsetX, e.offsetY);
  camX += wx - nx;
  camY += wy - ny;
  draw();
}, { passive: false });

document.getElementById("modeBtns").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-mode]");
  if (!btn) return;
  mode = btn.dataset.mode;
  for (const b of document.querySelectorAll("#modeBtns button")) b.classList.toggle("active", b === btn);
  draw();
});
tickSelect.addEventListener("change", () => {
  recIdx = Number(tickSelect.value);
  renderSidebar();
  draw();
});
document.getElementById("prevTick").onclick = () => {
  if (recIdx > 0) { recIdx--; tickSelect.value = recIdx; renderSidebar(); draw(); }
};
document.getElementById("nextTick").onclick = () => {
  if (recIdx < RECORDS.length - 1) { recIdx++; tickSelect.value = recIdx; renderSidebar(); draw(); }
};
document.getElementById("resetView").onclick = () => { fitCamera(); draw(); };
document.getElementById("searchStar").addEventListener("keydown", (e) => {
  if (e.key !== "Enter") return;
  const q = e.target.value.trim().toLowerCase();
  if (!q) return;
  const rec = curRec();
  const found = rec.stars.find((s) => s.name.toLowerCase().includes(q));
  if (found) selectAndCenter(found.index);
});
for (const id of ["chkNeb", "chkArrows", "chkCarriers", "chkNames", "chkHs"]) {
  document.getElementById(id).addEventListener("change", draw);
}
window.addEventListener("resize", draw);

populateTickSelect();
fitCamera();
renderSidebar();
draw();
</script>
</body>
</html>
`;
}

if (require.main === module) {
    const argv = process.argv.slice(2);
    let traceFile = "";
    let outFile = "";
    let lastN: number | undefined;
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        if (a === "--out" && argv[i + 1]) {
            outFile = argv[++i];
        } else if (a === "--last" && argv[i + 1]) {
            lastN = Number(argv[++i]);
        } else if (a === "--help" || a === "-h") {
            console.log(
                "Usage: npx tsx server/sim/admiral/live/renderBeliefMap.ts <trace.jsonl> [--out belief_map.html] [--last N]",
            );
            process.exit(0);
        } else if (!a.startsWith("--") && !traceFile) {
            traceFile = a;
        }
    }
    if (!traceFile) {
        console.error(
            "Error: missing <trace.jsonl>. Usage: npx tsx server/sim/admiral/live/renderBeliefMap.ts <trace.jsonl> [--out belief_map.html]",
        );
        process.exit(1);
    }
    const content = fs.readFileSync(traceFile, "utf8");
    const records = parseDebugTraceJsonl(content, lastN);
    if (!records.length) {
        console.error(`No valid trace records found in ${traceFile}`);
        process.exit(1);
    }
    const targetOut =
        outFile ||
        path.join(
            path.dirname(traceFile),
            `${path.basename(traceFile, path.extname(traceFile))}_map.html`,
        );
    const html = renderBeliefMapHtml(records);
    fs.writeFileSync(targetOut, html, "utf8");
    console.log(
        `Rendered ${records.length} tick(s) (ticks ${records[0].tick}..${records[records.length - 1].tick}) -> ${targetOut}`,
    );
}
