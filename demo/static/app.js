const $ = id => document.getElementById(id);
const paths = {
  scan: 'M9 3H5a2 2 0 0 0-2 2v4m0 6v4a2 2 0 0 0 2 2h4m6 0h4a2 2 0 0 0 2-2v-4m0-6V5a2 2 0 0 0-2-2h-4M6 12h12',
  graph: 'M3 3v17h18M7 15l4-5 4 2 6-8M16 4h5v5',
  sun: 'M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19m0-14-1.5 1.5m-11 11L5 19M12 7a5 5 0 1 0 0 10 5 5 0 0 0 0-10Z',
  images: 'M6 4h14v14H6zM3 7v14h14M6 14l4-4 4 4 3-3 3 3M16 8h.1',
  arrow: 'M4 12h15m-6-6 6 6-6 6',
  x: 'M5 5l14 14M5 19 19 5',
  stack: 'M2 7l10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5',
  ls: 'M3 17 11 4m-2 15L17 6m-2 14 6-10',
  check: 'M4 12l5 5L20 6',
  warn: 'M12 7v6m0 4h.01M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20Z',
  expand: 'M14 4h6v6m0-6-7 7M4 14v6h6m-6 0 7-7'
};

function icon(key, size = 17) {
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none"
    stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"
    aria-hidden="true"><path d="${paths[key]}"/></svg>`;
}

document.querySelectorAll('[data-icon]').forEach(el => {
  el.outerHTML = icon(el.dataset.icon);
});

const levels = ['Aucun', 'Faible', 'Moyen', 'Fort'];
const conditions = ['reference', 'shading_0.3', 'shading_0.5', 'shading_0.7'];
const samples = {
  broken_large: ['Grande cassure', 'Cassure'],
  broken_small: ['Petite cassure', 'Éclat'],
  contamination: ['Contamination', 'Impureté'],
  good: ['Sans défaut', 'Saine']
};
const categories = {
  bottle: 'Bouteille',
  cable: 'Câble',
  capsule: 'Capsule',
  carpet: 'Tapis',
  grid: 'Grille',
  hazelnut: 'Noisette',
  leather: 'Cuir',
  metal_nut: 'Écrou',
  pill: 'Comprimé',
  screw: 'Vis',
  tile: 'Carreau',
  toothbrush: 'Brosse à dents',
  transistor: 'Transistor',
  wood: 'Bois',
  zipper: 'Fermeture éclair'
};
const cards = [
  { key: 'source', label: 'Image source', symbol: 'scan' },
  { key: 'pc', label: 'PatchCore', symbol: 'stack', version: 'STANDARD' },
  { key: 'ls', label: 'LightShift', symbol: 'ls', version: 'B2-b' }
];
const side = 224;
let views, results;
let level = 3;
let slot = 0;
let showReport = false;

const fr = (value, digits = 2) => value.toLocaleString('fr-FR', {
  minimumFractionDigits: digits, maximumFractionDigits: digits
});
const percent = value => fr(value) + ' %';
const difference = value => (value > 0 ? '+' : '') + fr(value) + ' pts';

const colors = [
  [39, 61, 149], [39, 127, 231], [62, 216, 231],
  [255, 227, 77], [255, 121, 44], [255, 48, 51]
];
const palette = Array.from({ length: 256 }, (_, index) => {
  const t = Math.min(4.999, index / 255 * 5);
  const i = Math.floor(t);
  return colors[i].map((c, k) => c + (colors[i + 1][k] - c) * (t - i));
});

function decode(encoded) {
  const raw = atob(encoded);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

function prepare(photo) {
  photo.im = decode(photo.im);
  photo.mask = decode(photo.mask);
  // Les deux cartes d’une même vue partagent l’échelle de couleurs.
  photo.low = Infinity;
  photo.high = -Infinity;
  for (const model of [photo.pc, photo.ls]) {
    model.map = new Uint16Array(decode(model.map).buffer);
    model.peak = 0;
    for (let i = 0; i < model.map.length; i++) {
      const value = model.map[i];
      if (value > model.map[model.peak]) model.peak = i;
      photo.low = Math.min(photo.low, value);
      photo.high = Math.max(photo.high, value);
    }
  }
}

function markPeak(ctx, index) {
  const x = index % side + 0.5;
  const y = Math.floor(index / side) + 0.5;
  ctx.beginPath();
  ctx.arc(x, y, 4.8, 0, Math.PI * 2);
  ctx.strokeStyle = '#061016b0';
  ctx.lineWidth = 2.7;
  ctx.stroke();
  ctx.strokeStyle = 'white';
  ctx.lineWidth = 1.2;
  ctx.stroke();
  ctx.fillStyle = '#fff';
  ctx.beginPath();
  ctx.arc(x, y, 1.05, 0, Math.PI * 2);
  ctx.fill();
}

function paint(canvas, photo, key = 'source', outline = false) {
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(side, side);
  const pixels = image.data;
  const model = photo[key];
  const { im, mask, low, high } = photo;
  const opacity = $('opacity').value / 100;
  for (let i = 0; i < side * side; i++) {
    const h = model ? (model.map[i] - low) / (high - low || 1) : 0;
    const intensity = Math.min(1, Math.pow(h, 1.55) * 1.15);
    const tint = palette[Math.round(255 * intensity)];
    const weight = model ? opacity * (0.15 + 0.85 * Math.min(1, intensity * 2.1)) : 0;
    const border = outline && mask[i] &&
      (!mask[i - 1] || !mask[i + 1] || !mask[i - side] || !mask[i + side]);
    for (let c = 0; c < 3; c++) {
      pixels[4 * i + c] = border ? 255 : im[3 * i + c] * (1 - weight) + tint[c] * weight;
    }
    pixels[4 * i + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
  if (model) markPeak(ctx, model.peak);
}

function scores({ score, threshold }, defect) {
  const detected = score > threshold;
  const verdict = detected
    ? (defect ? 'Défaut détecté' : 'Fausse alerte')
    : (defect ? 'Défaut manqué' : 'Conforme');
  const status = detected === defect ? '' : (detected ? 'false' : 'miss');
  return `<div class="grade">
      <div><small>Score</small><b>${fr(score, 3)}</b></div>
      <div><small>Seuil</small><b>${fr(threshold, 3)}</b></div>
    </div>
    <span class="tag ${status}">${icon(status ? 'warn' : 'check', 14)}${verdict}</span>`;
}

function repaint() {
  $('alpha').value = $('opacity').value + ' %';
  document.querySelectorAll('.stage canvas').forEach((canvas, i) => {
    paint(canvas, views[level].photos[slot], cards[i].key, $('mask').checked);
  });
}

function renderCards() {
  const photo = views[level].photos[slot];
  const [category, id] = photo.id.split('/');
  const defect = category !== 'good';
  $('mask').disabled = !defect;
  const annotation = `<div><small>Annotation MVTec AD</small><strong>${samples[category][0]}</strong></div>
    <span class="meta">224 × 224 px</span>`;
  $('cards').innerHTML = cards.map(({ key, label, symbol, version }) => `
    <article class="${key}">
      <div class="between bar">
        <h2>${icon(symbol, 19)}${label}</h2>
        <div class="row">
          <span class="meta">${version || 'Nº ' + id}</span>
          <button aria-label="Agrandir ${label}" class="zoom">${icon('expand', 15)}</button>
        </div>
      </div>
      <div class="stage"><canvas width="224" height="224" aria-label="${label}"></canvas></div>
      <div class="between foot">${key === 'source' ? annotation : scores(photo[key], defect)}</div>
    </article>`).join('');
  document.querySelectorAll('#cards article').forEach((article, i) => {
    const { key, label } = cards[i];
    const enlarge = () => {
      $('zoomTitle').textContent = label;
      $('zoomFoot').innerHTML = article.querySelector('.foot').innerHTML;
      paint($('zoom').querySelector('canvas'), photo, key, $('mask').checked);
      $('zoom').showModal();
    };
    article.querySelector('.zoom').onclick = enlarge;
    article.querySelector('.stage').onclick = enlarge;
  });
  repaint();
}

function renderGallery() {
  $('gallery').innerHTML = views[0].photos.map((photo, i) => {
    const [category, id] = photo.id.split('/');
    return `<button class="sample" aria-pressed="${slot === i}">
      <canvas width="224" height="224"></canvas>
      <span>${samples[category][1]}<small>Nº ${id}</small></span>
    </button>`;
  }).join('');
  const buttons = document.querySelectorAll('.sample');
  buttons.forEach((button, i) => {
    paint(button.querySelector('canvas'), views[0].photos[i]);
    button.onclick = () => {
      slot = i;
      buttons.forEach((el, j) => el.setAttribute('aria-pressed', j === slot));
      renderCards();
    };
  });
}

function numbers(metrics) {
  return `<div><span>PatchCore</span><strong>${percent(metrics.auroc_vanilla)}</strong></div>
    <div><span>LightShift</span><strong>${percent(metrics.auroc_b2b)}</strong></div>
    <div class="delta">
      <span>Écart</span>
      <strong class="${metrics.delta_auroc >= 0 ? 'teal' : ''}">${difference(metrics.delta_auroc)}</strong>
    </div>`;
}

function plot() {
  const x = i => 49 + 132 * i;
  const y = value => 14 + (100 - value) * 3.65;
  let svg = `<svg viewBox="0 0 490 160" role="img"
    aria-label="Évolution de l’AUROC des deux méthodes sur les bouteilles selon l’ombrage">`;
  for (const value of [70, 80, 90, 100]) {
    svg += `<path d="M46 ${y(value)}H468" stroke="#303a47"/>
      <text x="0" y="${y(value) + 4}">${value} %</text>`;
  }
  levels.forEach((label, i) => {
    svg += `<text x="${x(i)}" y="150" text-anchor="middle">${label}</text>`;
  });
  svg += `<path stroke="#435565" stroke-dasharray="4 3" d="M${x(level)} 6V129"/>`;
  for (const key of ['auroc_vanilla', 'auroc_b2b']) {
    const hue = key === 'auroc_b2b' ? '#54ebca' : '#a0b3d0';
    const points = views.map((view, i) => x(i) + ',' + y(view.metrics[key])).join(' ');
    svg += `<polyline points="${points}" stroke="${hue}" stroke-width="2.5" fill="none"/>`;
    views.forEach(({ metrics }, i) => {
      svg += `<circle r="${i === level ? 5.4 : 3.5}" cx="${x(i)}" cy="${y(metrics[key])}"
        fill="${hue}" stroke="#131920" stroke-width="1.5">
        <title>${levels[i]} · ${percent(metrics[key])}</title>
      </circle>`;
    });
  }
  return svg + '</svg>';
}

function renderReport() {
  updateComparison();
  $('lighting').textContent = level ? 'Ombrage ' + levels[level].toLowerCase() : 'Éclairage de référence';
  $('bottleStats').innerHTML = numbers(views[level].metrics);
  $('plot').innerHTML = plot();
  $('categoryRows').innerHTML = results
    .filter(row => row.condition === conditions[level])
    .map(row => `<tr>
      <td>${categories[row.category]}</td>
      <td>${percent(row.auroc_vanilla)}</td>
      <td>${percent(row.auroc_b2b)}</td>
      <td class="${row.delta_auroc > 0 ? 'teal' : ''}">${difference(row.delta_auroc)}</td>
      <td>${fr(100 * row.fpr_b2b, 1)} %</td>
      <td>${fr(100 * row.tpr_b2b, 1)} %</td>
    </tr>`).join('');
}

function refresh() {
  $('look').setAttribute('aria-pressed', !showReport);
  $('lab').setAttribute('aria-pressed', showReport);
  $('heading').textContent = showReport ? 'Suivi des expériences' : 'Inspection visuelle';
  $('scope').textContent = showReport ? 'SP5 · Graine 0' : 'Bouteilles';
  $('inspection').hidden = showReport;
  $('experiments').hidden = !showReport;
  document.querySelectorAll('.seg button').forEach((button, i) => {
    button.setAttribute('aria-pressed', level === i);
  });
  if (showReport) {
    renderReport();
  } else {
    renderCards();
    $('numbers').innerHTML = numbers(views[level].metrics);
  }
}

class MetricsError extends Error {}

async function get(path, options) {
  const response = await fetch('/api/' + path, options);
  if (!response.ok) {
    if (path === 'metrics') throw new MetricsError('Vérifiez le fichier des comparaisons appariées SP5.');
    throw new Error(`${path} (HTTP ${response.status})`);
  }
  return response.json();
}

let nextCheck, comparisons = {};

function updateComparison() {
  const url = comparisons[conditions[level]];
  $('compare').hidden = !url;
  if (url) $('compare').href = url;
  else $('compare').removeAttribute('href');
}

async function checkTracking() {
  clearTimeout(nextCheck);
  let url;
  try {
    const tracking = await get('mlflow', { signal: AbortSignal.timeout(5000) });
    url = tracking.url;
    comparisons = tracking.comparisons;
  } catch {
    url = null;
    comparisons = {};
  }
  const link = document.querySelector('header a.tracking');
  link.hidden = !url;
  if (url) link.href = url;
  else link.removeAttribute('href');
  updateComparison();
  document.querySelectorAll('.retry').forEach(button => {
    button.hidden = Boolean(url);
  });
  // La galerie démarre avant la création des tables et l’import dans MLflow.
  if (!url && performance.now() < 600_000) {
    nextCheck = setTimeout(checkTracking, 10_000);
  }
}

async function start() {
  [results, ...views] = await Promise.all([
    get('metrics'), ...levels.map((_, i) => get('views/' + i))
  ]);
  views.forEach((view, i) => {
    view.metrics = results.find(row => row.category === 'bottle' && row.condition === conditions[i]);
    if (!view.metrics) throw new MetricsError('Les résultats SP5 des bouteilles sont incomplets.');
    if (view.photos.length !== 4) throw new Error('Export incomplet');
    view.photos.forEach(prepare);
  });

  $('levels').innerHTML = levels.map((label, i) => {
    const title = i ? 'Ombrage ' + [0, 30, 50, 70][i] + ' %' : 'Référence';
    return `<button title="${title}">${label}</button>`;
  }).join('');
  document.querySelectorAll('.seg button').forEach((button, i) => {
    button.onclick = () => {
      level = i;
      refresh();
    };
  });
  $('look').onclick = () => {
    showReport = false;
    refresh();
  };
  $('lab').onclick = $('more').onclick = () => {
    showReport = true;
    refresh();
    checkTracking();
    scrollTo(0, 0);
  };
  $('mask').onchange = repaint;
  $('opacity').oninput = repaint;
  $('zoom').querySelector('.close').onclick = () => $('zoom').close();
  $('zoom').onclick = event => {
    if (event.target === $('zoom')) $('zoom').close();
  };
  renderGallery();
  refresh();
  $('notice').hidden = true;
}

document.querySelectorAll('.retry').forEach(button => {
  button.onclick = checkTracking;
});
checkTracking();
start().catch(error => {
  console.error(error);
  $('notice').textContent = error instanceof MetricsError
    ? error.message
    : 'Données indisponibles. Relancez python -m demo.export puis rechargez la page.';
});
