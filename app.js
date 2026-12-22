// ============================================================
// Simulateur Assurance Vie — application
// ============================================================

// -------- State --------
const DEFAULTS = {
  startingAmount: 1000,
  contributionAmount: 500,
  frequency: 'mensuelle', // mensuelle | trimestrielle | semestrielle | annuelle
  years: 10,
  age: 25,
  retirementAge: 64,      // âge légal de la retraite en France (réforme 2023)
  grossReturn: 0.075,     // Yomoni Profil 10 — Risky, 100% ETF
  fees: 0.016,
  volatility: 0.15,
  inflation: 0,
  goal: { enabled: false, amount: 0 },
  compare: 'none',        // none | noFees | double | half
  indexation: false,      // versements indexés +2 %/an
  fiscal: false,          // afficher la valeur nette de flat tax
};

const state = { ...DEFAULTS, goal: { ...DEFAULTS.goal } };

const freqToAnnual = { mensuelle: 12, trimestrielle: 4, semestrielle: 2, annuelle: 1 };
const freqLabel = { mensuelle: '€/mois', trimestrielle: '€/trim', semestrielle: '€/sem', annuelle: '€/an' };

const COMPARE_LABELS = {
  none: 'Aucune comparaison',
  noFees: 'Sans frais (0 %)',
  double: 'Versement ×2',
  half: 'Versement ÷2',
};

const FLAT_TAX = 0.30;        // PFU sur les gains
const TAX_FREE_YEARS = 8;     // abattement après 8 ans de détention
const WITHDRAWAL_RATE = 0.04; // taux de retrait soutenable pour la rente

// -------- Persistance (localStorage) --------
const STORAGE_KEY = 'insurance-sim-v1';

function saveState() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch (e) { /* stockage indisponible */ }
}

function loadState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    for (const key of Object.keys(DEFAULTS)) {
      if (saved[key] !== undefined) state[key] = saved[key];
    }
    if (typeof state.goal !== 'object' || state.goal === null) state.goal = { ...DEFAULTS.goal };
  } catch (e) { /* données corrompues : on garde les défauts */ }
}

// -------- Partage par URL (hash) --------
const URL_KEYS = {
  c: 'startingAmount', v: 'contributionAmount', f: 'frequency', y: 'years',
  a: 'age', g: 'goalAmount', ge: 'goalEnabled', cmp: 'compare',
  inf: 'inflation', idx: 'indexation', fis: 'fiscal',
  gr: 'grossReturn', fe: 'fees', vol: 'volatility',
};

function loadFromHash() {
  const hash = location.hash.replace(/^#/, '');
  if (!hash) return;
  const params = new URLSearchParams(hash);
  for (const [short, key] of Object.entries(URL_KEYS)) {
    const raw = params.get(short);
    if (raw === null) continue;
    const num = parseFloat(raw);
    switch (key) {
      case 'frequency':
        if (freqToAnnual[raw]) state.frequency = raw;
        break;
      case 'compare':
        if (COMPARE_LABELS[raw]) state.compare = raw;
        break;
      case 'goalEnabled':
        state.goal.enabled = raw === '1';
        break;
      case 'goalAmount':
        state.goal.amount = isFinite(num) && num >= 0 ? Math.round(num) : 0;
        break;
      case 'inflation':
        state.inflation = raw === '1' ? 0.02 : 0;
        break;
      case 'indexation':
      case 'fiscal':
        state[key] = raw === '1';
        break;
      default:
        if (isFinite(num) && num >= 0) state[key] = num;
    }
  }
}

function updateHash() {
  const params = new URLSearchParams();
  params.set('c', state.startingAmount);
  params.set('v', state.contributionAmount);
  params.set('f', state.frequency);
  params.set('y', state.years);
  params.set('a', state.age);
  params.set('g', state.goal.amount);
  params.set('ge', state.goal.enabled ? '1' : '0');
  params.set('cmp', state.compare);
  params.set('inf', state.inflation > 0 ? '1' : '0');
  params.set('idx', state.indexation ? '1' : '0');
  params.set('fis', state.fiscal ? '1' : '0');
  params.set('gr', state.grossReturn);
  params.set('fe', state.fees);
  params.set('vol', state.volatility);
  history.replaceState(null, '', '#' + params.toString());
}

// -------- Monte Carlo (seeded, reproducible) --------
const MC_PATHS = 2000;
const MC_SEED = 42;
const MC_MAX_T = 60;

// mulberry32 PRNG
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Box-Muller transform
function makeGaussian(rng) {
  let spare = null;
  return function () {
    if (spare !== null) { const v = spare; spare = null; return v; }
    let u = 0, v = 0;
    while (u === 0) u = rng();
    v = rng();
    const mag = Math.sqrt(-2 * Math.log(u));
    spare = mag * Math.sin(2 * Math.PI * v);
    return mag * Math.cos(2 * Math.PI * v);
  };
}

function percentile(sorted, p) {
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

// Génère les trajectoires et retourne les percentiles pour chaque année 1..T.
// Les chemins sont simulés une seule fois (optimisation ×T par rapport à un
// recalcul complet à chaque année).
function monteCarloPaths(V0, contrib, freq, T, r, sigma, indexation) {
  const annualContrib = contrib * freqToAnnual[freq];
  const rng = mulberry32(MC_SEED);
  const gauss = makeGaussian(rng);
  const drift = r - 0.5 * sigma * sigma;

  const byYear = [];
  for (let t = 0; t <= T; t++) byYear.push(new Array(MC_PATHS));

  for (let i = 0; i < MC_PATHS; i++) {
    let V = V0;
    let contribT = annualContrib;
    for (let t = 1; t <= T; t++) {
      V = V * Math.exp(drift + sigma * gauss()) + contribT;
      byYear[t][i] = V;
      if (indexation) contribT *= 1.02;
    }
  }

  const result = [];
  for (let t = 1; t <= T; t++) {
    const sorted = byYear[t].sort((a, b) => a - b);
    result.push({
      p5: percentile(sorted, 0.05),
      p20: percentile(sorted, 0.20),
      p80: percentile(sorted, 0.80),
      p95: percentile(sorted, 0.95),
      sorted,
    });
  }
  return result;
}

// -------- Simulation --------
function simulate(opts) {
  const o = Object.assign({
    startingAmount: state.startingAmount,
    contributionAmount: state.contributionAmount,
    frequency: state.frequency,
    fees: state.fees,
    indexation: state.indexation,
  }, opts || {});

  const r = state.grossReturn - o.fees;           // net annual return
  const sigma = state.volatility;
  const annualContrib = o.contributionAmount * freqToAnnual[o.frequency];
  const T = state.years;
  const infl = state.inflation;

  const mc = T >= 1 ? monteCarloPaths(o.startingAmount, o.contributionAmount, o.frequency, T, r, sigma, o.indexation) : [];

  const series = [];
  for (let t = 0; t <= T; t++) {
    // Valeur attendue : si indexation, somme des versements croissants de +2 %/an
    let expected;
    if (o.indexation && annualContrib > 0) {
      // somme_{k=1..t} C * 1.02^(k-1) * (1+r)^(t-k)
      let sum = 0;
      for (let k = 1; k <= t; k++) sum += annualContrib * Math.pow(1.02, k - 1) * Math.pow(1 + r, t - k);
      expected = o.startingAmount * Math.pow(1 + r, t) + sum;
    } else {
      expected = expectedValue(o.startingAmount, annualContrib, r, t);
    }

    // Apports cumulés (avec indexation éventuelle)
    let totalInvested = o.startingAmount;
    if (o.indexation) {
      for (let k = 1; k <= t; k++) totalInvested += annualContrib * Math.pow(1.02, k - 1);
    } else {
      totalInvested += annualContrib * t;
    }

    let point;
    if (t === 0) {
      point = { p5: o.startingAmount, p20: o.startingAmount, p80: o.startingAmount, p95: o.startingAmount, probGoal: null };
    } else {
      const m = mc[t - 1];
      point = {
        p5: m.p5, p20: m.p20, p80: m.p80, p95: m.p95,
        probGoal: state.goal.enabled && state.goal.amount > 0
          ? m.sorted.filter(v => v >= state.goal.amount).length / MC_PATHS
          : null,
      };
    }

    // Inflation : pouvoir d'achat actuel
    const deflator = Math.pow(1 + infl, t);
    const scale = (v) => v / deflator;

    series.push({
      t,
      year: new Date().getFullYear() + t,
      apports: totalInvested,
      expected: scale(expected),
      p5: scale(point.p5),
      p20: scale(point.p20),
      p80: scale(point.p80),
      p95: scale(point.p95),
      probGoal: point.probGoal,
    });
  }
  return series;
}

// Valeur attendue déterministe (versements en fin de période)
function expectedValue(V0, annualContrib, r, t) {
  if (r === 0) return V0 + annualContrib * t;
  return V0 * Math.pow(1 + r, t) + annualContrib * (Math.pow(1 + r, t) - 1) / r;
}

// -------- Formatting --------
const fmtEUR = new Intl.NumberFormat('fr-FR', { style: 'currency', currency: 'EUR', maximumFractionDigits: 0 });
const fmtNum = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 0 });

function fmtK(v) {
  if (v >= 1e6) {
    const m = v / 1e6;
    return (m >= 10 ? Math.round(m) : Math.round(m * 10) / 10).toString().replace('.', ',') + ' M€';
  }
  if (v >= 1000) return Math.round(v / 1000) + 'k€';
  return Math.round(v) + '€';
}

// -------- Thème (pour les couleurs du graphique) --------
function isDark() {
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
}

function chartColors() {
  const dark = isDark();
  return {
    grid: dark ? 'rgba(255,255,255,0.1)' : 'rgba(0,0,0,0.08)',
    tick: dark ? 'rgba(255,255,255,0.6)' : 'rgba(0,0,0,0.55)',
    median: dark ? 'rgba(240,238,233,0.85)' : 'rgba(20,20,20,0.75)',
    def: 'rgba(245, 197, 66, 0.92)',
    exp: 'rgba(156, 199, 232, 0.92)',
    fav: 'rgba(61, 107, 135, 0.88)',
    compare: 'rgba(220, 110, 140, 0.95)',
    goal: 'rgba(80, 190, 130, 0.95)',
  };
}

// -------- Chart --------
let chart;
let chartReady = false;

function buildChart(series, seriesB) {
  const wrap = document.getElementById('chartWrap');
  const fallback = document.getElementById('chartFallback');

  if (typeof Chart === 'undefined') {
    wrap.style.display = 'none';
    fallback.classList.add('visible');
    return;
  }

  const ctx = document.getElementById('chart').getContext('2d');
  const colors = chartColors();
  const labels = series.map(s => s.t === 0 ? "Aujourd'hui" : (s.t === series.length - 1 ? String(s.year) : ''));

  const datasets = [
    {
      label: '_p5',
      data: series.map(s => s.p5),
      backgroundColor: 'transparent',
      borderColor: 'transparent',
      pointRadius: 0,
      fill: 'origin',
      tension: 0.35,
    },
    {
      label: 'Défavorable',
      data: series.map(s => s.p20),
      backgroundColor: colors.def,
      borderColor: 'transparent',
      pointRadius: 0,
      fill: '-1',
      tension: 0.35,
    },
    {
      label: 'Attendu',
      data: series.map(s => s.p80),
      backgroundColor: colors.exp,
      borderColor: 'transparent',
      pointRadius: 0,
      fill: '-1',
      tension: 0.35,
    },
    {
      label: 'Favorable',
      data: series.map(s => s.p95),
      backgroundColor: colors.fav,
      borderColor: 'transparent',
      pointRadius: 0,
      fill: '-1',
      tension: 0.35,
    },
    {
      label: 'Médiane attendue',
      data: series.map(s => s.expected),
      borderColor: colors.median,
      backgroundColor: 'transparent',
      borderWidth: 2.5,
      borderDash: [6, 5],
      pointRadius: 0,
      fill: false,
      tension: 0.35,
    },
  ];

  if (seriesB) {
    datasets.push({
      label: 'Comparaison',
      data: seriesB.map(s => s.expected),
      borderColor: colors.compare,
      backgroundColor: 'transparent',
      borderWidth: 2,
      borderDash: [3, 4],
      pointRadius: 0,
      fill: false,
      tension: 0.35,
    });
  }

  if (state.goal.enabled && state.goal.amount > 0) {
    datasets.push({
      label: 'Objectif',
      data: series.map(() => state.goal.amount),
      borderColor: colors.goal,
      backgroundColor: 'transparent',
      borderWidth: 2,
      borderDash: [8, 4],
      pointRadius: 0,
      fill: false,
    });
  }

  const config = {
    type: 'line',
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: 'rgba(20, 20, 30, 0.92)',
          titleColor: '#fff',
          bodyColor: '#fff',
          padding: 12,
          cornerRadius: 10,
          displayColors: true,
          filter: (item) => item.dataset.label !== '_p5',
          callbacks: {
            title: (items) => {
              const idx = items[0].dataIndex;
              return series[idx].t === 0 ? "Aujourd'hui" : `En ${series[idx].year}`;
            },
            label: (item) => {
              const idx = item.dataIndex;
              const s = series[idx];
              if (item.dataset.label === 'Favorable')      return ` Favorable : ${fmtEUR.format(s.p80)} → ${fmtEUR.format(s.p95)}`;
              if (item.dataset.label === 'Attendu')        return ` Attendu : ${fmtEUR.format(s.p20)} → ${fmtEUR.format(s.p80)}`;
              if (item.dataset.label === 'Défavorable')    return ` Défavorable : ${fmtEUR.format(s.p5)} → ${fmtEUR.format(s.p20)}`;
              if (item.dataset.label === 'Médiane attendue') return ` Médiane : ${fmtEUR.format(s.expected)}`;
              if (item.dataset.label === 'Objectif')       return ` Objectif : ${fmtEUR.format(state.goal.amount)}`;
              if (item.dataset.label === 'Comparaison')    return ` ${COMPARE_LABELS[state.compare]} : ${fmtEUR.format(seriesB[idx].expected)}`;
              return null;
            },
            afterBody: (items) => {
              const idx = items[0].dataIndex;
              const lines = [`Apports : ${fmtEUR.format(series[idx].apports)}`];
              if (state.goal.enabled && series[idx].probGoal !== null) {
                lines.push(`Probabilité d'atteindre l'objectif : ${Math.round(series[idx].probGoal * 100)} %`);
              }
              return lines;
            },
          },
        },
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: {
            color: colors.tick,
            font: { family: 'Inter', size: 12 },
            maxRotation: 0,
            autoSkip: false,
            callback: function (val, index) {
              if (index === 0) return "Aujourd'hui";
              if (index === series.length - 1) return String(series[series.length - 1].year);
              return '';
            },
          },
          border: { display: false },
        },
        y: {
          beginAtZero: true,
          grid: { color: colors.grid, drawBorder: false, borderDash: [4, 4] },
          border: { display: false },
          ticks: {
            color: colors.tick,
            font: { family: 'Inter', size: 12 },
            callback: (v) => fmtK(v),
          },
        },
      },
      onClick: (evt) => {
        const xScale = chart.scales.x;
        const canvasPos = Chart.helpers.getRelativePosition(evt, chart);
        const idx = Math.round(xScale.getValueForPixel(canvasPos.x));
        if (idx >= 0 && idx < series.length) {
          state.years = idx === 0 ? 1 : idx;
          if (state.years < 1) state.years = 1;
          openProjectionModal();
        }
      },
    },
  };

  if (chart) chart.destroy();
  chart = new Chart(ctx, config);
  chartReady = true;
}

// -------- Export PNG --------
function exportPNG() {
  if (!chart) return;
  const link = document.createElement('a');
  link.download = 'simulation-assurance-vie.png';
  link.href = chart.toBase64Image('image/png', 1);
  link.click();
}

// -------- Render --------
function render() {
  const series = simulate();
  const seriesB = state.compare !== 'none' ? simulate(compareOverrides()) : null;
  const last = series[series.length - 1];

  // Valeur nette de fiscalité (flat tax 30 % sur les gains, après 8 ans)
  const gains = Math.max(0, last.expected - last.apports);
  const netValue = state.fiscal ? last.expected - gains * FLAT_TAX : null;

  // Summary
  document.getElementById('amountExpected').textContent = fmtEUR.format(last.expected);
  document.getElementById('yearLabel').textContent = String(last.year);
  document.getElementById('apportsVal').textContent = fmtEUR.format(last.apports);

  // Sous-ligne : fiscalité, inflation, objectif, rente, comparaison
  const subParts = [];
  if (state.fiscal) {
    subParts.push(`net de flat tax (30 % sur les gains, contrat > 8 ans) : ${fmtEUR.format(netValue)}`);
  }
  if (state.inflation > 0) subParts.push('en euros constants d’aujourd’hui (inflation 2 %/an)');
  if (state.goal.enabled && state.goal.amount > 0 && last.probGoal !== null) {
    subParts.push(`probabilité d’atteindre ${fmtEUR.format(state.goal.amount)} : ${Math.round(last.probGoal * 100)} %`);
  }
  if (state.age < state.retirementAge) {
    const rente = last.expected * WITHDRAWAL_RATE / 12;
    subParts.push(`rente estimée à la retraite (${state.retirementAge} ans) : ${fmtEUR.format(rente)}/mois`);
  }
  if (seriesB) {
    const lastB = seriesB[seriesB.length - 1];
    const delta = last.expected - lastB.expected;
    subParts.push(`${COMPARE_LABELS[state.compare]} : ${fmtEUR.format(lastB.expected)} (${delta >= 0 ? '+' : '−'}${fmtEUR.format(Math.abs(delta))})`);
  }
  document.getElementById('subLine').textContent = subParts.join(' · ');

  // Legend ranges
  document.getElementById('rangeDef').textContent = `${fmtK(last.p5)} – ${fmtK(last.p20)}`;
  document.getElementById('rangeExp').textContent = `${fmtK(last.p20)} – ${fmtK(last.p80)}`;
  document.getElementById('rangeFav').textContent = `${fmtK(last.p80)} – ${fmtK(last.p95)}`;

  // Inputs
  document.getElementById('capitalValue').textContent = fmtNum.format(state.startingAmount);
  document.getElementById('versementValue').textContent = fmtNum.format(state.contributionAmount);
  document.getElementById('versementUnit').textContent = freqLabel[state.frequency] + (state.indexation ? ' (+2 %/an)' : '');
  document.getElementById('ageValue').textContent = state.age;
  document.getElementById('goalValue').textContent = state.goal.enabled && state.goal.amount > 0 ? fmtNum.format(state.goal.amount) : '—';
  document.getElementById('goalUnit').textContent = state.goal.enabled && state.goal.amount > 0 ? '€' : '';
  document.getElementById('compareValue').textContent = COMPARE_LABELS[state.compare];
  document.getElementById('hypValue').textContent =
    `${(state.grossReturn * 100).toFixed(1).replace('.', ',')} % brut · ${(state.fees * 100).toFixed(1).replace('.', ',')} % frais`;

  // Tableau de données alternatif (lecteurs d'écran)
  const table = document.getElementById('dataTable');
  if (table) {
    const rows = series.filter(s => s.t % 5 === 0 || s.t === series.length - 1).map(s =>
      `<tr><th scope="row">${s.t === 0 ? "Aujourd'hui" : s.year}</th><td>${fmtEUR.format(s.expected)}</td><td>${fmtEUR.format(s.p5)} – ${fmtEUR.format(s.p95)}</td><td>${fmtEUR.format(s.apports)}</td></tr>`
    ).join('');
    table.innerHTML = `<caption>Projection par année : médiane attendue, intervalle P5-P95 et apports cumulés</caption>
      <thead><tr><th scope="col">Année</th><th scope="col">Médiane</th><th scope="col">Intervalle</th><th scope="col">Apports</th></tr></thead>
      <tbody>${rows}</tbody>`;
  }

  // Chart
  buildChart(series, seriesB);

  saveState();
  updateHash();
}

function compareOverrides() {
  switch (state.compare) {
    case 'noFees': return { fees: 0 };
    case 'double': return { contributionAmount: state.contributionAmount * 2 };
    case 'half': return { contributionAmount: state.contributionAmount / 2 };
    default: return {};
  }
}

// -------- Modal helpers (avec focus trap) --------
let lastFocused = null;

function openModal(id) {
  lastFocused = document.activeElement;
  const overlay = document.getElementById(id);
  overlay.classList.add('open');
  const focusable = overlay.querySelector('input, button:not(.close)') || overlay.querySelector('button');
  if (focusable) focusable.focus();
}

function closeModal(id) {
  document.getElementById(id).classList.remove('open');
  if (lastFocused) { lastFocused.focus(); lastFocused = null; }
}

// Focus trap : Tab reste dans la modale ouverte
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Tab') return;
  const open = document.querySelector('.modal-overlay.open .modal');
  if (!open) return;
  const focusables = Array.from(open.querySelectorAll('button, input, [tabindex]:not([tabindex="-1"])'))
    .filter(el => !el.disabled && el.offsetParent !== null);
  if (focusables.length === 0) return;
  const first = focusables[0], last = focusables[focusables.length - 1];
  if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
});

function showError(id, msg) {
  const el = document.getElementById(id);
  el.textContent = msg;
  el.classList.toggle('visible', !!msg);
}

// -------- Age modal --------
let ageDraft = state.age;

function updateAgePreview() {
  const yearsToRetirement = Math.max(0, state.retirementAge - ageDraft);
  document.getElementById('retirementPreview').textContent = state.retirementAge;
  document.getElementById('retirementYears').textContent = yearsToRetirement;
}

function renderAgeModal() {
  document.getElementById('ageAmount').value = ageDraft;
  updateAgePreview();
}

document.getElementById('ageTile').addEventListener('click', () => {
  ageDraft = state.age;
  showError('ageError', '');
  renderAgeModal();
  openModal('ageModal');
});
document.getElementById('closeAge').addEventListener('click', () => closeModal('ageModal'));
document.getElementById('ageAmount').addEventListener('input', (e) => {
  const v = parseInt(e.target.value, 10);
  if (!isNaN(v)) {
    ageDraft = v;
    updateAgePreview();
  }
});
document.getElementById('ageAmount').addEventListener('blur', (e) => {
  const v = parseInt(e.target.value, 10);
  ageDraft = isNaN(v) ? state.age : Math.min(80, Math.max(18, v));
  document.getElementById('ageAmount').value = ageDraft;
  updateAgePreview();
});
document.getElementById('agePlus').addEventListener('click', () => {
  ageDraft = Math.min(80, ageDraft + 1);
  renderAgeModal();
});
document.getElementById('ageMinus').addEventListener('click', () => {
  ageDraft = Math.max(18, ageDraft - 1);
  renderAgeModal();
});
document.getElementById('ageUpdate').addEventListener('click', () => {
  const v = parseInt(document.getElementById('ageAmount').value, 10);
  if (isNaN(v) || v < 18 || v > 80) {
    showError('ageError', 'Veuillez saisir un âge entre 18 et 80 ans.');
    return;
  }
  state.age = v;
  closeModal('ageModal');
  render();
});

// -------- Projection modal --------
function getProjPresets() {
  return [
    { years: 5,  label: 'Dans 5 ans' },
    { years: 10, label: 'Dans 10 ans' },
    { years: 30, label: 'Dans 30 ans' },
    { years: Math.max(1, state.retirementAge - state.age), label: 'Âge légal de la retraite' },
  ];
}

const PROJ_MIN_YEARS = 1;
const PROJ_MAX_YEARS = 60;

let projDraft = { selected: 'custom', years: state.years };

function renderProjOptions() {
  const container = document.getElementById('projOptions');
  container.innerHTML = '';
  getProjPresets().forEach((p, i) => {
    const el = document.createElement('div');
    const key = `preset-${i}`;
    const isSelected = projDraft.selected === key;
    el.className = 'proj-option' + (isSelected ? ' selected' : '');
    el.innerHTML = `
      <div class="radio"></div>
      <div class="titles">
        <div class="t">${p.label}</div>
        <div class="s">Vous aurez ${state.age + p.years} ans</div>
      </div>`;
    el.addEventListener('click', () => {
      projDraft = { selected: key, years: p.years };
      renderProjOptions();
    });
    container.appendChild(el);
  });

  // Custom slider
  const custom = document.createElement('div');
  const isCustom = projDraft.selected === 'custom';
  custom.className = 'proj-option custom-option' + (isCustom ? ' selected' : '');
  custom.innerHTML = `
    <div class="radio"></div>
    <div class="titles" style="width:100%;">
      <div class="t">Choisissez l'année</div>
      <div class="s" id="projCustomDesc"></div>
      <div class="slider-wrap">
        <input type="range" id="projSlider" min="${PROJ_MIN_YEARS}" max="${PROJ_MAX_YEARS}" value="${projDraft.years}" aria-label="Nombre d'années de projection" />
      </div>
    </div>`;
  custom.addEventListener('click', (e) => {
    if (e.target.tagName.toLowerCase() === 'input') return;
    projDraft.selected = 'custom';
    renderProjOptions();
  });
  container.appendChild(custom);

  const slider = document.getElementById('projSlider');
  // Mise à jour ciblée sans re-rendu : le slider garde le focus et le drag.
  const syncCustom = () => {
    projDraft.selected = 'custom';
    projDraft.years = parseInt(slider.value, 10);
    document.getElementById('projCustomDesc').textContent =
      `Vous aurez ${state.age + projDraft.years} ans — dans ${projDraft.years} ans (${new Date().getFullYear() + projDraft.years})`;
    const pct = ((projDraft.years - PROJ_MIN_YEARS) / (PROJ_MAX_YEARS - PROJ_MIN_YEARS)) * 100;
    slider.style.setProperty('--pct', pct + '%');
    container.querySelectorAll('.proj-option').forEach((el, i) => {
      el.classList.toggle('selected', i === container.children.length - 1);
    });
  };
  slider.addEventListener('input', syncCustom);
  syncCustom();
}

function openProjectionModal() {
  projDraft = { selected: 'custom', years: state.years };
  renderProjOptions();
  openModal('projectionModal');
}

document.getElementById('yearBtn').addEventListener('click', openProjectionModal);
document.getElementById('closeProjection').addEventListener('click', () => closeModal('projectionModal'));
document.getElementById('projUpdate').addEventListener('click', () => {
  state.years = Math.max(PROJ_MIN_YEARS, Math.min(PROJ_MAX_YEARS, projDraft.years));
  closeModal('projectionModal');
  render();
});

// -------- Versement modal --------
let verDraft = { amount: state.contributionAmount, frequency: state.frequency };

function renderVerModal() {
  document.getElementById('verAmount').value = verDraft.amount;
  document.querySelectorAll('#freqPills .pill').forEach(p => {
    p.classList.toggle('active', p.dataset.freq === verDraft.frequency);
  });
  const sw = document.getElementById('verIndexSwitch');
  sw.classList.toggle('on', state.indexation);
  sw.setAttribute('aria-checked', String(state.indexation));
}

document.getElementById('versementTile').addEventListener('click', () => {
  verDraft = { amount: state.contributionAmount, frequency: state.frequency };
  showError('verError', '');
  renderVerModal();
  openModal('versementModal');
});
document.getElementById('closeVersement').addEventListener('click', () => closeModal('versementModal'));

document.getElementById('verAmount').addEventListener('input', (e) => {
  verDraft.amount = Math.max(0, parseInt(e.target.value || '0', 10));
});
document.getElementById('verPlus').addEventListener('click', () => {
  verDraft.amount = Math.max(0, (verDraft.amount || 0) + 50);
  renderVerModal();
});
document.getElementById('verMinus').addEventListener('click', () => {
  verDraft.amount = Math.max(0, (verDraft.amount || 0) - 50);
  renderVerModal();
});
document.querySelectorAll('#freqPills .pill').forEach(p => {
  p.addEventListener('click', () => {
    verDraft.frequency = p.dataset.freq;
    renderVerModal();
  });
});
document.getElementById('verIndexRow').addEventListener('click', (e) => {
  if (e.target.closest('.switch')) return;
  state.indexation = !state.indexation;
  renderVerModal();
});
document.getElementById('verIndexSwitch').addEventListener('click', () => {
  state.indexation = !state.indexation;
  renderVerModal();
});
document.getElementById('verUpdate').addEventListener('click', () => {
  const raw = document.getElementById('verAmount').value;
  const v = parseInt(raw, 10);
  if (raw === '' || isNaN(v) || v < 0) {
    showError('verError', 'Veuillez saisir un montant valide (0 ou plus).');
    return;
  }
  state.contributionAmount = v;
  state.frequency = verDraft.frequency;
  closeModal('versementModal');
  render();
});

// -------- Capital modal --------
let capDraft = state.startingAmount;

function renderCapModal() {
  document.getElementById('capAmount').value = capDraft;
}

document.getElementById('capitalTile').addEventListener('click', () => {
  capDraft = state.startingAmount;
  showError('capError', '');
  renderCapModal();
  openModal('capitalModal');
});
document.getElementById('closeCapital').addEventListener('click', () => closeModal('capitalModal'));
document.getElementById('capAmount').addEventListener('input', (e) => {
  capDraft = Math.max(0, parseInt(e.target.value || '0', 10));
});
document.getElementById('capPlus').addEventListener('click', () => { capDraft = Math.max(0, capDraft + 500); renderCapModal(); });
document.getElementById('capMinus').addEventListener('click', () => { capDraft = Math.max(0, capDraft - 500); renderCapModal(); });
document.getElementById('capUpdate').addEventListener('click', () => {
  const raw = document.getElementById('capAmount').value;
  const v = parseInt(raw, 10);
  if (raw === '' || isNaN(v) || v < 0) {
    showError('capError', 'Veuillez saisir un montant valide (0 ou plus).');
    return;
  }
  state.startingAmount = v;
  closeModal('capitalModal');
  render();
});

// -------- Goal modal --------
let goalDraft = { enabled: state.goal.enabled, amount: state.goal.amount };

function renderGoalModal() {
  document.getElementById('goalAmount').value = goalDraft.amount || '';
  const sw = document.getElementById('goalSwitch');
  sw.classList.toggle('on', goalDraft.enabled);
  sw.setAttribute('aria-checked', String(goalDraft.enabled));
}

document.getElementById('goalTile').addEventListener('click', () => {
  goalDraft = { enabled: state.goal.enabled, amount: state.goal.amount };
  showError('goalError', '');
  renderGoalModal();
  openModal('goalModal');
});
document.getElementById('closeGoal').addEventListener('click', () => closeModal('goalModal'));
document.getElementById('goalAmount').addEventListener('input', (e) => {
  goalDraft.amount = Math.max(0, parseInt(e.target.value || '0', 10));
});
document.getElementById('goalPlus').addEventListener('click', () => { goalDraft.amount = (goalDraft.amount || 0) + 10000; renderGoalModal(); });
document.getElementById('goalMinus').addEventListener('click', () => { goalDraft.amount = Math.max(0, (goalDraft.amount || 0) - 10000); renderGoalModal(); });
document.getElementById('goalEnabledRow').addEventListener('click', (e) => {
  if (e.target.closest('.switch')) return;
  goalDraft.enabled = !goalDraft.enabled;
  renderGoalModal();
});
document.getElementById('goalSwitch').addEventListener('click', () => {
  goalDraft.enabled = !goalDraft.enabled;
  renderGoalModal();
});
document.getElementById('goalUpdate').addEventListener('click', () => {
  if (goalDraft.enabled) {
    const raw = document.getElementById('goalAmount').value;
    const v = parseInt(raw, 10);
    if (raw === '' || isNaN(v) || v <= 0) {
      showError('goalError', 'Saisissez un objectif supérieur à 0 € pour activer la probabilité de réussite.');
      return;
    }
    state.goal = { enabled: true, amount: v };
  } else {
    state.goal = { enabled: false, amount: goalDraft.amount };
  }
  closeModal('goalModal');
  render();
});

// -------- Compare modal (comparaison + inflation + fiscalité) --------
let cmpDraft = { compare: state.compare, inflation: state.inflation > 0, fiscal: state.fiscal };

function renderCmpModal() {
  document.querySelectorAll('#cmpPills .pill').forEach(p => {
    p.classList.toggle('active', p.dataset.cmp === cmpDraft.compare);
  });
  const swInf = document.getElementById('inflationSwitch');
  swInf.classList.toggle('on', cmpDraft.inflation);
  swInf.setAttribute('aria-checked', String(cmpDraft.inflation));
  const swFis = document.getElementById('fiscalSwitch');
  swFis.classList.toggle('on', cmpDraft.fiscal);
  swFis.setAttribute('aria-checked', String(cmpDraft.fiscal));
}

document.getElementById('compareTile').addEventListener('click', () => {
  cmpDraft = { compare: state.compare, inflation: state.inflation > 0, fiscal: state.fiscal };
  renderCmpModal();
  openModal('compareModal');
});
document.getElementById('closeCompare').addEventListener('click', () => closeModal('compareModal'));
document.querySelectorAll('#cmpPills .pill').forEach(p => {
  p.addEventListener('click', () => {
    cmpDraft.compare = p.dataset.cmp;
    renderCmpModal();
  });
});
document.getElementById('inflationRow').addEventListener('click', (e) => {
  if (e.target.closest('.switch')) return;
  cmpDraft.inflation = !cmpDraft.inflation;
  renderCmpModal();
});
document.getElementById('inflationSwitch').addEventListener('click', () => {
  cmpDraft.inflation = !cmpDraft.inflation;
  renderCmpModal();
});
document.getElementById('fiscalRow').addEventListener('click', (e) => {
  if (e.target.closest('.switch')) return;
  cmpDraft.fiscal = !cmpDraft.fiscal;
  renderCmpModal();
});
document.getElementById('fiscalSwitch').addEventListener('click', () => {
  cmpDraft.fiscal = !cmpDraft.fiscal;
  renderCmpModal();
});
document.getElementById('cmpUpdate').addEventListener('click', () => {
  state.compare = cmpDraft.compare;
  state.inflation = cmpDraft.inflation ? 0.02 : 0;
  state.fiscal = cmpDraft.fiscal;
  closeModal('compareModal');
  render();
});

// -------- Hypothèses modal --------
let hypDraft = { grossReturn: state.grossReturn, fees: state.fees, volatility: state.volatility };

function renderHypModal() {
  document.getElementById('hypGross').value = (hypDraft.grossReturn * 100).toFixed(1).replace('.', ',');
  document.getElementById('hypFees').value = (hypDraft.fees * 100).toFixed(1).replace('.', ',');
  document.getElementById('hypVol').value = (hypDraft.volatility * 100).toFixed(0);
  updateHypPreview();
}

function updateHypPreview() {
  const net = (hypDraft.grossReturn - hypDraft.fees) * 100;
  document.getElementById('hypNetPreview').textContent = net.toFixed(1).replace('.', ',');
}

document.getElementById('hypTile').addEventListener('click', () => {
  hypDraft = { grossReturn: state.grossReturn, fees: state.fees, volatility: state.volatility };
  showError('hypError', '');
  renderHypModal();
  openModal('hypModal');
});
document.getElementById('closeHyp').addEventListener('click', () => closeModal('hypModal'));
['hypGross', 'hypFees', 'hypVol'].forEach(id => {
  document.getElementById(id).addEventListener('input', updateHypPreview);
});
document.getElementById('hypReset').addEventListener('click', () => {
  hypDraft = { grossReturn: DEFAULTS.grossReturn, fees: DEFAULTS.fees, volatility: DEFAULTS.volatility };
  renderHypModal();
});
document.getElementById('hypUpdate').addEventListener('click', () => {
  const gr = parseFloat(String(document.getElementById('hypGross').value).replace(',', '.'));
  const fe = parseFloat(String(document.getElementById('hypFees').value).replace(',', '.'));
  const vol = parseFloat(String(document.getElementById('hypVol').value).replace(',', '.'));
  if ([gr, fe, vol].some(isNaN) || gr < 0 || gr > 20 || fe < 0 || fe > 5 || vol < 0 || vol > 50) {
    showError('hypError', 'Rendement entre 0 et 20 %, frais entre 0 et 5 %, volatilité entre 0 et 50 %.');
    return;
  }
  state.grossReturn = gr / 100;
  state.fees = fe / 100;
  state.volatility = vol / 100;
  closeModal('hypModal');
  render();
});

// -------- Reset --------
document.getElementById('resetBtn').addEventListener('click', () => {
  Object.assign(state, DEFAULTS, { goal: { ...DEFAULTS.goal } });
  history.replaceState(null, '', location.pathname + location.search);
  render();
});

// -------- Export PNG --------
document.getElementById('exportBtn').addEventListener('click', exportPNG);

// -------- Dismiss modal on overlay click --------
document.querySelectorAll('.modal-overlay').forEach(overlay => {
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) overlay.classList.remove('open');
  });
});

// -------- Escape key closes modals --------
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    document.querySelectorAll('.modal-overlay.open').forEach(m => m.classList.remove('open'));
  }
});

// -------- Réagir au changement de thème --------
if (window.matchMedia) {
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    if (chartReady) render();
  });
}

// -------- Service worker (PWA) --------
if ('serviceWorker' in navigator && location.protocol.startsWith('http')) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('sw.js').catch(() => { /* enregistrement optionnel */ });
  });
}

// -------- Init --------
loadState();
loadFromHash();
render();