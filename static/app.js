/* Fusion α - Minimal Light Presentation Dashboard */
'use strict';

const COMPANY = { AAPL: 'Apple Inc.', TSLA: 'Tesla, Inc.' };

const state = {
  ticker: 'AAPL',
  range: 'all',
  series: 'price',
  analyze: null,
  evaluation: null,
};

const $ = (id) => document.getElementById(id);

function fmtNum(v, d = 2) {
  if (v === null || v === undefined || isNaN(Number(v))) return '-';
  return Number(v).toFixed(d);
}
function fmtMoney(v) {
  if (v === null || v === undefined || isNaN(Number(v))) return '-';
  const n = Number(v);
  return (n < 0 ? '-' : '') + '$' + Math.abs(n).toFixed(2);
}
function fmtPct(v, d = 1) {
  if (v === null || v === undefined || isNaN(Number(v))) return '-';
  return (Number(v) * 100).toFixed(d) + '%';
}
function fmtSignedPct(v, d = 2) {
  if (v === null || v === undefined || isNaN(Number(v))) return '-';
  const n = Number(v) * 100;
  return (n > 0 ? '+' : n < 0 ? '-' : '') + Math.abs(n).toFixed(d) + '%';
}
function fmtDate(iso) {
  if (!iso) return '-';
  const p = String(iso).slice(0, 10).split('-').map(Number);
  if (p.length !== 3 || p.some(isNaN)) return String(iso);
  return new Date(Date.UTC(p[0], p[1] - 1, p[2], 12)).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' });
}
function esc(v) { return String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }

async function getJSON(url) {
  const r = await fetch(url, { headers: { Accept: 'application/json' } });
  if (!r.ok) {
    let d = r.statusText;
    try { const p = await r.json(); if (p.detail) d = p.detail; } catch (_) {}
    throw new Error(d);
  }
  return r.json();
}

async function load(ticker) {
  state.ticker = ticker;
  document.querySelectorAll('[data-ticker]').forEach(b => {
    b.classList.toggle('active', b.dataset.ticker === ticker);
  });
  try {
    const [a, e] = await Promise.all([
      getJSON(`/api/analyze?ticker=${ticker}`),
      getJSON(`/api/evaluation?ticker=${ticker}`),
    ]);
    state.analyze = a;
    state.evaluation = e;
    renderAll();
  } catch (err) {
    console.error(err);
    $('findingLine').textContent = 'Could not load data: ' + err.message;
  }
}

function renderAll() {
  const a = state.analyze, e = state.evaluation;
  if (!a || !e) return;

  const symbol = a.ticker || state.ticker;
  const company = COMPANY[symbol] || symbol;
  $('windowStamp').textContent = `${fmtDate(a.window_start)}  →  ${fmtDate(a.window_end)}`;

  const pSent = Number(a.probabilities?.p_sent ?? 0);
  const pFund = Number(a.probabilities?.p_fund ?? 0);
  const pFusion = Number(a.confidence ?? a.probabilities?.p_fusion ?? 0);
  const signal = a.final_signal || 'HOLD';
  const summary = e.backtest?.summary || {};
  const aiRet = Number(summary.ai_cumulative_return ?? 0);
  const bhRet = Number(summary.buy_hold_cumulative_return ?? 0);

  // KPI strip
  const kpiSignal = $('kpiSignal');
  kpiSignal.textContent = signal;
  kpiSignal.className = 'kpi-value ' + (signal === 'BUY' ? 'pos' : signal === 'SELL' ? 'neg' : 'warn');
  $('kpiConfidence').textContent = fmtPct(pFusion) + ' P(UP)';
  $('kpiPrice').textContent = fmtMoney(a.current_price);
  const closes = (a.time_series || []).map(d => d.close).filter(v => v != null);
  if (closes.length >= 2) {
    const chg = closes[closes.length - 1] / closes[closes.length - 2] - 1;
    const el = $('kpiPriceDelta');
    el.textContent = fmtSignedPct(chg) + ' vs prior close';
    el.style.color = chg >= 0 ? 'var(--positive)' : 'var(--negative)';
  }
  $('kpiSent').textContent = fmtPct(pSent);
  $('kpiSentSub').textContent = `Score ${fmtNum(a.scores?.sentiment_score, 0)}/100 · raw ${Number(a.scores?.raw_sentiment ?? 0) >= 0 ? '+' : ''}${Number(a.scores?.raw_sentiment ?? 0).toFixed(3)}`;
  $('kpiFund').textContent = fmtPct(pFund);
  $('kpiFundSub').textContent = `Health ${fmtNum(a.scores?.fundamental_score, 0)}/100 · P/E ${fmtNum(a.fundamentals_table?.pe_ratio, 2)}x`;
  const kpiReturn = $('kpiReturn');
  kpiReturn.textContent = fmtSignedPct(aiRet);
  kpiReturn.className = 'kpi-value ' + (aiRet >= 0 ? 'pos' : 'neg');
  $('kpiReturnSub').textContent = fmtSignedPct(aiRet - bhRet) + ' vs Buy & Hold';

  // Stream gate
  const fusion = a.fusion || e.fusion || {};
  const weights = a.scores?.weights || { w_sent: 0.5, w_fund: 0.5 };
  const aucSent = fusion.oof_auc_sent;
  const aucFund = fusion.oof_auc_fund;
  $('gateModeLabel').textContent = (fusion.mode === 'skill_gated' ? 'Skill-gated' : 'Weighted') + ' · gate ' + fmtNum(fusion.skill_threshold ?? 0.5, 2);
  $('bridgeSentStat').innerHTML = fmtPct(pSent) + ' <span>AUC ' + fmtNum(aucSent, 3) + ' · w ' + fmtNum(weights.w_sent, 2) + '</span>';
  $('bridgeSentBar').style.width = Math.max(0, Math.min(100, pSent * 100)) + '%';
  $('bridgeFundStat').innerHTML = fmtPct(pFund) + ' <span>AUC ' + fmtNum(aucFund, 3) + ' · w ' + fmtNum(weights.w_fund, 2) + '</span>';
  $('bridgeFundBar').style.width = Math.max(0, Math.min(100, pFund * 100)) + '%';
  $('bridgeFusionStat').innerHTML = fmtPct(pFusion) + ' <span>BUY ≥ 55% · SELL ≤ 45%</span>';
  $('bridgeFusionBar').style.width = Math.max(0, Math.min(100, pFusion * 100)) + '%';
  $('gateDecisionNote').textContent = fusion.decision ? 'Gate: ' + fusion.decision : 'Equal 50/50 stream blend';
  const sampling = a.data_sources?.sampling || {};
  $('headlineCoverageNote').textContent = Number(sampling.scored || 0).toLocaleString() + ' headlines scored';

  // Headline feed
  renderHeadlines(a);

  // Price chart
  renderPriceChart(a);

  // Model comparison table
  renderModelTable(e);

  // Metrics bar chart
  renderMetricsChart(e);

  // Backtest chart
  renderBacktestChart(e);

  // Footer
  const news = a.data_sources?.news || {};
  const totalNews = Number(news.finnhub || 0) + Number(news.newsapi || 0) + Number(news.yfinance || 0);
  $('footerStamp').textContent = `${symbol} · ${(a.time_series || []).length} trading days · ${Number(sampling.scored || 0).toLocaleString()} headlines scored`;
}

function renderHeadlines(a) {
  const feed = $('headlineFeedList');
  const headlines = (a.recent_headlines || []).slice(0, 6);
  $('headlineCountMeta').textContent = `${headlines.length} of ${a.recent_headlines?.length || 0} recent`;
  if (!headlines.length) {
    feed.innerHTML = '<p style="color: var(--muted); font-size: var(--fs-small);">No scored headlines available.</p>';
    return;
  }
  feed.innerHTML = headlines.map(h => {
    const label = String(h.label || 'neutral').toLowerCase();
    const pillClass = label === 'positive' ? 'pill pos' : label === 'negative' ? 'pill neg' : 'pill neu';
    return `<div class="headline-item">
      <span class="${pillClass}">${esc(label)}</span>
      <div>
        <p class="headline-title" title="${esc(h.title || '')}">${esc(h.title || '')}</p>
        <p class="headline-meta">${esc(h.source || 'Wire')} · ${fmtDate(h.published_utc)}</p>
      </div>
      <span class="headline-conf">${fmtPct(h.confidence, 0)}</span>
    </div>`;
  }).join('');
}

// ---------- Charts ----------
let priceChart = null, backtestChart = null, metricsChart = null;

function renderPriceChart(a) {
  const series = a.time_series || [];
  const sliceCount = state.range === 'all' ? series.length : Math.min(series.length, Number(state.range));
  const data = series.slice(-sliceCount);
  if (!data.length) return;

  const labels = data.map(d => {
    const p = String(d.date).slice(0, 10).split('-');
    return new Date(Date.UTC(+p[0], +p[1] - 1, +p[2], 12)).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
  });

  const ctx = $('priceChart').getContext('2d');
  if (priceChart) priceChart.destroy();

  const closes = data.map(d => d.close);
  const buys = data.map(d => d.signal === 'BUY' ? d.close : null);
  const sells = data.map(d => d.signal === 'SELL' ? d.close : null);
  const sentiment = data.map(d => d.sentiment_score);

  const buyCount = buys.filter(v => v != null).length;
  const sellCount = sells.filter(v => v != null).length;
  $('priceChartSub').textContent = `${data.length} trading days · ${buyCount} BUY, ${sellCount} SELL signals`;

  const datasets = [];
  if (state.series === 'price') {
    datasets.push({
      label: `${a.ticker} Close`,
      data: closes,
      borderColor: '#2563eb',
      backgroundColor: 'rgba(37, 99, 235, 0.06)',
      borderWidth: 2,
      pointRadius: 0,
      tension: 0.2,
      fill: true,
      yAxisID: 'y',
    });
    datasets.push({
      label: 'BUY',
      data: buys,
      showLine: false,
      pointStyle: 'triangle',
      pointRadius: 6,
      pointBackgroundColor: '#059669',
      pointBorderColor: '#059669',
      pointBorderWidth: 1,
      yAxisID: 'y',
    });
    datasets.push({
      label: 'SELL',
      data: sells,
      showLine: false,
      pointStyle: 'triangle',
      pointRotation: 180,
      pointRadius: 6,
      pointBackgroundColor: '#dc2626',
      pointBorderColor: '#dc2626',
      pointBorderWidth: 1,
      yAxisID: 'y',
    });
    const sma = Number(a.fundamentals_table?.sma_50 ?? 0);
    if (sma > 0) {
      datasets.push({
        label: 'SMA-50',
        data: data.map(() => sma),
        borderColor: '#94a3b8',
        borderWidth: 1,
        borderDash: [4, 4],
        pointRadius: 0,
        yAxisID: 'y',
      });
    }
  } else {
    datasets.push({
      label: 'Sentiment (0-100)',
      data: sentiment,
      borderColor: '#2563eb',
      borderWidth: 2,
      pointRadius: 0,
      tension: 0.3,
      yAxisID: 'y1',
    });
  }

  const scales = state.series === 'price' ? {
    x: { grid: { color: '#f1f5f9' }, ticks: { color: '#64748b', maxTicksLimit: 8, maxRotation: 0 } },
    y: { grid: { color: '#f1f5f9' }, ticks: { color: '#64748b', callback: v => '$' + Number(v).toFixed(0) } },
  } : {
    x: { grid: { color: '#f1f5f9' }, ticks: { color: '#64748b', maxTicksLimit: 8, maxRotation: 0 } },
    y1: { min: 0, max: 100, grid: { color: '#f1f5f9' }, ticks: { color: '#64748b' } },
  };

  priceChart = new Chart(ctx, {
    type: 'line',
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 300 },
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: '#ffffff',
          titleColor: '#0f172a',
          bodyColor: '#475569',
          borderColor: '#e2e8f0',
          borderWidth: 1,
          padding: 8,
        },
      },
      scales,
    },
  });
}

function renderModelTable(e) {
  const cvModels = e.cv?.models || {};
  const split = e.split || {};
  $('evalSummaryMeta').textContent = `${split.train_rows ?? 88} train / ${split.test_rows ?? 37} test · ${fmtDate(split.test_start)} to ${fmtDate(split.test_end)}`;
  const rows = [
    ['model_1_sentiment', 'M1 Sentiment-only', 'FinBERT daily score, 3d momentum, headline volume'],
    ['model_2_fundamental', 'M2 Fundamentals-only', 'P/E, ROE, Debt/Equity, Net margin, RSI-14, SMA-20/50'],
    ['model_3_fusion', 'M3 Fusion (ours)', 'Skill-gated soft-voting Random Forest ensemble'],
  ];
  const body = rows.map(([key, name, spec]) => {
    const m = e.models?.[key] || {};
    const cv = cvModels[key] || {};
    const isFusion = key === 'model_3_fusion';
    return `<tr>
      <td class="${isFusion ? 'ink' : ''}">${esc(name)}<span class="sub">${esc(spec)}</span></td>
      <td class="num ${isFusion ? 'ink' : ''}">${fmtPct(m.accuracy)}</td>
      <td class="num">${fmtPct(m.precision)}</td>
      <td class="num">${fmtPct(m.recall)}</td>
      <td class="num ${isFusion ? 'ink' : ''}">${fmtNum(m.f1_score, 3)}</td>
      <td class="num">${fmtPct(cv.cv_accuracy_mean)}</td>
    </tr>`;
  }).join('');
  // Buy & Hold baseline row
  const summary = e.backtest?.summary || {};
  const upShare = e.label_balance?.up_share ?? null;
  const bhRow = `<tr>
    <td>Buy &amp; Hold (baseline)<span class="sub">100% long exposure, ${split.test_rows ?? 37} test days</span></td>
    <td class="num">${fmtPct(upShare)}</td>
    <td class="num">-</td>
    <td class="num">100.0%</td>
    <td class="num">-</td>
    <td class="num">-</td>
  </tr>`;
  $('metricsTableBody').innerHTML = body + bhRow;
}

function renderMetricsChart(e) {
  const ctx = $('metricsChart');
  if (!ctx) return;
  if (metricsChart) metricsChart.destroy();

  const cvModels = e.cv?.models || {};
  const modelKeys = ['model_1_sentiment', 'model_2_fundamental', 'model_3_fusion'];
  const modelNames = ['M1 Sentiment', 'M2 Fundamentals', 'M3 Fusion'];
  const colors = ['#38bdf8', '#fbbf24', '#34d399'];
  const metrics = ['accuracy', 'precision', 'recall', 'f1_score'];
  const metricLabels = ['Accuracy', 'Precision', 'Recall', 'F1'];

  const datasets = modelKeys.map((key, i) => ({
    label: modelNames[i],
    data: metrics.map(m => {
      const val = e.models?.[key]?.[m];
      return val != null ? Number(val) * 100 : 0;
    }),
    backgroundColor: colors[i],
    borderRadius: 3,
    barPercentage: 0.75,
    categoryPercentage: 0.7,
  }));

  metricsChart = new Chart(ctx.getContext('2d'), {
    type: 'bar',
    data: { labels: metricLabels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 300 },
      plugins: {
        legend: {
          position: 'bottom',
          labels: { usePointStyle: true, boxWidth: 8, padding: 12, color: '#64748b', font: { size: 11 } },
        },
        tooltip: {
          backgroundColor: '#ffffff',
          titleColor: '#0f172a',
          bodyColor: '#475569',
          borderColor: '#e2e8f0',
          borderWidth: 1,
          padding: 8,
          callbacks: { label: c => c.dataset.label + ': ' + Number(c.raw).toFixed(1) + '%' },
        },
      },
      scales: {
        x: { grid: { display: false }, ticks: { color: '#64748b', font: { size: 11 } } },
        y: {
          min: 0,
          max: 100,
          grid: { color: '#f1f5f9' },
          ticks: { color: '#64748b', callback: v => v + '%', font: { size: 11 } },
        },
      },
    },
  });
}

function renderBacktestChart(e) {
  const bt = e.backtest || {};
  const dates = bt.dates || [];
  if (!dates.length) return;
  const labels = dates.map(d => {
    const p = String(d).slice(0, 10).split('-');
    return new Date(Date.UTC(+p[0], +p[1] - 1, +p[2], 12)).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
  });
  const ctx = $('backtestChart').getContext('2d');
  if (backtestChart) backtestChart.destroy();
  const summary = bt.summary || {};
  $('backtestSub').textContent = `${fmtSignedPct(summary.ai_cumulative_return)} AI vs. ${fmtSignedPct(summary.buy_hold_cumulative_return)} Buy & Hold`;
  $('backtestSummary').innerHTML =
    `<span><strong>AI Strategy:</strong> ${fmtSignedPct(summary.ai_cumulative_return)}</span>` +
    `<span><strong>Buy &amp; Hold:</strong> ${fmtSignedPct(summary.buy_hold_cumulative_return)}</span>` +
    `<span><strong>Trades:</strong> ${summary.trades ?? 0}</span>` +
    `<span><strong>Exposure:</strong> ${Math.round(Number(summary.exposure || 0) * 100)}%</span>`;

  backtestChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'AI Strategy',
          data: (bt.ai_equity || []).map(v => Number(v) * 100),
          borderColor: '#2563eb',
          backgroundColor: 'rgba(37, 99, 235, 0.06)',
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.2,
          fill: true,
        },
        {
          label: 'Buy & Hold',
          data: (bt.buy_hold_equity || []).map(v => Number(v) * 100),
          borderColor: '#94a3b8',
          borderWidth: 1.5,
          borderDash: [4, 4],
          pointRadius: 0,
          tension: 0.2,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 300 },
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { position: 'bottom', labels: { usePointStyle: true, boxWidth: 8, padding: 12, color: '#64748b', font: { size: 11 } } },
        tooltip: {
          backgroundColor: '#ffffff',
          titleColor: '#0f172a',
          bodyColor: '#475569',
          borderColor: '#e2e8f0',
          borderWidth: 1,
          padding: 8,
          callbacks: { label: ctx => ctx.dataset.label + ': ' + Number(ctx.raw).toFixed(2) + '%' },
        },
      },
      scales: {
        x: { grid: { color: '#f1f5f9' }, ticks: { color: '#64748b', maxTicksLimit: 8, maxRotation: 0 } },
        y: { grid: { color: '#f1f5f9' }, ticks: { color: '#64748b', callback: v => (v >= 0 ? '+' : '') + Number(v).toFixed(1) + '%' } },
      },
    },
  });
}

// ---------- Event Wiring ----------
document.querySelectorAll('[data-ticker]').forEach(btn => {
  btn.addEventListener('click', () => {
    const t = btn.dataset.ticker;
    if (t && t !== state.ticker) load(t);
  });
});
document.querySelectorAll('[data-range]').forEach(btn => {
  btn.addEventListener('click', () => {
    state.range = btn.dataset.range;
    document.querySelectorAll('[data-range]').forEach(b => b.classList.toggle('active', b.dataset.range === state.range));
    if (state.analyze) renderPriceChart(state.analyze);
  });
});
document.querySelectorAll('[data-series]').forEach(btn => {
  btn.addEventListener('click', () => {
    state.series = btn.dataset.series;
    document.querySelectorAll('[data-series]').forEach(b => b.classList.toggle('active', b.dataset.series === state.series));
    if (state.analyze) renderPriceChart(state.analyze);
  });
});

// Init
const hash = String(window.location.hash || '').replace('#', '').toUpperCase();
if (hash === 'TSLA' || hash === 'AAPL') state.ticker = hash;
load(state.ticker);
