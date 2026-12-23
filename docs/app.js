let ML_DATA = null;
let ACTIVE_CURVE = "roc";
let ACTIVE_DRIFT_BATCH = "production_batch_drifted";

async function initDashboard() {
  const resp = await fetch("data/ml_metrics.json");
  if (!resp.ok) {
    document.getElementById("meta-strip").textContent =
      "Failed to load data/ml_metrics.json. Run training and drift monitor first.";
    return;
  }
  ML_DATA = await resp.json();
  renderMeta(ML_DATA);
  renderKPIs(ML_DATA);
  initSimulator(ML_DATA);
  renderLeaderboard(ML_DATA);
  renderCurveChart(ML_DATA.leaderboard);
  renderImportances(ML_DATA.champion);
  renderDriftSection(ML_DATA.drift_batches);
}

function renderMeta(data) {
  const strip = document.getElementById("meta-strip");
  const c = data.champion;
  strip.innerHTML = `
    <span><strong>Champion:</strong> <code>${c.model_name}</code> (${c.model_version})</span>
    <span><strong>Train / Holdout:</strong> ${c.train_rows.toLocaleString()} / ${c.holdout_rows.toLocaleString()}</span>
    <span><strong>Optimal Threshold:</strong> ${c.optimal_threshold}</span>
    <span><strong>Updated:</strong> ${new Date(data.generated_at).toLocaleString()}</span>
  `;
}

function renderKPIs(data) {
  const m = data.champion.metrics;
  const drifted = data.drift_batches.find((b) => b.batch_name.includes("drifted"));
  const normal = data.drift_batches.find((b) => b.batch_name.includes("normal"));

  const cards = [
    { label: "Champion ROC-AUC", value: m.roc_auc.toFixed(4), sub: `PR-AUC ${m.pr_auc.toFixed(4)} (Brier ${m.brier_score.toFixed(4)})` },
    { label: "Holdout F1 Score", value: m.f1.toFixed(4), sub: `Precision ${m.precision.toFixed(3)} / Recall ${m.recall.toFixed(3)}` },
    { label: "Normal Batch Pred PSI", value: normal ? normal.prediction_drift.psi.toFixed(4) : "N/A", sub: normal ? `Status: ${normal.overall_status}` : "" },
    { label: "Drifted Batch Pred PSI", value: drifted ? drifted.prediction_drift.psi.toFixed(4) : "N/A", sub: drifted ? `Status: ${drifted.overall_status} (${drifted.status_counts.CRITICAL} critical)` : "" },
  ];

  document.getElementById("kpi-grid").innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-label">${c.label}</div>
        <div class="kpi-value">${c.value}</div>
        <div class="kpi-sub">${c.sub}</div>
      </div>`
    )
    .join("");
}

function initSimulator(data) {
  const threshold = data.champion.optimal_threshold || 0.61;
  const presets = {
    high: { tenure: 3, charges: 135, tickets: 5, logins: 3, trend: 0.48, contract: "month-to-month", payment: "electronic_check", plan: "growth" },
    medium: { tenure: 11, charges: 95, tickets: 2, logins: 10, trend: 0.82, contract: "month-to-month", payment: "bank_transfer", plan: "growth" },
    low: { tenure: 48, charges: 65, tickets: 0, logins: 24, trend: 1.15, contract: "two-year", payment: "credit_card", plan: "enterprise" },
  };

  const els = {
    tenure: document.getElementById("in-tenure"),
    charges: document.getElementById("in-charges"),
    tickets: document.getElementById("in-tickets"),
    logins: document.getElementById("in-logins"),
    trend: document.getElementById("in-trend"),
    contract: document.getElementById("in-contract"),
    payment: document.getElementById("in-payment"),
    plan: document.getElementById("in-plan"),
  };

  function syncLabels() {
    document.getElementById("val-tenure").textContent = els.tenure.value;
    document.getElementById("val-charges").textContent = els.charges.value;
    document.getElementById("val-tickets").textContent = els.tickets.value;
    document.getElementById("val-logins").textContent = els.logins.value;
    document.getElementById("val-trend").textContent = Number(els.trend.value).toFixed(2);
  }

  function scoreClientSide(rec) {
    const isMtm = rec.contract_type === "month-to-month" ? 1 : 0;
    const isTwoYr = rec.contract_type === "two-year" ? 1 : 0;
    const isEcheck = rec.payment_method === "electronic_check" ? 1 : 0;
    const isEnt = rec.plan_tier === "enterprise" ? 1 : 0;
    const chargePerLogin = rec.monthly_charges / (rec.login_days_30d + 1);
    const ticketsPerMonth = rec.support_tickets_30d / Math.max(rec.tenure_months, 1);

    const logit =
      -2.2 +
      1.15 * isMtm -
      1.35 * isTwoYr +
      0.45 * isEcheck -
      0.35 * isEnt +
      0.48 * Math.max(0, rec.support_tickets_30d - 1.5) +
      1.45 * isMtm * (rec.support_tickets_30d >= 3 ? 1 : 0) +
      1.65 * (rec.login_days_30d <= 6 && rec.usage_trend_ratio < 0.82 ? 1 : 0) +
      1.25 * (rec.tenure_months <= 6 && rec.monthly_charges > 95 ? 1 : 0) -
      1.1 * (rec.tenure_months >= 24 && isTwoYr ? 1 : 0) +
      1.75 * Math.max(0, 0.85 - rec.usage_trend_ratio) +
      0.045 * Math.min(chargePerLogin, 35) +
      1.25 * Math.min(ticketsPerMonth, 2) -
      0.042 * rec.tenure_months +
      0.65 * (rec.tenure_months <= 4 ? 1 : 0);

    // Calibrated probability aligned with data-generating log-odds
    const prob = 1 / (1 + Math.exp(-logit));
    const factors = [];
    if (rec.support_tickets_30d >= 3) factors.push(`Elevated 30d support tickets (${rec.support_tickets_30d} vs 1.26 baseline)`);
    if (rec.contract_type === "month-to-month") factors.push("Month-to-month contract carries higher churn propensity");
    if (rec.usage_trend_ratio < 0.85) factors.push(`Declining usage trend (${rec.usage_trend_ratio.toFixed(2)} < 0.85 baseline)`);
    if (rec.tenure_months <= 6) factors.push(`Early-lifecycle account (${rec.tenure_months} months tenure)`);
    if (rec.login_days_30d <= 7) factors.push(`Low monthly engagement (${rec.login_days_30d} login days)`);
    if (rec.monthly_charges > 98) factors.push(`Above-average monthly spend ($${rec.monthly_charges})`);
    if (rec.payment_method === "electronic_check") factors.push("Electronic check payment method elevates churn risk");
    if (!factors.length) factors.push("No elevated churn risk indicators triggered");

    const tier = prob >= Math.max(0.55, threshold + 0.15) ? "HIGH" : prob >= Math.max(0.22, threshold - 0.1) ? "MEDIUM" : "LOW";
    return {
      source: "Interactive Browser Scorer",
      churn_probability: prob,
      churn_prediction: prob >= threshold ? 1 : 0,
      risk_tier: tier,
      factors: factors.slice(0, 3),
    };
  }

  async function updateSimulation() {
    syncLabels();
    const rec = {
      tenure_months: Number(els.tenure.value),
      monthly_charges: Number(els.charges.value),
      support_tickets_30d: Number(els.tickets.value),
      login_days_30d: Number(els.logins.value),
      usage_trend_ratio: Number(els.trend.value),
      contract_type: els.contract.value,
      payment_method: els.payment.value,
      plan_tier: els.plan.value,
    };

    let out = scoreClientSide(rec);
    const useLocal = document.getElementById("use-local-predict").checked;
    if (useLocal) {
      try {
        const res = await fetch("http://localhost:8000/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(rec),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const api = await res.json();
        out = {
          source: `Live FastAPI (${api.latency_ms} ms)`,
          churn_probability: api.churn_probability,
          churn_prediction: api.churn_prediction,
          risk_tier: api.risk_tier,
          factors: api.top_risk_factors.map((f) => f.reason),
        };
      } catch (err) {
        out.source = `Browser Scorer (local FastAPI unreachable: ${err.message})`;
      }
    }

    const color = out.risk_tier === "HIGH" ? "var(--danger)" : out.risk_tier === "MEDIUM" ? "var(--warn)" : "var(--ok)";
    document.getElementById("sim-result").innerHTML = `
      <div class="hint">${out.source} | Threshold ${threshold}</div>
      <div class="prob-big" style="color:${color}">${(out.churn_probability * 100).toFixed(1)}%</div>
      <div>
        <span class="pill pill-${out.risk_tier}">RISK: ${out.risk_tier}</span>
        <span class="pill">${out.churn_prediction === 1 ? "Predicted Churn (1)" : "Predicted Retained (0)"}</span>
      </div>
      <div style="margin-top:0.85rem;font-weight:600;font-size:0.86rem;">Top Behavioral Risk Factors</div>
      <ul class="factor-list">${out.factors.map((f) => `<li>${f}</li>`).join("")}</ul>
    `;
  }

  Object.values(els).forEach((el) => el.addEventListener("input", updateSimulation));
  document.getElementById("use-local-predict").addEventListener("change", updateSimulation);

  document.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets[btn.dataset.preset];
      els.tenure.value = p.tenure;
      els.charges.value = p.charges;
      els.tickets.value = p.tickets;
      els.logins.value = p.logins;
      els.trend.value = p.trend;
      els.contract.value = p.contract;
      els.payment.value = p.payment;
      els.plan.value = p.plan;
      updateSimulation();
    });
  });

  updateSimulation();
}

function renderLeaderboard(data) {
  const tbody = document.querySelector("#leaderboard-table tbody");
  const champName = data.champion.model_name;
  tbody.innerHTML = data.leaderboard
    .map((row) => {
      const m = row.holdout_metrics;
      const isChamp = row.model_name === champName;
      return `
      <tr class="${isChamp ? "champion-row" : ""}">
        <td><strong>${row.model_name}</strong> ${isChamp ? "★" : ""}</td>
        <td>${row.optimal_threshold}</td>
        <td>${row.cv_metrics.roc_auc.toFixed(4)}</td>
        <td><strong>${m.roc_auc.toFixed(4)}</strong></td>
        <td><strong>${m.pr_auc.toFixed(4)}</strong></td>
        <td>${m.f1.toFixed(4)}</td>
        <td>${m.precision.toFixed(4)}</td>
        <td>${m.recall.toFixed(4)}</td>
        <td>${m.brier_score.toFixed(4)}</td>
      </tr>`;
    })
    .join("");
}

function renderCurveChart(leaderboard) {
  const container = document.getElementById("roc-chart");
  const w = 500;
  const h = 260;
  const pad = { top: 20, right: 20, bottom: 40, left: 46 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const colors = ["#2dd4bf", "#5b8cff", "#fbbf24"];

  const paths = leaderboard
    .map((row, idx) => {
      const pts = ACTIVE_CURVE === "roc" ? row.roc_curve || [] : row.pr_curve || [];
      if (!pts.length) return "";
      const d = pts
        .map((p, i) => {
          const x = pad.left + p.x * pw;
          const y = pad.top + (1 - p.y) * ph;
          return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ");
      const color = colors[idx % colors.length];
      const metric = ACTIVE_CURVE === "roc" ? row.holdout_metrics.roc_auc.toFixed(3) : row.holdout_metrics.pr_auc.toFixed(3);
      return `
        <path d="${d}" fill="none" stroke="${color}" stroke-width="2.4" />
        <rect x="${pad.left + 12}" y="${pad.top + 8 + idx * 18}" width="10" height="10" fill="${color}" rx="2" />
        <text x="${pad.left + 28}" y="${pad.top + 17 + idx * 18}" fill="#e6ebf5" font-size="11">${row.model_name} (${metric})</text>
      `;
    })
    .join("");

  const xLabel = ACTIVE_CURVE === "roc" ? "False Positive Rate" : "Recall";
  const yLabel = ACTIVE_CURVE === "roc" ? "True Positive Rate" : "Precision";

  container.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="100%">
      ${ACTIVE_CURVE === "roc" ? `<line x1="${pad.left}" y1="${pad.top + ph}" x2="${pad.left + pw}" y2="${pad.top}" stroke="#2a3558" stroke-dasharray="4 4" />` : ""}
      <line x1="${pad.left}" y1="${pad.top + ph}" x2="${pad.left + pw}" y2="${pad.top + ph}" stroke="#2a3558" />
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + ph}" stroke="#2a3558" />
      ${paths}
      <text x="${pad.left + pw / 2}" y="${h - 8}" text-anchor="middle" fill="#98a4c2" font-size="11">${xLabel}</text>
      <text x="14" y="${pad.top + ph / 2}" text-anchor="middle" transform="rotate(-90, 14, ${pad.top + ph / 2})" fill="#98a4c2" font-size="11">${yLabel}</text>
    </svg>`;
}

document.querySelectorAll("#curve-toggle .filter-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#curve-toggle .filter-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    ACTIVE_CURVE = btn.dataset.curve;
    if (ML_DATA) renderCurveChart(ML_DATA.leaderboard);
  });
});

function renderImportances(champion) {
  const items = champion.top_feature_importances;
  const container = document.getElementById("importance-chart");
  const top = items.slice(0, 7);
  const maxImp = Math.max(...top.map((i) => i.importance), 0.01);
  const w = 500;
  const h = 215;
  const left = 170;
  const right = 45;
  const barW = w - left - right;
  const rowH = 27;

  const rows = top
    .map((item, idx) => {
      const y = 12 + idx * rowH;
      const bw = (item.importance / maxImp) * barW;
      return `
        <text x="${left - 8}" y="${y + 14}" text-anchor="end" fill="#e6ebf5" font-size="11">${item.feature}</text>
        <rect x="${left}" y="${y + 3}" width="${bw.toFixed(1)}" height="16" rx="3" fill="#5b8cff" />
        <text x="${(left + bw + 6).toFixed(1)}" y="${y + 14}" fill="#98a4c2" font-size="10">${(item.importance * 100).toFixed(1)}%</text>
      `;
    })
    .join("");

  container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="100%">${rows}</svg>`;

  const cm = champion.metrics.confusion_matrix;
  document.getElementById("confusion-box").innerHTML = `
    <div class="cm-cell"><span>True Neg (TN)</span><strong>${cm.tn}</strong></div>
    <div class="cm-cell"><span>False Pos (FP)</span><strong>${cm.fp}</strong></div>
    <div class="cm-cell"><span>False Neg (FN)</span><strong>${cm.fn}</strong></div>
    <div class="cm-cell"><span>True Pos (TP)</span><strong>${cm.tp}</strong></div>
  `;
}

function renderDriftSection(batches) {
  const normal = batches.find((b) => b.batch_name.includes("normal"));
  const drifted = batches.find((b) => b.batch_name.includes("drifted"));
  const container = document.getElementById("psi-chart");

  if (normal && drifted) {
    const features = Object.keys(normal.numeric_features).concat(["predicted_prob"]);
    const w = 960;
    const h = 240;
    const pad = { top: 28, right: 20, bottom: 52, left: 48 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const getPsi = (batch, feat) =>
      feat === "predicted_prob" ? batch.prediction_drift.psi : batch.numeric_features[feat].psi;

    const maxPsi = Math.max(0.35, ...features.map((f) => Math.max(getPsi(normal, f), getPsi(drifted, f))));
    const groupW = pw / features.length;
    const bw = Math.min(26, groupW / 3.2);
    const critY = pad.top + (1 - 0.25 / maxPsi) * ph;

    const bars = features
      .map((feat, idx) => {
        const gx = pad.left + idx * groupW + groupW / 2;
        const nVal = getPsi(normal, feat);
        const dVal = getPsi(drifted, feat);
        const nh = (nVal / maxPsi) * ph;
        const dh = (dVal / maxPsi) * ph;
        return `
          <rect x="${(gx - bw - 2).toFixed(1)}" y="${(pad.top + ph - nh).toFixed(1)}" width="${bw}" height="${nh.toFixed(1)}" rx="3" fill="#2dd4bf" />
          <rect x="${(gx + 2).toFixed(1)}" y="${(pad.top + ph - dh).toFixed(1)}" width="${bw}" height="${dh.toFixed(1)}" rx="3" fill="#f87171" />
          <text x="${gx.toFixed(1)}" y="${pad.top + ph + 18}" text-anchor="middle" fill="#98a4c2" font-size="11">${feat}</text>
          <text x="${(gx + 2 + bw / 2).toFixed(1)}" y="${(pad.top + ph - dh - 5).toFixed(1)}" text-anchor="middle" fill="#f87171" font-size="10">${dVal.toFixed(2)}</text>
        `;
      })
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" width="100%" height="100%">
        <line x1="${pad.left}" y1="${pad.top + ph}" x2="${pad.left + pw}" y2="${pad.top + ph}" stroke="#2a3558" />
        <line x1="${pad.left}" y1="${critY.toFixed(1)}" x2="${pad.left + pw}" y2="${critY.toFixed(1)}" stroke="#f87171" stroke-dasharray="5 4" />
        <text x="${pad.left + pw - 4}" y="${critY - 5}" text-anchor="end" fill="#f87171" font-size="10">Critical PSI = 0.25</text>
        <rect x="${pad.left}" y="4" width="12" height="12" fill="#2dd4bf" rx="2" /><text x="${pad.left + 17}" y="14" fill="#e6ebf5" font-size="12">Normal Batch</text>
        <rect x="${pad.left + 120}" y="4" width="12" height="12" fill="#f87171" rx="2" /><text x="${pad.left + 137}" y="14" fill="#e6ebf5" font-size="12">Drifted Batch</text>
        ${bars}
      </svg>`;
  }

  document.querySelector("#drift-summary-table tbody").innerHTML = batches
    .map((b) => {
      const pd = b.prediction_drift;
      const sc = b.status_counts;
      return `
      <tr>
        <td><code>${b.batch_name}</code></td>
        <td>${b.n_rows}</td>
        <td><span class="pill pill-${b.overall_status}">${b.overall_status}</span></td>
        <td>${pd.psi.toFixed(4)}</td>
        <td>${pd.cur_mean_prob.toFixed(4)}</td>
        <td>${(pd.cur_predicted_churn_rate * 100).toFixed(1)}%</td>
        <td>${sc.CRITICAL}</td>
        <td>${sc.WARNING}</td>
      </tr>`;
    })
    .join("");

  function drawFeatureTable(batchName) {
    const batch = batches.find((b) => b.batch_name === batchName) || batches[0];
    if (!batch) return;
    const rows = [];
    for (const [feat, v] of Object.entries(batch.numeric_features)) {
      rows.push(`
        <tr>
          <td><code>${feat}</code></td>
          <td>Numeric</td>
          <td><span class="pill pill-${v.status}">${v.status}</span></td>
          <td>PSI ${v.psi.toFixed(4)}</td>
          <td>KS ${v.ks_statistic.toFixed(4)}</td>
          <td>${v.ks_pvalue.toExponential(1)}</td>
          <td>${v.cur_missing_rate.toFixed(3)} / ${v.ref_missing_rate.toFixed(3)}</td>
        </tr>`);
    }
    for (const [feat, v] of Object.entries(batch.categorical_features)) {
      rows.push(`
        <tr>
          <td><code>${feat}</code></td>
          <td>Categorical</td>
          <td><span class="pill pill-${v.status}">${v.status}</span></td>
          <td>TVD ${v.tvd.toFixed(4)}</td>
          <td>Chi2 ${v.chi2_statistic.toFixed(1)}</td>
          <td>${v.chi2_pvalue.toExponential(1)}</td>
          <td>${v.cur_missing_rate.toFixed(3)} / ${v.ref_missing_rate.toFixed(3)}</td>
        </tr>`);
    }
    document.querySelector("#feature-drift-table tbody").innerHTML = rows.join("");
  }

  document.querySelectorAll("#drift-batch-toggle .filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#drift-batch-toggle .filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ACTIVE_DRIFT_BATCH = btn.dataset.batch;
      drawFeatureTable(ACTIVE_DRIFT_BATCH);
    });
  });

  drawFeatureTable(ACTIVE_DRIFT_BATCH);
}

initDashboard();

/* Interactive micro-interactions (velocity tilt + magnetic buttons) */
(function () {
  if (typeof window === "undefined") return;
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  document.addEventListener("pointermove", (e) => {
    const card = e.target.closest?.(".kpi-card, .card, .chart-card, .metric-card");
    if (card) {
      const r = card.getBoundingClientRect();
      const px = (e.clientX - r.left) / r.width - 0.5;
      const py = (e.clientY - r.top) / r.height - 0.5;
      card.style.transform = `perspective(800px) rotateX(${(-py * 4).toFixed(2)}deg) rotateY(${(px * 4).toFixed(2)}deg) translateY(-2px)`;
    }
    const btn = e.target.closest?.(".btn-github, .btn-primary");
    if (btn) {
      const r = btn.getBoundingClientRect();
      const dx = (e.clientX - r.left - r.width / 2) * 0.14;
      const dy = (e.clientY - r.top - r.height / 2) * 0.14;
      btn.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
    }
  });
  document.addEventListener("pointerout", (e) => {
    const card = e.target.closest?.(".kpi-card, .card, .chart-card, .metric-card");
    if (card && (!e.relatedTarget || !card.contains(e.relatedTarget))) {
      card.style.transform = "";
    }
    const btn = e.target.closest?.(".btn-github, .btn-primary");
    if (btn && (!e.relatedTarget || !btn.contains(e.relatedTarget))) {
      btn.style.transform = "";
    }
  });
})();
