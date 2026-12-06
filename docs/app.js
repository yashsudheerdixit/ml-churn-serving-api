async function initDashboard() {
  const resp = await fetch("data/ml_metrics.json");
  if (!resp.ok) {
    document.getElementById("meta-strip").textContent =
      "Failed to load data/ml_metrics.json. Run training and drift monitor first.";
    return;
  }
  const data = await resp.json();
  renderMeta(data);
  renderKPIs(data);
  renderLeaderboard(data);
  renderRocChart(data.leaderboard);
  renderImportances(data.champion.top_feature_importances);
  renderDriftSection(data.drift_batches);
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
    {
      label: "Champion ROC-AUC",
      value: m.roc_auc.toFixed(4),
      sub: `PR-AUC ${m.pr_auc.toFixed(4)}`,
    },
    {
      label: "Holdout F1 Score",
      value: m.f1.toFixed(4),
      sub: `Precision ${m.precision.toFixed(3)} / Recall ${m.recall.toFixed(3)}`,
    },
    {
      label: "Normal Batch Pred PSI",
      value: normal ? normal.prediction_drift.psi.toFixed(4) : "N/A",
      sub: normal ? `Status: ${normal.overall_status}` : "",
    },
    {
      label: "Drifted Batch Pred PSI",
      value: drifted ? drifted.prediction_drift.psi.toFixed(4) : "N/A",
      sub: drifted ? `Status: ${drifted.overall_status}` : "",
    },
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

function renderRocChart(leaderboard) {
  const container = document.getElementById("roc-chart");
  const w = 500;
  const h = 270;
  const pad = { top: 20, right: 20, bottom: 40, left: 46 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const colors = ["#2dd4bf", "#5b8cff", "#fbbf24"];

  const paths = leaderboard
    .map((row, idx) => {
      const pts = row.roc_curve || [];
      if (!pts.length) return "";
      const d = pts
        .map((p, i) => {
          const x = pad.left + p.x * pw;
          const y = pad.top + (1 - p.y) * ph;
          return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ");
      const color = colors[idx % colors.length];
      return `
        <path d="${d}" fill="none" stroke="${color}" stroke-width="2.4" />
        <rect x="${pad.left + 12}" y="${pad.top + 8 + idx * 18}" width="10" height="10" fill="${color}" rx="2" />
        <text x="${pad.left + 28}" y="${pad.top + 17 + idx * 18}" fill="#e6ebf5" font-size="11">${row.model_name} (${row.holdout_metrics.roc_auc.toFixed(3)})</text>
      `;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="100%">
      <line x1="${pad.left}" y1="${pad.top + ph}" x2="${pad.left + pw}" y2="${pad.top}" stroke="#2a3558" stroke-dasharray="4 4" />
      <line x1="${pad.left}" y1="${pad.top + ph}" x2="${pad.left + pw}" y2="${pad.top + ph}" stroke="#2a3558" />
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + ph}" stroke="#2a3558" />
      ${paths}
      <text x="${pad.left + pw / 2}" y="${h - 8}" text-anchor="middle" fill="#98a4c2" font-size="11">False Positive Rate</text>
      <text x="14" y="${pad.top + ph / 2}" text-anchor="middle" transform="rotate(-90, 14, ${pad.top + ph / 2})" fill="#98a4c2" font-size="11">True Positive Rate</text>
    </svg>`;
}

function renderImportances(items) {
  const container = document.getElementById("importance-chart");
  const top = items.slice(0, 8);
  const maxImp = Math.max(...top.map((i) => i.importance), 0.01);
  const w = 500;
  const h = 270;
  const left = 165;
  const right = 45;
  const barW = w - left - right;
  const rowH = 28;

  const rows = top
    .map((item, idx) => {
      const y = 16 + idx * rowH;
      const bw = (item.importance / maxImp) * barW;
      return `
        <text x="${left - 8}" y="${y + 14}" text-anchor="end" fill="#e6ebf5" font-size="11">${item.feature}</text>
        <rect x="${left}" y="${y + 3}" width="${bw.toFixed(1)}" height="16" rx="3" fill="#5b8cff" />
        <text x="${(left + bw + 6).toFixed(1)}" y="${y + 14}" fill="#98a4c2" font-size="10">${(item.importance * 100).toFixed(1)}%</text>
      `;
    })
    .join("");

  container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="100%">${rows}</svg>`;
}

function renderDriftSection(batches) {
  const normal = batches.find((b) => b.batch_name.includes("normal"));
  const drifted = batches.find((b) => b.batch_name.includes("drifted"));
  const container = document.getElementById("psi-chart");

  if (normal && drifted) {
    const features = Object.keys(normal.numeric_features).concat(["predicted_prob"]);
    const w = 960;
    const h = 250;
    const pad = { top: 28, right: 20, bottom: 52, left: 48 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const getPsi = (batch, feat) =>
      feat === "predicted_prob" ? batch.prediction_drift.psi : batch.numeric_features[feat].psi;

    const maxPsi = Math.max(
      0.35,
      ...features.map((f) => Math.max(getPsi(normal, f), getPsi(drifted, f)))
    );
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

  const tbody = document.querySelector("#drift-summary-table tbody");
  tbody.innerHTML = batches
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
}

initDashboard();
