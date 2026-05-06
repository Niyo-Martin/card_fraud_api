// =============================================================
// Card Fraud Detection — Frontend JS
// =============================================================
// Talks to the FastAPI backend at /api/*. The backend serves
// this file alongside index.html / logs.html, so relative URLs
// just work — no CORS hassles in production.
// =============================================================

const API_BASE = ""; // same origin

// -------------------------------------------------------------
// Generic fetch helpers
// -------------------------------------------------------------
async function apiGet(path) {
    const res = await fetch(`${API_BASE}${path}`);
    if (!res.ok) {
        const text = await res.text();
        throw new Error(`GET ${path} failed (${res.status}): ${text}`);
    }
    return res.json();
}

async function apiPost(path, body) {
    const res = await fetch(`${API_BASE}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    const json = await res.json().catch(() => ({}));
    if (!res.ok) {
        const detail = json.detail || JSON.stringify(json);
        throw new Error(`POST ${path} failed (${res.status}): ${detail}`);
    }
    return json;
}

async function apiDelete(path) {
    const res = await fetch(`${API_BASE}${path}`, { method: "DELETE" });
    if (!res.ok) {
        throw new Error(`DELETE ${path} failed (${res.status})`);
    }
    return res.json();
}

// -------------------------------------------------------------
// Utility: HTML-escape a string (prevents XSS from API output)
// -------------------------------------------------------------
function esc(s) {
    if (s === null || s === undefined) return "";
    return String(s)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

// -------------------------------------------------------------
// Format helpers
// -------------------------------------------------------------
function formatMoney(amt) {
    const n = parseFloat(amt);
    if (isNaN(n)) return amt;
    return n.toLocaleString("en-US", { style: "currency", currency: "USD" });
}

function formatPercent(p) {
    if (p === null || p === undefined || p === "") return "—";
    const n = parseFloat(p);
    if (isNaN(n)) return "—";
    return `${(n * 100).toFixed(1)}%`;
}

// -------------------------------------------------------------
// CHECKOUT PAGE LOGIC
// -------------------------------------------------------------
async function initCheckout() {
    // Load test card hint and category options in parallel
    try {
        const [cards, categories] = await Promise.all([
            apiGet("/api/test-cards?n=3"),
            apiGet("/api/categories"),
        ]);
        renderTestCards(cards);
        renderCategoryOptions(categories);
    } catch (err) {
        showError("checkout-error", "Could not load setup data: " + err.message);
    }

    // Wire up the form
    const form = document.getElementById("checkout-form");
    form.addEventListener("submit", handleSubmit);
}

function renderTestCards(cards) {
    const el = document.getElementById("test-cards-hint");
    if (!el || !cards.length) return;
    const lines = cards
        .map(c => `<strong>${esc(c.name)}</strong>: ${esc(c.cc_num)}`)
        .join("  |  ");
    el.innerHTML = `🧪 Test cards available — ${lines}`;
}

function renderCategoryOptions(categories) {
    const sel = document.getElementById("category");
    if (!sel) return;
    sel.innerHTML = categories
        .map(c => `<option value="${esc(c.code)}">${esc(c.label)}</option>`)
        .join("");
}

async function handleSubmit(e) {
    e.preventDefault();

    const form = e.target;
    const submitBtn = form.querySelector("button[type=submit]");
    const errorBox = document.getElementById("checkout-error");
    errorBox.classList.add("hidden");

    const payload = {
        cardholder_name: form.cardholder_name.value.trim(),
        card_number: form.card_number.value.replace(/[\s-]/g, ""),
        expiry: form.expiry.value.trim(),
        cvv: form.cvv.value.trim(),
        amount: parseFloat(form.amount.value),
        category: form.category.value,
    };

    // basic UX validation
    if (!payload.cardholder_name) return showError("checkout-error", "Please enter the cardholder name.");
    if (!payload.card_number)     return showError("checkout-error", "Please enter a card number.");
    if (!(payload.amount > 0))    return showError("checkout-error", "Amount must be greater than zero.");

    submitBtn.disabled = true;
    submitBtn.innerHTML = '<span class="spinner"></span>Processing...';

    try {
        const result = await apiPost("/api/predict", payload);
        renderResult(result, payload.amount, payload.category);
    } catch (err) {
        showError("checkout-error", "Request failed: " + err.message);
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerHTML = "Pay Now";
    }
}

function renderResult(result, amount, categoryCode) {
    const out = document.getElementById("result-area");
    out.innerHTML = ""; // clear previous

    // Customer view shows ONLY the decision — never the probability,
    // risk level, or SHAP reasons. Detailed analytics live on the
    // analyst dashboard (logs page) for security & UX reasons.

    if (result.error) {
        out.innerHTML = `
            <div class="result-card invalid">
                <div class="result-status">⚠️ TRANSACTION DECLINED</div>
                <div class="result-sub">${esc(result.error)}</div>
            </div>`;
        scrollTo(out);
        return;
    }

    if (result.decision === "APPROVED") {
        out.innerHTML = `
            <div class="result-card approved">
                <div class="result-status">✅ TRANSACTION APPROVED</div>
                <div class="result-sub">
                    ${formatMoney(amount)} charged to card ending **${esc(result.card_last4)}<br>
                    Thank you for your purchase.
                </div>
            </div>`;
    } else {
        out.innerHTML = `
            <div class="result-card declined">
                <div class="result-status">⛔ TRANSACTION DECLINED</div>
                <div class="result-sub">
                    For your security, this transaction was blocked.<br>
                    Please contact your bank if you believe this is an error.
                </div>
            </div>`;
    }

    scrollTo(out);
}

function scrollTo(el) {
    setTimeout(() => el.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
}

function showError(elId, message) {
    const el = document.getElementById(elId);
    if (!el) return;
    el.textContent = message;
    el.classList.remove("hidden");
}

// -------------------------------------------------------------
// LOGS PAGE LOGIC
// -------------------------------------------------------------
let CATEGORY_LABELS = {};

async function initLogs() {
    // Pretty category labels
    try {
        const cats = await apiGet("/api/categories");
        CATEGORY_LABELS = Object.fromEntries(cats.map(c => [c.code, c.label]));
    } catch (e) { /* non-fatal */ }

    // Filter handler
    const filter = document.getElementById("decision-filter");
    if (filter) filter.addEventListener("change", refreshLogs);

    // Clear button
    const clearBtn = document.getElementById("clear-logs-btn");
    if (clearBtn) clearBtn.addEventListener("click", async () => {
        if (!confirm("Clear all transaction logs?")) return;
        await apiDelete("/api/logs");
        refreshLogs();
    });

    // Initial load + auto-refresh every 5 s
    refreshLogs();
    setInterval(refreshLogs, 5000);
}

async function refreshLogs() {
    const filter = document.getElementById("decision-filter");
    const decision = filter ? filter.value : "All";
    const path = decision === "All"
        ? "/api/logs"
        : `/api/logs?decision=${encodeURIComponent(decision)}`;

    try {
        const data = await apiGet(path);
        renderStats(data.stats);
        renderLogTable(data.rows);
    } catch (err) {
        showError("logs-error", "Could not load logs: " + err.message);
    }
}

function renderStats(stats) {
    const el = document.getElementById("stats-strip");
    if (!el) return;
    el.innerHTML = `
        <div class="metric-card">
            <div class="metric-label">Total</div>
            <div class="metric-value">${stats.total.toLocaleString()}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Approved</div>
            <div class="metric-value">${stats.approved.toLocaleString()}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Declined</div>
            <div class="metric-value">${stats.declined.toLocaleString()}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Decline Rate</div>
            <div class="metric-value">${stats.decline_rate.toFixed(1)}%</div>
        </div>
    `;
}

function renderLogTable(rows) {
    const wrap = document.getElementById("logs-table-wrap");
    if (!wrap) return;

    if (!rows.length) {
        wrap.innerHTML = `<div class="empty-state">No transactions to display yet.</div>`;
        return;
    }

    const head = `
        <thead>
            <tr>
                <th>Time</th>
                <th>ID</th>
                <th>Card</th>
                <th>Customer</th>
                <th>Amount</th>
                <th>Category</th>
                <th>Decision</th>
                <th>Fraud Prob.</th>
                <th>Risk</th>
                <th>Top Reason</th>
            </tr>
        </thead>`;

    const body = rows.map(r => {
        const cat = CATEGORY_LABELS[r.category] || r.category;
        const decClass = r.decision.toLowerCase() === "approved"
            ? "approved"
            : (r.decision.toLowerCase() === "declined" ? "declined" : "invalid");
        const riskClass = (r.risk_level || "").toLowerCase();
        return `
            <tr data-txn-id="${esc(r.txn_id)}">
                <td>${esc(r.timestamp)}</td>
                <td>${esc(r.txn_id)}</td>
                <td>**${esc(r.card_last4)}</td>
                <td>${esc(r.customer_name)}</td>
                <td>${formatMoney(r.amount)}</td>
                <td>${esc(cat)}</td>
                <td><span class="pill ${decClass}">${esc(r.decision)}</span></td>
                <td>${formatPercent(r.fraud_probability)}</td>
                <td><span class="pill ${riskClass}">${esc(r.risk_level)}</span></td>
                <td>${esc(r.top_reason)}</td>
            </tr>`;
    }).join("");

    wrap.innerHTML = `<table class="logs-table">${head}<tbody>${body}</tbody></table>`;

    // Wire row clicks → drill-down modal
    wrap.querySelectorAll("tbody tr").forEach(tr => {
        tr.addEventListener("click", () => openDetailModal(tr.dataset.txnId));
    });
}

// -------------------------------------------------------------
// DETAIL MODAL (analyst drill-down)
// -------------------------------------------------------------
async function openDetailModal(txnId) {
    if (!txnId) return;
    const modal = document.getElementById("detail-modal");
    const body = document.getElementById("modal-body");
    const title = document.getElementById("modal-title");

    title.textContent = `Transaction ${txnId}`;
    body.innerHTML = `<div class="empty-state">Loading…</div>`;
    modal.classList.remove("hidden");

    try {
        const detail = await apiGet(`/api/logs/${encodeURIComponent(txnId)}`);
        body.innerHTML = renderModalBody(detail);
    } catch (err) {
        body.innerHTML = `<div class="error-banner">${esc(err.message)}</div>`;
    }
}

function renderModalBody(d) {
    const cat = CATEGORY_LABELS[d.category] || d.category;
    const decClass = (d.decision || "").toLowerCase();
    const riskClass = (d.risk_level || "").toLowerCase();
    const proba = formatPercent(d.fraud_probability);

    let html = `
        <div class="modal-section">
            <div class="modal-section-title">Decision</div>
            <div style="margin-bottom:0.5rem;">
                <span class="pill ${decClass}">${esc(d.decision)}</span>
                <span class="pill ${riskClass}" style="margin-left:0.5rem;">Risk: ${esc(d.risk_level)}</span>
            </div>
        </div>

        <div class="modal-section">
            <div class="modal-section-title">Transaction</div>
            <dl class="kv-grid">
                <dt>Time</dt><dd>${esc(d.timestamp)}</dd>
                <dt>Customer</dt><dd>${esc(d.customer_name)}</dd>
                <dt>Card</dt><dd>**${esc(d.card_last4)}</dd>
                <dt>Amount</dt><dd>${formatMoney(d.amount)}</dd>
                <dt>Category</dt><dd>${esc(cat)}</dd>
                <dt>Fraud probability</dt><dd>${proba}</dd>
            </dl>
        </div>
    `;

    const explanations = Array.isArray(d.explanations) ? d.explanations : [];
    if (explanations.length) {
        const risk = explanations.filter(e => e.direction === "fraud");
        const safe = explanations.filter(e => e.direction === "safe");

        let summary;
        if (d.decision === "APPROVED") {
            summary = (risk.length && safe.length)
                ? "The 🟢 safety signals outweighed the 🔴 risk signals — transaction approved."
                : "All signals point to a legitimate transaction.";
        } else {
            summary = (risk.length && safe.length)
                ? "The 🔴 risk signals outweighed the 🟢 safety signals — transaction blocked."
                : "Multiple risk signals detected — transaction blocked.";
        }

        html += `
            <div class="modal-section">
                <div class="modal-section-title">Why this decision?</div>
                <div class="reasons-summary">${summary}</div>
        `;
        if (risk.length) {
            html += `<div class="reasons-group-title risk">🔴 Risk factors</div>`;
            html += risk.map(e => `<div class="reason-row fraud">${esc(e.message)}</div>`).join("");
        }
        if (safe.length) {
            html += `<div class="reasons-group-title safe">🟢 Safety factors</div>`;
            html += safe.map(e => `<div class="reason-row safe">${esc(e.message)}</div>`).join("");
        }
        html += `</div>`;
    } else {
        html += `
            <div class="modal-section">
                <div class="modal-section-title">Why this decision?</div>
                <div style="color:#94a3b8;font-size:0.9rem;">
                    No explanation data stored for this transaction
                    (older log entries may pre-date this feature).
                </div>
            </div>`;
    }

    return html;
}

function initModalHandlers() {
    const modal = document.getElementById("detail-modal");
    if (!modal) return;
    document.getElementById("modal-close").addEventListener("click", closeModal);
    modal.addEventListener("click", (e) => {
        if (e.target === modal) closeModal();
    });
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") closeModal();
    });
}

function closeModal() {
    const modal = document.getElementById("detail-modal");
    if (modal) modal.classList.add("hidden");
}

// -------------------------------------------------------------
// PAGE BOOTSTRAP
// -------------------------------------------------------------
document.addEventListener("DOMContentLoaded", () => {
    if (document.body.dataset.page === "checkout") initCheckout();
    if (document.body.dataset.page === "logs") {
        initLogs();
        initModalHandlers();
    }
});