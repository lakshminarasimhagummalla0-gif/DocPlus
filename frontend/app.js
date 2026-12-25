/**
 * DocPlus — Modular Frontend Controller
 * End-to-End Flow:
 *   Upload PDF (anywhere on screen) -> Staged Inline Progress -> Auto-Select ->
 *   Chat View + Right-Side PDF Preview (Page 1) + 3 Starter Prompts ->
 *   Ask Question -> Animated Retrieval -> Editorial Answer + [p. X] Hover Tooltips ->
 *   Click [p. X] -> Expand Evidence Card + Jump PDF Preview Iframe #page=X ->
 *   One-Click Extract Structured Data / Run Self-Evaluation
 */

(() => {
  "use strict";

  const ALL_SCOPE = "__all__";
  const MAX_FILE_BYTES = 25 * 1024 * 1024;
  const THEME_KEY = "docplus_theme";
  const TOKEN_KEY = "docplus_token";

  const state = {
    theme: localStorage.getItem(THEME_KEY) || "dark",
    token: localStorage.getItem(TOKEN_KEY) || "",
    user: null,
    authMode: "login", // "login" | "signup"
    sidebarCollapsed: false,
    activeView: "chat",
    selectedDocId: ALL_SCOPE,
    documents: [],
    totalChunks: 0,
    messages: [],
    extraction: null,
    analytics: null,
    health: null,
    lastLatencyMs: null,
    uploadingRow: null, // { filename, stage }
    pdfPanel: {
      open: false,
      mode: "pdf", // "pdf" | "text"
      docId: null,
      page: 1,
      reloadNonce: 0,
    },
    evalPrefill: null,
    isSending: false,
    isExtracting: false,
    isEvaluating: false,
    confirmCallback: null,
  };

  const $ = (id) => document.getElementById(id);
  const el = {
    authScreen: $("auth-screen"),
    authThemeToggle: $("auth-theme-toggle"),
    authHeading: $("auth-heading"),
    authSub: $("auth-sub"),
    authTabLogin: $("auth-tab-login"),
    authTabSignup: $("auth-tab-signup"),
    authForm: $("auth-form"),
    authNameGroup: $("auth-name-group"),
    authName: $("auth-name"),
    authEmail: $("auth-email"),
    authPassword: $("auth-password"),
    authError: $("auth-error"),
    authSubmitBtn: $("auth-submit-btn"),
    appShell: $("app-shell"),
    userAvatar: $("user-avatar"),
    userName: $("user-name"),
    userEmail: $("user-email"),
    logoutBtn: $("logout-btn"),
    globalDropOverlay: $("global-drop-overlay"),
    sidebar: $("sidebar"),
    sidebarBackdrop: $("sidebar-backdrop"),
    sidebarCollapseBtn: $("sidebar-collapse-btn"),
    sidebarExpandBtn: $("sidebar-expand-btn"),
    mobileMenuBtn: $("mobile-menu-btn"),
    fileInput: $("file-input"),
    uploadBtn: $("upload-btn"),
    sidebarDocCount: $("sidebar-doc-count"),
    scopeAllBtn: $("scope-all-btn"),
    scopeAllChunks: $("scope-all-chunks"),
    docList: $("doc-list"),
    themeToggleBtn: $("theme-toggle-btn"),
    themeIconSun: $("theme-icon-sun"),
    themeIconMoon: $("theme-icon-moon"),
    themeLabel: $("theme-label"),
    healthBtn: $("health-btn"),
    healthDot: $("health-dot"),
    healthLabel: $("health-label"),
    crumbView: $("crumb-view"),
    crumbDoc: $("crumb-doc"),
    headerLatency: $("header-latency"),
    pdfPreviewToggle: $("pdf-preview-toggle"),
    headerActionBtn: $("header-action-btn"),
    statusBanner: $("status-banner"),
    statusBannerDot: $("status-banner-dot"),
    statusBannerText: $("status-banner-text"),
    bannerRetryBtn: $("banner-retry-btn"),
    bannerSettingsBtn: $("banner-settings-btn"),
    chatScroll: $("chat-scroll"),
    chatThread: $("chat-thread"),
    chatInput: $("chat-input"),
    chatTopK: $("chat-topk"),
    exportChatBtn: $("export-chat-btn"),
    clearChatBtn: $("clear-chat-btn"),
    chatSendBtn: $("chat-send-btn"),
    sendIcon: $("send-icon"),
    sendSpinner: $("send-spinner"),
    pdfPanel: $("pdf-panel"),
    pdfPanelName: $("pdf-panel-name"),
    pdfPanelPage: $("pdf-panel-page"),
    pdfModeToggle: $("pdf-mode-toggle"),
    pdfPrevBtn: $("pdf-prev-btn"),
    pdfNextBtn: $("pdf-next-btn"),
    pdfOpenLink: $("pdf-open-link"),
    pdfCloseBtn: $("pdf-close-btn"),
    pdfPanelBody: $("pdf-panel-body"),
    extractSub: $("extract-sub"),
    extractCsvBtn: $("extract-csv-btn"),
    extractJsonBtn: $("extract-json-btn"),
    extractRunBtn: $("extract-run-btn"),
    extractContent: $("extract-content"),
    analyticsDbTag: $("analytics-db-tag"),
    refreshAnalyticsBtn: $("refresh-analytics-btn"),
    kpiGrid: $("kpi-grid"),
    latencyChart: $("latency-chart"),
    chunkBreakdown: $("chunk-breakdown"),
    evalRatesInline: $("eval-rates-inline"),
    evalForm: $("eval-form"),
    evalDocSelect: $("eval-doc-select"),
    evalQuestion: $("eval-question"),
    evalKeyword: $("eval-keyword"),
    evalSubmitBtn: $("eval-submit-btn"),
    evalResultBanner: $("eval-result-banner"),
    evalTableWrap: $("eval-table-wrap"),
    citeTooltip: $("cite-tooltip"),
    confirmModal: $("confirm-modal"),
    confirmTitle: $("confirm-title"),
    confirmBody: $("confirm-body"),
    confirmOkBtn: $("confirm-ok-btn"),
    settingsModal: $("settings-modal"),
    healthRows: $("health-rows"),
    geminiKeyForm: $("gemini-key-form"),
    geminiKeyInput: $("gemini-key-input"),
    geminiSaveBtn: $("gemini-save-btn"),
    retryMysqlBtn: $("retry-mysql-btn"),
    recheckHealthBtn: $("recheck-health-btn"),
    toastContainer: $("toast-container"),
  };

  // Lookup map so hovering [p. X] shows instant rich snippet tooltip
  const citationIndex = new Map();

  // -------------------------------------------------------------------------
  // Utilities
  // -------------------------------------------------------------------------
  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtNum(n) {
    return Number(n || 0).toLocaleString("en-US");
  }

  function getDocById(id) {
    return state.documents.find((d) => d.id === id) || null;
  }

  function getSelectedDoc() {
    return state.selectedDocId === ALL_SCOPE ? null : getDocById(state.selectedDocId);
  }

  function scopeDisplayName() {
    const d = getSelectedDoc();
    return d ? d.filename : "All Documents";
  }

  function sanitizeBase(name) {
    return String(name || "document").replace(/\.pdf$/i, "").replace(/[^a-zA-Z0-9_-]+/g, "_").slice(0, 60);
  }

  // Safe Markdown renderer with crisp monospace inline [p. X] chips
  function renderMarkdown(rawText, msgUid) {
    let text = esc(rawText || "");
    const codeBlocks = [];
    text = text.replace(/```([\w-]*)\n([\s\S]*?)```/g, (_m, _lang, code) => {
      const tok = `\u0000CB${codeBlocks.length}\u0000`;
      codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`);
      return tok;
    });

    const inline = (line) => {
      let out = line;
      out = out.replace(/`([^`\n]+)`/g, "<code>$1</code>");
      out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      out = out.replace(/(^|[^\*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
      // Replace `(filename.pdf, Page 4)` or `(Page 4)` with `[p. 4]` clickable monospace chip
      out = out.replace(
        /\(([^()\n]{1,90}?,\s*)?Pages?\s*(\d+)(?:\s*[-–,]\s*\d+)?\)/gi,
        (_m, filePart, pageNum) => {
          const safeFile = (filePart || "").replace(/,\s*$/, "").trim();
          return `<button type="button" class="cite-chip" data-msg-uid="${msgUid}" data-page="${pageNum}" data-file="${esc(safeFile)}">[p. ${pageNum}]</button>`;
        }
      );
      return out;
    };

    const lines = text.split("\n");
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const t = lines[i].trim();
      if (!t) { i++; continue; }

      const cb = t.match(/^\u0000CB(\d+)\u0000$/);
      if (cb) { out.push(codeBlocks[Number(cb[1])]); i++; continue; }

      const hd = t.match(/^(#{1,4})\s+(.+)$/);
      if (hd) {
        const tag = hd[1].length <= 2 ? "h3" : "h4";
        out.push(`<${tag}>${inline(hd[2])}</${tag}>`);
        i++; continue;
      }

      if (t.includes("|") && i + 1 < lines.length && /^\|?[\s:-]+\|[\s|:-]+\|?$/.test(lines[i + 1].trim())) {
        const splitRow = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
        const head = splitRow(lines[i]);
        i += 2;
        const body = [];
        while (i < lines.length && lines[i].trim().includes("|")) { body.push(splitRow(lines[i])); i++; }
        out.push(`<table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${body.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`);
        continue;
      }

      if (/^[-*•]\s+/.test(t)) {
        const items = [];
        while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
          items.push(`<li>${inline(lines[i].trim().replace(/^[-*•]\s+/, ""))}</li>`);
          i++;
        }
        out.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      if (/^\d+\.\s+/.test(t)) {
        const items = [];
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items.push(`<li>${inline(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>`);
          i++;
        }
        out.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      const para = [];
      while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s+|[-*•]\s+|\d+\.\s+|\u0000CB)/.test(lines[i].trim())) {
        if (lines[i].trim().includes("|") && i + 1 < lines.length && /^\|?[\s:-]+\|[\s|:-]+\|?$/.test(lines[i + 1].trim())) break;
        para.push(inline(lines[i].trim()));
        i++;
      }
      out.push(`<p>${para.join("<br/>")}</p>`);
    }

    return out.join("");
  }

  // -------------------------------------------------------------------------
  // API Client
  // -------------------------------------------------------------------------
  async function api(url, options = {}) {
    const authHeaders = state.token ? { Authorization: `Bearer ${state.token}` } : {};
    const cfg = {
      credentials: "same-origin",
      ...options,
      headers: {
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...authHeaders,
        ...(options.headers || {}),
      },
    };
    let res;
    try {
      res = await fetch(url, cfg);
    } catch (_e) {
      throw new Error("Cannot reach DocPlus backend on port 8000.");
    }
    const ct = res.headers.get("content-type") || "";
    const data = ct.includes("application/json") ? await res.json() : null;
    if (res.status === 401 && !url.startsWith("/api/auth/login") && !url.startsWith("/api/auth/signup")) {
      showAuthScreen("login");
      const err = new Error(data?.detail || "Please sign in to continue.");
      err.status = 401;
      throw err;
    }
    if (!res.ok) {
      const err = new Error(data?.detail || data?.message || `Error ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  // -------------------------------------------------------------------------
  // Authentication Flow (Signup / Login / Logout)
  // -------------------------------------------------------------------------
  function setAuthMode(mode) {
    state.authMode = mode === "signup" ? "signup" : "login";
    const isSignup = state.authMode === "signup";
    el.authTabLogin.classList.toggle("active", !isSignup);
    el.authTabSignup.classList.toggle("active", isSignup);
    el.authTabLogin.setAttribute("aria-selected", String(!isSignup));
    el.authTabSignup.setAttribute("aria-selected", String(isSignup));
    el.authNameGroup.classList.toggle("hidden", !isSignup);
    el.authHeading.textContent = isSignup ? "Create your DocPlus account" : "Sign in to your workspace";
    el.authSubmitBtn.textContent = isSignup ? "Create account" : "Sign in";
    el.authPassword.autocomplete = isSignup ? "new-password" : "current-password";
    el.authError.classList.add("hidden");
  }

  function showAuthScreen(mode = "login") {
    state.user = null;
    state.token = "";
    localStorage.removeItem(TOKEN_KEY);
    setAuthMode(mode);
    el.appShell.classList.add("hidden");
    el.authScreen.classList.remove("hidden");
  }

  function showWorkspace(user) {
    state.user = user;
    const initials = (user.full_name || user.email || "U")
      .trim()
      .split(/\s+/)
      .slice(0, 2)
      .map((s) => s[0]?.toUpperCase() || "")
      .join("");
    el.userAvatar.textContent = initials || "U";
    el.userName.textContent = user.full_name || "User";
    el.userEmail.textContent = user.email || "";
    el.authScreen.classList.add("hidden");
    el.appShell.classList.remove("hidden");
  }

  async function handleAuthSubmit(e) {
    e.preventDefault();
    el.authError.classList.add("hidden");
    const isSignup = state.authMode === "signup";
    const email = el.authEmail.value.trim();
    const password = el.authPassword.value;
    const fullName = el.authName.value.trim();

    if (isSignup && fullName.length < 2) {
      el.authError.textContent = "Please enter your full name.";
      el.authError.classList.remove("hidden");
      return;
    }
    if (!email || !password) {
      el.authError.textContent = "Please enter both email and password.";
      el.authError.classList.remove("hidden");
      return;
    }

    el.authSubmitBtn.disabled = true;
    el.authSubmitBtn.textContent = isSignup ? "Creating…" : "Signing in…";
    try {
      const endpoint = isSignup ? "/api/auth/signup" : "/api/auth/login";
      const body = isSignup ? { full_name: fullName, email, password } : { email, password };
      const data = await api(endpoint, { method: "POST", body: JSON.stringify(body) });
      state.token = data.token || "";
      if (state.token) localStorage.setItem(TOKEN_KEY, state.token);
      el.authPassword.value = "";
      showWorkspace(data.user);
      toast(isSignup ? `Welcome to DocPlus, ${data.user.full_name}` : `Signed in as ${data.user.email}`, "success", 2800);
      await bootWorkspace();
    } catch (err) {
      el.authError.textContent = err.message;
      el.authError.classList.remove("hidden");
    } finally {
      el.authSubmitBtn.disabled = false;
      el.authSubmitBtn.textContent = isSignup ? "Create account" : "Sign in";
    }
  }

  async function handleLogout() {
    try { await api("/api/auth/logout", { method: "POST" }); } catch (_e) {}
    state.documents = [];
    state.messages = [];
    state.extraction = null;
    state.selectedDocId = ALL_SCOPE;
    closePdfPanel();
    showAuthScreen("login");
    toast("Signed out", "info", 2000);
  }

  // -------------------------------------------------------------------------
  // Toasts & Modals
  // -------------------------------------------------------------------------
  function toast(message, type = "info", ms = 3600) {
    const node = document.createElement("div");
    node.className = "toast";
    const dotColors = { success: "var(--success)", error: "var(--danger)", warning: "var(--warning)", info: "var(--accent)" };
    node.innerHTML = `<span class="status-dot" style="background:${dotColors[type] || dotColors.info}"></span><span>${esc(message)}</span>`;
    el.toastContainer.appendChild(node);
    setTimeout(() => node.remove(), ms);
  }

  function confirmAction(title, body, okLabel, onOk) {
    el.confirmTitle.textContent = title;
    el.confirmBody.textContent = body;
    el.confirmOkBtn.textContent = okLabel;
    state.confirmCallback = onOk;
    el.confirmModal.classList.remove("hidden");
  }

  function closeModal(id) {
    $(id)?.classList.add("hidden");
    if (id === "confirm-modal") state.confirmCallback = null;
  }

  // -------------------------------------------------------------------------
  // Theme & Sidebar Shell
  // -------------------------------------------------------------------------
  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    localStorage.setItem(THEME_KEY, state.theme);
    el.themeIconSun.classList.toggle("hidden", state.theme === "light");
    el.themeIconMoon.classList.toggle("hidden", state.theme === "dark");
    el.themeLabel.textContent = state.theme === "dark" ? "Light" : "Dark";
  }

  function setSidebarCollapsed(collapsed) {
    state.sidebarCollapsed = collapsed;
    el.sidebar.classList.toggle("collapsed", collapsed);
    el.sidebarExpandBtn.classList.toggle("hidden", !collapsed);
  }

  function setMobileSidebar(open) {
    el.sidebar.classList.toggle("mobile-open", open);
    el.sidebarBackdrop.classList.toggle("open", open);
  }

  // -------------------------------------------------------------------------
  // Header Breadcrumb & View Switching
  // -------------------------------------------------------------------------
  function syncHeader() {
    const viewLabels = { chat: "Chat", extract: "Structured Data", analytics: "Analytics" };
    el.crumbView.textContent = viewLabels[state.activeView] || "Chat";
    el.crumbDoc.textContent = scopeDisplayName();

    el.pdfPreviewToggle.classList.toggle("hidden", state.activeView !== "chat");
    el.pdfPreviewToggle.classList.toggle("active-toggle", state.pdfPanel.open);

    if (state.lastLatencyMs != null) {
      el.headerLatency.classList.remove("hidden");
      el.headerLatency.textContent = `${fmtNum(state.lastLatencyMs)} ms`;
    } else {
      el.headerLatency.classList.add("hidden");
    }

    if (state.activeView === "chat") {
      el.headerActionBtn.textContent = "Extract Data";
      el.headerActionBtn.classList.remove("hidden");
    } else if (state.activeView === "extract") {
      el.headerActionBtn.textContent = "Back to Chat";
      el.headerActionBtn.classList.remove("hidden");
    } else {
      el.headerActionBtn.textContent = "Back to Chat";
      el.headerActionBtn.classList.remove("hidden");
    }

    document.querySelectorAll(".nav-link").forEach((n) => n.classList.toggle("active", n.dataset.view === state.activeView));
    el.scopeAllBtn.classList.toggle("active", state.selectedDocId === ALL_SCOPE);
    el.sidebarDocCount.textContent = String(state.documents.length);
    el.scopeAllChunks.textContent = fmtNum(state.totalChunks);

    // Keep evaluation select synced
    const prev = el.evalDocSelect.value;
    el.evalDocSelect.innerHTML =
      `<option value="">Select document…</option>` +
      state.documents.map((d) => `<option value="${esc(d.id)}">${esc(d.filename)}</option>`).join("");
    const activeDoc = getSelectedDoc();
    if (state.evalPrefill?.docId && getDocById(state.evalPrefill.docId)) el.evalDocSelect.value = state.evalPrefill.docId;
    else if (activeDoc) el.evalDocSelect.value = activeDoc.id;
    else if (prev && getDocById(prev)) el.evalDocSelect.value = prev;
    else if (state.documents.length) el.evalDocSelect.value = state.documents[0].id;
  }

  function switchView(viewName, options = {}) {
    state.activeView = viewName;
    document.querySelectorAll(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${viewName}`));
    syncHeader();

    if (viewName === "extract") {
      loadExtraction(Boolean(options.autoExtract));
    } else if (viewName === "analytics") {
      loadAnalytics();
      if (state.evalPrefill) {
        el.evalDocSelect.value = state.evalPrefill.docId || el.evalDocSelect.value;
        el.evalQuestion.value = state.evalPrefill.question || "";
        el.evalKeyword.focus();
        state.evalPrefill = null;
      }
    } else {
      scrollChatBottom();
    }
  }

  // -------------------------------------------------------------------------
  // Health & Settings
  // -------------------------------------------------------------------------
  async function loadHealth() {
    try {
      const h = await api("/api/health");
      state.health = h;
      const db = h.mysql || {};
      const gem = h.gemini || {};

      if (db.backend === "mysql" && gem.configured && gem.valid !== false) {
        el.healthDot.className = "status-dot dot-ready";
        el.healthLabel.textContent = "All ready";
        el.statusBanner.classList.add("hidden");
      } else if (db.connected) {
        el.healthDot.className = "status-dot dot-ready";
        el.healthLabel.textContent = db.backend === "mysql" ? "MySQL" : "Local DB";
        const notes = [];
        if (db.fallback_active) notes.push("MySQL disconnected — running on local SQLite storage");
        if (!gem.configured) notes.push("GEMINI_API_KEY not set — using local FAISS extractive mode");
        else if (gem.valid === false) notes.push(`GEMINI_API_KEY invalid (${gem.error || "check key"})`);
        if (notes.length) {
          el.statusBanner.classList.remove("hidden");
          el.statusBannerDot.className = "status-dot dot-warning";
          el.statusBannerText.textContent = notes.join(" · ");
        } else {
          el.statusBanner.classList.add("hidden");
        }
      } else {
        el.healthDot.className = "status-dot dot-error";
        el.healthLabel.textContent = "Offline";
        el.statusBanner.classList.remove("hidden");
        el.statusBannerDot.className = "status-dot dot-error";
        el.statusBannerText.textContent = "Database disconnected. Start MySQL or check Settings.";
      }

      renderHealthModal();
    } catch (_err) {
      el.healthDot.className = "status-dot dot-error";
      el.healthLabel.textContent = "Offline";
    }
  }

  function renderHealthModal() {
    const h = state.health;
    if (!h) return;
    const db = h.mysql || {};
    const gem = h.gemini || {};
    const vs = h.vector_store || {};
    el.healthRows.innerHTML = `
      <div class="health-row">
        <div>
          <div class="health-row-title">Database</div>
          <div class="health-row-sub">${db.backend === "mysql" ? `MySQL ${esc(db.host)}:${esc(db.port)}/${esc(db.database)}` : `Local SQLite (${esc(db.database)}) — auto fallback active`}</div>
        </div>
        <span class="badge ${db.connected ? "badge-hit" : "badge-miss"}">${db.backend === "mysql" ? "MySQL" : "SQLite"}</span>
      </div>
      <div class="health-row">
        <div>
          <div class="health-row-title">Language Model</div>
          <div class="health-row-sub">${gem.configured ? (gem.valid === false ? `Key error: ${esc(gem.error || "rejected")}` : `${esc(gem.model)} connected via google-genai`) : "No API key — local extractive RAG & parser active"}</div>
        </div>
        <span class="badge ${gem.configured && gem.valid !== false ? "badge-hit" : (gem.valid === false ? "badge-miss" : "badge-warn")}">${gem.configured && gem.valid !== false ? "Active" : (gem.valid === false ? "Invalid" : "Local")}</span>
      </div>
      <div class="health-row">
        <div>
          <div class="health-row-title">FAISS Vector Index</div>
          <div class="health-row-sub">${fmtNum(vs.indexed_vectors)} chunks · ${esc(vs.embedding_model)}</div>
        </div>
        <span class="badge badge-neutral">${vs.model_loaded ? "Warm" : "Ready"}</span>
      </div>`;
  }

  // -------------------------------------------------------------------------
  // Documents & Staged Upload Flow
  // -------------------------------------------------------------------------
  function renderDocList() {
    const rows = [];

    // Inline staged progress row during upload -> parse -> embed
    if (state.uploadingRow) {
      rows.push(`
        <div class="doc-row uploading">
          <span class="doc-row-dot processing"></span>
          <div class="doc-row-main">
            <span class="doc-row-name">${esc(state.uploadingRow.filename)}</span>
            <span class="doc-row-stage">${esc(state.uploadingRow.stage)}</span>
          </div>
        </div>`);
    }

    state.documents.forEach((doc) => {
      const active = doc.id === state.selectedDocId ? "active" : "";
      rows.push(`
        <div class="doc-row ${active}" role="listitem" data-doc-id="${esc(doc.id)}" title="${esc(doc.filename)}">
          <span class="doc-row-dot"></span>
          <div class="doc-row-main">
            <span class="doc-row-name">${esc(doc.filename)}</span>
          </div>
          <span class="mono doc-row-badge">${doc.total_pages}p</span>
          <button type="button" class="doc-row-delete" data-del-id="${esc(doc.id)}" data-del-name="${esc(doc.filename)}" title="Delete" aria-label="Delete ${esc(doc.filename)}">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/></svg>
          </button>
        </div>`);
    });

    if (!rows.length) {
      el.docList.innerHTML = `<div class="sidebar-empty-hint">No PDFs yet. Upload a document to start asking questions.</div>`;
      return;
    }

    el.docList.innerHTML = rows.join("");

    el.docList.querySelectorAll(".doc-row[data-doc-id]").forEach((row) => {
      row.addEventListener("click", (e) => {
        if (e.target.closest(".doc-row-delete")) return;
        selectDocument(row.dataset.docId);
        setMobileSidebar(false);
      });
    });

    el.docList.querySelectorAll(".doc-row-delete").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const id = btn.dataset.delId;
        const name = btn.dataset.delName;
        confirmAction(
          "Delete document?",
          `Remove "${name}" along with its indexed chunks, chat history, and extracted data.`,
          "Delete",
          () => deleteDocument(id, name)
        );
      });
    });
  }

  async function loadDocuments() {
    try {
      const data = await api("/api/documents");
      state.documents = data.documents || [];
      state.totalChunks = data.total_chunks || 0;
      if (state.selectedDocId !== ALL_SCOPE && !getDocById(state.selectedDocId)) {
        state.selectedDocId = ALL_SCOPE;
      }
      renderDocList();
      syncHeader();
    } catch (err) {
      el.docList.innerHTML = `<div class="sidebar-empty-hint">${esc(err.message)}</div>`;
    }
  }

  async function selectDocument(docId, options = {}) {
    state.selectedDocId = docId || ALL_SCOPE;
    state.extraction = null;
    renderDocList();
    syncHeader();

    if (options.openPdf && docId && docId !== ALL_SCOPE) {
      openPdfPanel(docId, options.page || 1);
    } else if (state.pdfPanel.open && docId && docId !== ALL_SCOPE) {
      openPdfPanel(docId, 1);
    } else if (state.pdfPanel.open && docId === ALL_SCOPE) {
      renderPdfPanelContent();
    }

    if (state.activeView === "chat") await loadChatHistory();
    else if (state.activeView === "extract") await loadExtraction(false);
  }

  // Upload with staged inline status labels -> auto-select -> Chat + PDF Preview Page 1
  function uploadPdfFile(file) {
    if (!file || state.uploadingRow) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) return toast("Only PDF files are supported.", "error");
    if (file.size === 0) return toast("The selected PDF is empty.", "error");
    if (file.size > MAX_FILE_BYTES) return toast("File exceeds the 25 MB limit.", "error");

    state.uploadingRow = { filename: file.name, stage: "Uploading…" };
    renderDocList();

    let stageTimer1 = null;
    let stageTimer2 = null;

    const formData = new FormData();
    formData.append("file", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload", true);
    xhr.withCredentials = true;
    if (state.token) xhr.setRequestHeader("Authorization", `Bearer ${state.token}`);

    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && evt.loaded >= evt.total) {
        if (state.uploadingRow) {
          state.uploadingRow.stage = "Parsing pages…";
          renderDocList();
        }
        stageTimer1 = setTimeout(() => {
          if (state.uploadingRow) {
            state.uploadingRow.stage = "Chunking & Embedding…";
            renderDocList();
          }
        }, 900);
      }
    };

    xhr.onload = async () => {
      clearTimeout(stageTimer1);
      clearTimeout(stageTimer2);
      state.uploadingRow = null;
      el.fileInput.value = "";

      let payload = null;
      try { payload = JSON.parse(xhr.responseText || "{}"); } catch (_e) {}

      if (xhr.status >= 200 && xhr.status < 300 && payload?.document) {
        toast(`Ready: ${payload.document.filename} (${payload.document.total_pages}p)`, "success");
        await loadDocuments();
        // End-to-End Flow #1: Auto-select, switch to Chat, open PDF Preview Page 1
        state.activeView = "chat";
        document.querySelectorAll(".view-panel").forEach((p) => p.classList.toggle("active", p.id === "view-chat"));
        await selectDocument(payload.document.id, { openPdf: true, page: 1 });
        loadHealth();
      } else {
        renderDocList();
        toast(payload?.detail || `Upload failed (${xhr.status})`, "error", 5000);
      }
    };

    xhr.onerror = () => {
      clearTimeout(stageTimer1);
      clearTimeout(stageTimer2);
      state.uploadingRow = null;
      el.fileInput.value = "";
      renderDocList();
      toast("Network error during upload.", "error");
    };

    xhr.send(formData);
  }

  async function loadSamplePdf() {
    if (state.uploadingRow) return;
    state.uploadingRow = { filename: "NovaCore_Q4_2026_Executive_Report.pdf", stage: "Chunking & Embedding…" };
    renderDocList();
    try {
      const res = await api("/api/sample-pdf", { method: "POST" });
      state.uploadingRow = null;
      toast(`Ready: ${res.document.filename} (${res.document.total_pages}p)`, "success");
      await loadDocuments();
      state.activeView = "chat";
      document.querySelectorAll(".view-panel").forEach((p) => p.classList.toggle("active", p.id === "view-chat"));
      await selectDocument(res.document.id, { openPdf: true, page: 1 });
      loadHealth();
    } catch (err) {
      state.uploadingRow = null;
      renderDocList();
      toast(err.message, "error");
    }
  }

  async function deleteDocument(docId, name) {
    try {
      await api(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
      toast(`Deleted "${name}"`, "success");
      if (state.selectedDocId === docId) state.selectedDocId = ALL_SCOPE;
      if (state.pdfPanel.docId === docId) {
        state.pdfPanel.docId = null;
        state.pdfPanel.open = false;
        el.pdfPanel.classList.add("hidden");
      }
      await loadDocuments();
      if (state.activeView === "chat") await loadChatHistory();
      if (state.activeView === "extract") await loadExtraction(false);
      if (state.activeView === "analytics") await loadAnalytics();
      loadHealth();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // -------------------------------------------------------------------------
  // Right-Side Collapsible PDF Preview Panel (iframe #page=X + Text fallback)
  // -------------------------------------------------------------------------
  function openPdfPanel(docId, page = 1) {
    const targetDoc = getDocById(docId) || getSelectedDoc() || state.documents[0];
    if (!targetDoc) {
      state.pdfPanel.open = true;
      state.pdfPanel.docId = null;
      el.pdfPanel.classList.remove("hidden");
      renderPdfPanelContent();
      syncHeader();
      return;
    }

    const clamped = Math.max(1, Math.min(Number(page || 1), Number(targetDoc.total_pages || 1)));
    state.pdfPanel.open = true;
    state.pdfPanel.docId = targetDoc.id;
    state.pdfPanel.page = clamped;
    state.pdfPanel.reloadNonce += 1;

    el.pdfPanel.classList.remove("hidden");
    renderPdfPanelContent();
    syncHeader();
  }

  function closePdfPanel() {
    state.pdfPanel.open = false;
    el.pdfPanel.classList.add("hidden");
    syncHeader();
  }

  async function renderPdfPanelContent() {
    const doc = state.pdfPanel.docId ? getDocById(state.pdfPanel.docId) : getSelectedDoc();
    if (!doc) {
      el.pdfPanelName.textContent = "No document selected";
      el.pdfPanelPage.textContent = "—";
      el.pdfPrevBtn.disabled = true;
      el.pdfNextBtn.disabled = true;
      el.pdfOpenLink.href = "#";
      el.pdfPanelBody.innerHTML = `<div class="pdf-empty-view">Select or upload a PDF to preview pages side-by-side.</div>`;
      return;
    }

    const page = state.pdfPanel.page || 1;
    const total = Number(doc.total_pages || 1);
    const pdfUrl = `/api/documents/${encodeURIComponent(doc.id)}/file`;

    el.pdfPanelName.textContent = doc.filename;
    el.pdfPanelPage.textContent = `p. ${page} / ${total}`;
    el.pdfPrevBtn.disabled = page <= 1;
    el.pdfNextBtn.disabled = page >= total;
    el.pdfOpenLink.href = `${pdfUrl}#page=${page}`;
    el.pdfModeToggle.textContent = state.pdfPanel.mode === "pdf" ? "Text" : "PDF";

    if (state.pdfPanel.mode === "pdf") {
      // Unique query param `v` ensures Chromium PDF viewer jumps reliably when #page changes
      el.pdfPanelBody.innerHTML = `<iframe class="pdf-iframe" title="${esc(doc.filename)} page ${page}" src="${pdfUrl}?v=${state.pdfPanel.reloadNonce}#page=${page}"></iframe>`;
    } else {
      el.pdfPanelBody.innerHTML = `<div class="pdf-text-view"><div class="skeleton skel-line" style="width:90%"></div><div class="skeleton skel-line" style="width:82%"></div><div class="skeleton skel-line" style="width:74%"></div></div>`;
      try {
        const pg = await api(`/api/documents/${encodeURIComponent(doc.id)}/pages/${page}`);
        el.pdfPanelBody.innerHTML = `<div class="pdf-text-view">${esc(pg.text)}</div>`;
      } catch (err) {
        el.pdfPanelBody.innerHTML = `<div class="pdf-empty-view">${esc(err.message)}</div>`;
      }
    }
  }

  // -------------------------------------------------------------------------
  // VIEW 1: Chat Reading Column & Citation Flow
  // -------------------------------------------------------------------------
  function scrollChatBottom() {
    requestAnimationFrame(() => { el.chatScroll.scrollTop = el.chatScroll.scrollHeight; });
  }

  function buildStarterPrompts(doc) {
    if (!doc) {
      return [
        "Summarize the key takeaways across documents",
        "List all dates and deadlines",
        "Find financial totals and key figures",
      ];
    }
    const lower = doc.filename.toLowerCase();
    if (lower.includes("report") || lower.includes("finance") || lower.includes("q4")) {
      return [
        "Summarize the key financial highlights and takeaways",
        "List all dates, milestones, and deadlines",
        "Find financial totals, ARR, and growth metrics",
      ];
    }
    return [
      `Summarize the key takeaways in ${doc.filename.replace(/\.pdf$/i, "")}`,
      "List all dates and deadlines",
      "Find financial totals and key obligations",
    ];
  }

  function renderChatEmpty() {
    const doc = getSelectedDoc();
    const hasDocs = state.documents.length > 0;

    if (!hasDocs) {
      el.chatThread.innerHTML = `
        <div class="chat-empty">
          <h1 class="chat-empty-title">Ask anything about your documents</h1>
          <p class="chat-empty-sub">Upload a PDF to index it with page-accurate FAISS citations, then read, verify, and extract structured insights side by side.</p>
          <div id="empty-dropzone" class="empty-dropzone" role="button" tabindex="0">
            <div class="empty-dropzone-icon">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
            </div>
            <div class="empty-dropzone-title">Drop a PDF here, or click to browse</div>
            <div class="empty-dropzone-meta">PDF up to 25 MB · Local embeddings · Instant preview</div>
          </div>
          <button id="empty-sample-btn" class="btn btn-ghost btn-sm" type="button">Or load a 5-page sample PDF</button>
        </div>`;
      const dz = $("empty-dropzone");
      dz.addEventListener("click", () => el.fileInput.click());
      dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") el.fileInput.click(); });
      $("empty-sample-btn").addEventListener("click", loadSamplePdf);
      return;
    }

    const prompts = buildStarterPrompts(doc);
    el.chatThread.innerHTML = `
      <div class="chat-empty">
        <h1 class="chat-empty-title">Ask anything about your documents</h1>
        <p class="chat-empty-sub">${doc ? `Querying <strong>${esc(doc.filename)}</strong> (${doc.total_pages} pages). Click any <code>[p. X]</code> badge in answers to jump straight to that page.` : `Querying across all ${state.documents.length} uploaded PDFs.`}</p>
        <div class="starter-chips">
          ${prompts
            .map(
              (p) => `<button type="button" class="starter-chip" data-prompt="${esc(p)}">
                <span>${esc(p)}</span>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>
              </button>`
            )
            .join("")}
        </div>
      </div>`;

    el.chatThread.querySelectorAll(".starter-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        el.chatInput.value = btn.dataset.prompt;
        autoResize();
        sendQuestion();
      });
    });
  }

  function renderTurnHtml(msg, idx) {
    const uid = `t${msg.id ?? `x${idx}`}`;
    const citations = Array.isArray(msg.citations) ? msg.citations : [];
    const latency = Number(msg.latency_ms || 0);

    citations.forEach((c) => {
      citationIndex.set(`${uid}:${c.page_number}:${(c.filename || "").toLowerCase()}`, c);
      if (!citationIndex.has(`${uid}:${c.page_number}`)) {
        citationIndex.set(`${uid}:${c.page_number}`, c);
      }
    });

    const evidenceHtml = citations.length
      ? `<div class="evidence-strip">
          <div class="evidence-label">Sources (${citations.length})</div>
          <div class="evidence-grid">
            ${citations
              .map((c) => {
                const pct = Math.max(4, Math.min(100, Math.round(Number(c.score || 0) * 100)));
                return `
                  <div class="evidence-card" role="button" tabindex="0" data-uid="${uid}" data-page="${c.page_number}" data-doc-id="${esc(c.doc_id)}" data-file="${esc(c.filename)}">
                    <div class="evidence-top">
                      <span class="evidence-file" title="${esc(c.filename)}">${esc(c.filename)}</span>
                      <span class="mono evidence-page">p. ${c.page_number}</span>
                    </div>
                    <div class="evidence-score-row">
                      <div class="score-track"><div class="score-fill" style="width:${pct}%"></div></div>
                      <span class="mono">${Number(c.score || 0).toFixed(2)}</span>
                    </div>
                    <div class="evidence-snippet">${esc(c.snippet)}</div>
                    <div class="evidence-jump-row">
                      <button type="button" class="btn btn-secondary btn-xs jump-pdf-btn" data-doc-id="${esc(c.doc_id)}" data-page="${c.page_number}">Open PDF page ${c.page_number}</button>
                    </div>
                  </div>`;
              })
              .join("")}
          </div>
        </div>`
      : "";

    const targetDocId = state.selectedDocId !== ALL_SCOPE ? state.selectedDocId : (citations[0]?.doc_id || state.documents[0]?.id || "");

    return `
      <article class="turn" data-uid="${uid}">
        <div class="turn-user-row">
          <div class="turn-user-pill">${esc(msg.question)}</div>
        </div>

        <div class="turn-answer-meta">
          <span class="turn-answer-brand">DocPlus</span>
          <span class="mono turn-answer-latency">${fmtNum(latency)} ms</span>
          ${msg.engine_mode === "local_extractive" ? `<span class="badge badge-neutral">Local FAISS</span>` : ""}
        </div>

        <div class="prose">${renderMarkdown(msg.answer, uid)}</div>

        ${evidenceHtml}

        <div class="next-actions">
          <button type="button" class="action-chip next-extract-btn" data-doc-id="${esc(targetDocId)}">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="3" y1="9" x2="21" y2="9"/><line x1="9" y1="21" x2="9" y2="9"/></svg>
            Extract Structured Data
          </button>
          <button type="button" class="action-chip next-followup-btn">Ask Follow-up</button>
          <button type="button" class="action-chip next-eval-btn" data-doc-id="${esc(targetDocId)}" data-question="${esc(msg.question)}">Run Self-Evaluation</button>
          <button type="button" class="action-chip copy-btn" data-copy-idx="${idx}">Copy</button>
        </div>
      </article>`;
  }

  function renderChatThread() {
    citationIndex.clear();
    if (!state.messages.length) {
      state.lastLatencyMs = null;
      syncHeader();
      renderChatEmpty();
      return;
    }

    const last = state.messages[state.messages.length - 1];
    state.lastLatencyMs = last?.latency_ms ?? null;
    syncHeader();

    el.chatThread.innerHTML = state.messages.map((m, idx) => renderTurnHtml(m, idx)).join("");
    bindChatEvents();
    scrollChatBottom();
  }

  function bindChatEvents() {
    // Expand/collapse evidence card
    el.chatThread.querySelectorAll(".evidence-card").forEach((card) => {
      card.addEventListener("click", (e) => {
        if (e.target.closest(".jump-pdf-btn")) return;
        card.classList.toggle("expanded");
        openPdfPanel(card.dataset.docId, Number(card.dataset.page || 1));
      });
    });

    el.chatThread.querySelectorAll(".jump-pdf-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        openPdfPanel(btn.dataset.docId, Number(btn.dataset.page || 1));
      });
    });

    // Inline `[p. X]` badges: hover tooltip + simultaneous evidence highlight + PDF iframe jump
    el.chatThread.querySelectorAll(".cite-chip").forEach((chip) => {
      chip.addEventListener("mouseenter", () => {
        const uid = chip.dataset.msgUid;
        const page = chip.dataset.page;
        const file = (chip.dataset.file || "").toLowerCase();
        const cite = citationIndex.get(`${uid}:${page}:${file}`) || citationIndex.get(`${uid}:${page}`);
        if (!cite) return;
        const rect = chip.getBoundingClientRect();
        el.citeTooltip.innerHTML = `
          <div class="cite-tooltip-head">
            <span>${esc(cite.filename)}</span>
            <span class="mono" style="color:var(--accent)">p. ${cite.page_number} · ${Number(cite.score).toFixed(2)}</span>
          </div>
          <div>${esc((cite.snippet || "").slice(0, 180))}${(cite.snippet || "").length > 180 ? "…" : ""}</div>`;
        el.citeTooltip.style.left = `${Math.min(window.innerWidth - 316, Math.max(8, rect.left))}px`;
        el.citeTooltip.style.top = `${Math.max(8, rect.top - 108)}px`;
        el.citeTooltip.classList.remove("hidden");
      });

      chip.addEventListener("mouseleave", () => el.citeTooltip.classList.add("hidden"));

      chip.addEventListener("click", () => {
        el.citeTooltip.classList.add("hidden");
        const uid = chip.dataset.msgUid;
        const page = Number(chip.dataset.page || 1);
        const file = (chip.dataset.file || "").toLowerCase();

        const cards = Array.from(el.chatThread.querySelectorAll(`.evidence-card[data-uid="${uid}"][data-page="${page}"]`));
        const match = cards.find((c) => file && c.dataset.file.toLowerCase().includes(file)) || cards[0];
        if (match) {
          match.classList.add("expanded", "highlight");
          match.scrollIntoView({ behavior: "smooth", block: "nearest" });
          setTimeout(() => match.classList.remove("highlight"), 1500);
          openPdfPanel(match.dataset.docId, page);
        } else if (state.selectedDocId !== ALL_SCOPE) {
          openPdfPanel(state.selectedDocId, page);
        }
      });
    });

    // End-to-End Flow #3: One-click next actions
    el.chatThread.querySelectorAll(".next-extract-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const docId = btn.dataset.docId;
        if (docId) state.selectedDocId = docId;
        switchView("extract", { autoExtract: true });
      });
    });

    el.chatThread.querySelectorAll(".next-followup-btn").forEach((b) => {
      b.addEventListener("click", () => el.chatInput.focus());
    });

    el.chatThread.querySelectorAll(".next-eval-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.evalPrefill = { docId: btn.dataset.docId, question: btn.dataset.question };
        switchView("analytics");
      });
    });

    el.chatThread.querySelectorAll(".copy-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const m = state.messages[Number(btn.dataset.copyIdx)];
        if (!m) return;
        try {
          await navigator.clipboard.writeText(m.answer);
          toast("Copied answer", "success", 2000);
        } catch (_e) {}
      });
    });
  }

  async function loadChatHistory() {
    try {
      const data = await api(`/api/history/${encodeURIComponent(state.selectedDocId)}`);
      state.messages = data.messages || [];
      renderChatThread();
    } catch (_err) {
      state.messages = [];
      renderChatThread();
    }
  }

  function appendThinkingTurn(question) {
    el.chatThread.querySelector(".chat-empty")?.remove();
    const node = document.createElement("article");
    node.id = "thinking-turn";
    node.className = "turn";
    node.innerHTML = `
      <div class="turn-user-row"><div class="turn-user-pill">${esc(question)}</div></div>
      <div class="thinking-row">
        <span class="typing-dots"><span></span><span></span><span></span></span>
        <span>Searching chunks…</span>
      </div>`;
    el.chatThread.appendChild(node);
    scrollChatBottom();
  }

  async function sendQuestion() {
    const question = el.chatInput.value.trim();
    if (!question || state.isSending) return;
    if (!state.documents.length) return toast("Upload a PDF first.", "warning");

    state.isSending = true;
    el.chatSendBtn.disabled = true;
    el.sendIcon.classList.add("hidden");
    el.sendSpinner.classList.remove("hidden");
    el.chatInput.value = "";
    autoResize();
    appendThinkingTurn(question);

    try {
      const payload = await api("/api/ask", {
        method: "POST",
        body: JSON.stringify({
          doc_id: state.selectedDocId === ALL_SCOPE ? null : state.selectedDocId,
          question,
          top_k: Number(el.chatTopK.value || 6),
        }),
      });
      state.messages.push(payload);
      renderChatThread();
    } catch (err) {
      $("thinking-turn")?.remove();
      if (!state.messages.length) renderChatEmpty();
      el.chatInput.value = question;
      autoResize();
      toast(err.message, "error", 5000);
    } finally {
      state.isSending = false;
      el.chatSendBtn.disabled = false;
      el.sendIcon.classList.remove("hidden");
      el.sendSpinner.classList.add("hidden");
      el.chatInput.focus();
    }
  }

  async function clearHistory() {
    try {
      await api(`/api/history/${encodeURIComponent(state.selectedDocId)}`, { method: "DELETE" });
      state.messages = [];
      renderChatThread();
      toast("Chat cleared", "success", 2200);
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function autoResize() {
    el.chatInput.style.height = "auto";
    el.chatInput.style.height = `${Math.min(el.chatInput.scrollHeight, 140)}px`;
  }

  // -------------------------------------------------------------------------
  // VIEW 2: Structured Data (Clean 2-Column Executive Report)
  // -------------------------------------------------------------------------
  function renderExtractSkeleton() {
    el.extractContent.innerHTML = `
      <div class="skeleton skel-line" style="width:42%;height:22px"></div>
      <div class="skeleton skel-line" style="width:94%"></div>
      <div class="skeleton skel-line" style="width:80%;margin-bottom:32px"></div>
      <div class="exec-columns">
        <div><div class="skeleton" style="height:180px"></div></div>
        <div><div class="skeleton" style="height:180px"></div></div>
      </div>`;
  }

  function setExtractExports(enabled) {
    el.extractCsvBtn.disabled = !enabled;
    el.extractJsonBtn.disabled = !enabled;
  }

  function pageJumpChip(docId, page) {
    const p = Number(page || 1);
    return `<button type="button" class="cite-chip report-page-jump" data-doc-id="${esc(docId)}" data-page="${p}">[p. ${p}]</button>`;
  }

  function renderExtraction(record) {
    const d = record.data || {};
    const dates = d.key_dates || [];
    const entities = d.key_entities || [];
    const financials = d.financial_figures || [];
    const actions = d.action_items || [];
    const docId = record.doc_id;

    setExtractExports(true);
    el.extractRunBtn.disabled = false;
    el.extractRunBtn.textContent = "Re-extract";
    el.extractSub.textContent = `${record.filename} · ${fmtNum(record.latency_ms)} ms`;

    const priorityBadge = (p) => {
      const s = String(p || "").toLowerCase();
      if (s.includes("high")) return "badge-miss";
      if (s.includes("low")) return "badge-neutral";
      return "badge-warn";
    };

    el.extractContent.innerHTML = `
      <div class="exec-summary-block">
        <div class="exec-meta-row">
          <span class="badge badge-accent">${esc(d.document_type || "Document")}</span>
          <span class="mono badge badge-neutral">${fmtNum(record.latency_ms)} ms</span>
          <span class="badge badge-neutral">${record.engine_mode === "gemini" ? "Gemini 2.5 Flash" : "Local Parser"}</span>
        </div>
        <h2 class="exec-doc-title">${esc(d.document_title || record.filename)}</h2>
        <p class="exec-summary-text">${esc(d.executive_summary || "")}</p>
      </div>

      <div class="exec-columns">
        <div>
          <div class="report-section">
            <div class="report-section-head">
              <span class="report-section-title">Key Dates</span>
              <span class="mono muted-xs">${dates.length}</span>
            </div>
            ${dates.length
              ? `<div class="timeline">${dates.map((dt) => `
                  <div class="timeline-item">
                    <div class="timeline-date mono">${esc(dt.date)} ${pageJumpChip(docId, dt.page)}</div>
                    <div class="timeline-event">${esc(dt.event)}</div>
                  </div>`).join("")}</div>`
              : `<div class="muted-xs">No explicit dates identified.</div>`}
          </div>

          <div class="report-section">
            <div class="report-section-head">
              <span class="report-section-title">Entities</span>
              <span class="mono muted-xs">${entities.length}</span>
            </div>
            ${entities.length
              ? `<div class="entity-wrap">${entities.map((e) => `
                  <span class="entity-chip">
                    <span>${esc(e.name)}</span>
                    ${e.role_or_type ? `<span class="entity-role">· ${esc(e.role_or_type)}</span>` : ""}
                  </span>`).join("")}</div>`
              : `<div class="muted-xs">No entities identified.</div>`}
          </div>
        </div>

        <div>
          <div class="report-section">
            <div class="report-section-head">
              <span class="report-section-title">Financial Figures</span>
              <span class="mono muted-xs">${financials.length}</span>
            </div>
            ${financials.length
              ? `<div class="table-wrap"><table class="data-table">
                  <thead><tr><th>Item</th><th style="text-align:right">Amount</th><th>Page</th></tr></thead>
                  <tbody>${financials.map((f) => `<tr>
                    <td><div class="cell-primary">${esc(f.label)}</div>${f.context ? `<div class="muted-xs">${esc(f.context)}</div>` : ""}</td>
                    <td class="cell-num">${esc(f.amount)}</td>
                    <td>${pageJumpChip(docId, f.page)}</td>
                  </tr>`).join("")}</tbody></table></div>`
              : `<div class="muted-xs">No financial figures identified.</div>`}
          </div>

          <div class="report-section">
            <div class="report-section-head">
              <span class="report-section-title">Action Items</span>
              <span class="mono muted-xs">${actions.length}</span>
            </div>
            ${actions.length
              ? `<div class="checklist">${actions.map((a, idx) => `
                  <label class="check-item" data-check-idx="${idx}">
                    <input type="checkbox" />
                    <div class="check-body">
                      <div class="check-task">${esc(a.task)}</div>
                      <div class="check-meta">
                        <span>${esc(a.owner || "Unassigned")}</span>
                        <span class="mono">${esc(a.deadline || "No date")}</span>
                        <span class="badge ${priorityBadge(a.priority)}">${esc(a.priority || "Medium")}</span>
                        ${pageJumpChip(docId, a.page)}
                      </div>
                    </div>
                  </label>`).join("")}</div>`
              : `<div class="muted-xs">No action items identified.</div>`}
          </div>
        </div>
      </div>

      <div class="raw-json-wrap">
        <details>
          <summary class="raw-json-summary">
            <span>Raw JSON payload</span>
            <button id="copy-raw-json-btn" class="btn btn-ghost btn-xs" type="button">Copy JSON</button>
          </summary>
          <pre class="raw-json-pre">${esc(JSON.stringify(d, null, 2))}</pre>
        </details>
      </div>`;

    el.extractContent.querySelectorAll(".check-item input[type='checkbox']").forEach((cb) => {
      cb.addEventListener("change", () => cb.closest(".check-item").classList.toggle("done", cb.checked));
    });

    el.extractContent.querySelectorAll(".report-page-jump").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        state.selectedDocId = btn.dataset.docId;
        switchView("chat");
        openPdfPanel(btn.dataset.docId, Number(btn.dataset.page || 1));
      });
    });

    $("copy-raw-json-btn")?.addEventListener("click", async (e) => {
      e.preventDefault();
      e.stopPropagation();
      try { await navigator.clipboard.writeText(JSON.stringify(d, null, 2)); toast("Copied JSON", "success", 2000); } catch (_e) {}
    });
  }

  async function loadExtraction(autoExtractIfMissing = false) {
    const doc = getSelectedDoc();
    if (!doc) {
      setExtractExports(false);
      el.extractRunBtn.disabled = true;
      el.extractRunBtn.textContent = "Extract Data";
      el.extractSub.textContent = "Select a single PDF to view or extract structured business data.";
      el.extractContent.innerHTML = state.documents.length
        ? `<div class="view-empty"><h2>Choose a document</h2><p>Pick a PDF from the sidebar or below to inspect its structured report.</p><div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap">${state.documents.map((d) => `<button type="button" class="btn btn-secondary btn-sm pick-ext-doc" data-id="${esc(d.id)}">${esc(d.filename)}</button>`).join("")}</div></div>`
        : `<div class="view-empty"><h2>No documents uploaded</h2><p>Upload a PDF to automatically extract executive summaries, dates, entities, figures, and action items.</p><button type="button" class="btn btn-primary btn-sm" id="ext-upload-cta">Upload PDF</button></div>`;
      el.extractContent.querySelectorAll(".pick-ext-doc").forEach((b) => {
        b.addEventListener("click", () => { state.selectedDocId = b.dataset.id; renderDocList(); syncHeader(); loadExtraction(false); });
      });
      $("ext-upload-cta")?.addEventListener("click", () => el.fileInput.click());
      return;
    }

    el.extractRunBtn.disabled = false;
    el.extractSub.textContent = doc.filename;
    renderExtractSkeleton();

    try {
      const record = await api(`/api/extract/${encodeURIComponent(doc.id)}`);
      state.extraction = record;
      renderExtraction(record);
    } catch (err) {
      if (err.status === 404) {
        if (autoExtractIfMissing) {
          await runExtraction();
          return;
        }
        state.extraction = null;
        setExtractExports(false);
        el.extractRunBtn.textContent = "Extract Data";
        el.extractContent.innerHTML = `<div class="view-empty"><h2>Not extracted yet</h2><p>Run structured extraction on <strong>${esc(doc.filename)}</strong> to generate executive summary, dates, entities, financial tables, and action items.</p><button type="button" class="btn btn-primary btn-sm" id="ext-start-btn">Extract Data</button></div>`;
        $("ext-start-btn")?.addEventListener("click", runExtraction);
      } else {
        el.extractContent.innerHTML = `<div class="view-empty"><h2>Extraction unavailable</h2><p>${esc(err.message)}</p><button type="button" class="btn btn-secondary btn-sm" id="ext-retry-btn">Retry</button></div>`;
        $("ext-retry-btn")?.addEventListener("click", () => loadExtraction(false));
      }
    }
  }

  async function runExtraction() {
    const doc = getSelectedDoc();
    if (!doc || state.isExtracting) return;
    state.isExtracting = true;
    el.extractRunBtn.disabled = true;
    el.extractRunBtn.textContent = "Extracting…";
    renderExtractSkeleton();
    try {
      const record = await api(`/api/extract/${encodeURIComponent(doc.id)}`, { method: "POST" });
      state.extraction = record;
      renderExtraction(record);
      toast("Structured data extracted", "success", 2600);
      loadDocuments();
    } catch (err) {
      toast(err.message, "error");
      await loadExtraction(false);
    } finally {
      state.isExtracting = false;
      el.extractRunBtn.disabled = !getSelectedDoc();
    }
  }

  function downloadFile(name, content, type) {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function exportJson() {
    if (!state.extraction) return;
    downloadFile(`${sanitizeBase(state.extraction.filename)}.json`, JSON.stringify(state.extraction.data, null, 2), "application/json;charset=utf-8");
    toast("Downloaded JSON", "success", 2000);
  }

  function exportCsv() {
    if (!state.extraction) return;
    const d = state.extraction.data || {};
    const q = (v) => { const s = String(v ?? ""); return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
    const rows = [["Section", "Primary", "Detail 1", "Detail 2", "Detail 3", "Page"]];
    rows.push(["Summary", d.document_title || "", d.document_type || "", d.executive_summary || "", "", ""]);
    (d.financial_figures || []).forEach((f) => rows.push(["Financial", f.label, f.amount, f.currency, f.context, f.page]));
    (d.key_dates || []).forEach((dt) => rows.push(["Date", dt.date, dt.event, "", "", dt.page]));
    (d.key_entities || []).forEach((e) => rows.push(["Entity", e.name, e.role_or_type, e.organization, "", e.page]));
    (d.action_items || []).forEach((a) => rows.push(["Action", a.task, a.owner, a.deadline, a.priority, a.page]));
    downloadFile(`${sanitizeBase(state.extraction.filename)}.csv`, rows.map((r) => r.map(q).join(",")).join("\r\n"), "text/csv;charset=utf-8");
    toast("Downloaded CSV", "success", 2000);
  }

  // -------------------------------------------------------------------------
  // VIEW 3: Analytics & Evaluation
  // -------------------------------------------------------------------------
  function renderLatencyChart(series) {
    if (!series || !series.length) {
      el.latencyChart.innerHTML = `<div class="muted-xs">No query data yet.</div>`;
      return;
    }
    const w = 440, h = 156, padL = 40, padR = 12, padT = 14, padB = 24;
    const pw = w - padL - padR, ph = h - padT - padB;
    const maxV = Math.max(50, ...series.map((s) => Number(s.latency_ms || 0)));
    const gap = 6;
    const bw = Math.max(10, (pw - gap * (series.length - 1)) / series.length);

    const bars = series.map((s, i) => {
      const v = Number(s.latency_ms || 0);
      const bh = Math.max(4, (v / maxV) * ph);
      const x = padL + i * (bw + gap);
      const y = padT + ph - bh;
      return `<g>
        <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="var(--accent)" opacity="0.88">
          <title>${esc(s.scope_label)}: ${fmtNum(v)} ms</title>
        </rect>
        <text x="${(x + bw / 2).toFixed(1)}" y="${h - 8}" text-anchor="middle" fill="var(--text-subtle)" font-size="9" font-family="var(--font-mono)">Q${i + 1}</text>
      </g>`;
    }).join("");

    el.latencyChart.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}" role="img" aria-label="Query latency">
        <line x1="${padL}" y1="${padT}" x2="${w - padR}" y2="${padT}" stroke="var(--border)"/>
        <line x1="${padL}" y1="${padT + ph / 2}" x2="${w - padR}" y2="${padT + ph / 2}" stroke="var(--border)"/>
        <line x1="${padL}" y1="${padT + ph}" x2="${w - padR}" y2="${padT + ph}" stroke="var(--border-strong)"/>
        <text x="${padL - 8}" y="${padT + 4}" text-anchor="end" fill="var(--text-subtle)" font-size="9" font-family="var(--font-mono)">${fmtNum(maxV)}</text>
        <text x="${padL - 8}" y="${padT + ph / 2 + 3}" text-anchor="end" fill="var(--text-subtle)" font-size="9" font-family="var(--font-mono)">${fmtNum(Math.round(maxV / 2))}</text>
        <text x="${padL - 8}" y="${padT + ph + 3}" text-anchor="end" fill="var(--text-subtle)" font-size="9" font-family="var(--font-mono)">0</text>
        ${bars}
      </svg>`;
  }

  function renderAnalytics(data) {
    state.analytics = data;
    el.analyticsDbTag.textContent = data.db_backend === "mysql" ? "MySQL" : "SQLite";
    el.evalRatesInline.textContent = `Hit ${data.retrieval_hit_rate}% · Faithful ${data.faithfulness_pass_rate}%`;

    el.kpiGrid.innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Documents</div><div class="kpi-value">${fmtNum(data.total_documents)}</div><div class="kpi-sub">${fmtNum(data.total_pages)} pages</div></div>
      <div class="kpi-card"><div class="kpi-label">Chunks Indexed</div><div class="kpi-value">${fmtNum(data.total_chunks)}</div><div class="kpi-sub">FAISS vectors</div></div>
      <div class="kpi-card"><div class="kpi-label">Queries</div><div class="kpi-value">${fmtNum(data.total_queries)}</div><div class="kpi-sub">${fmtNum(data.total_evaluations)} evaluations</div></div>
      <div class="kpi-card"><div class="kpi-label">Avg Latency</div><div class="kpi-value">${fmtNum(Math.round(data.avg_latency_ms || 0))}<span style="font-size:13px;color:var(--text-subtle);margin-left:3px">ms</span></div><div class="kpi-sub">End-to-end RAG</div></div>`;

    renderLatencyChart(data.latency_series || []);

    const bd = data.document_breakdown || [];
    if (!bd.length) {
      el.chunkBreakdown.innerHTML = `<div class="muted-xs">No documents indexed yet.</div>`;
    } else {
      const maxC = Math.max(1, ...bd.map((d) => Number(d.chunk_count || 0)));
      el.chunkBreakdown.innerHTML = bd.slice(0, 6).map((d) => {
        const pct = Math.max(6, Math.round((Number(d.chunk_count || 0) / maxC) * 100));
        return `<div><div class="bd-row-head"><span class="bd-name" title="${esc(d.filename)}">${esc(d.filename)}</span><span class="mono bd-val">${d.chunk_count} · ${d.total_pages}p</span></div><div class="bd-track"><div class="bd-fill" style="width:${pct}%"></div></div></div>`;
      }).join("");
    }

    const evals = data.recent_evaluations || [];
    el.evalTableWrap.innerHTML = evals.length
      ? `<table class="data-table">
          <thead><tr><th>Document</th><th>Question / Expected</th><th>Retrieval</th><th>Faithfulness</th><th style="text-align:right">Latency</th></tr></thead>
          <tbody>${evals.map((ev) => `<tr>
            <td class="cell-primary" style="max-width:160px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(ev.filename)}</td>
            <td><div style="color:var(--text)">${esc(ev.question)}</div><div class="mono muted-xs">${esc(ev.expected_keyword)}</div></td>
            <td><span class="badge ${ev.retrieval_hit ? "badge-hit" : "badge-miss"} mono">${ev.retrieval_hit ? "HIT" : "MISS"} ${Number(ev.retrieval_score).toFixed(2)}</span></td>
            <td><span class="badge ${ev.faithfulness_pass ? "badge-hit" : "badge-miss"}">${ev.faithfulness_pass ? "FAITHFUL" : "MISS"}</span></td>
            <td class="cell-num">${fmtNum(ev.latency_ms)} ms</td>
          </tr>`).join("")}</tbody></table>`
      : `<div class="muted-xs">No self-evaluations run yet.</div>`;
  }

  async function loadAnalytics() {
    try {
      const data = await api("/api/analytics");
      renderAnalytics(data);
    } catch (err) {
      el.kpiGrid.innerHTML = `<div class="view-empty" style="grid-column:1/-1"><h2>Analytics unavailable</h2><p>${esc(err.message)}</p><button type="button" class="btn btn-secondary btn-sm" id="an-retry-btn">Retry</button></div>`;
      $("an-retry-btn")?.addEventListener("click", loadAnalytics);
    }
  }

  async function submitEvaluation(e) {
    e.preventDefault();
    if (state.isEvaluating) return;
    const docId = el.evalDocSelect.value;
    const question = el.evalQuestion.value.trim();
    const expected = el.evalKeyword.value.trim();
    if (!docId || !question || !expected) return toast("Fill document, question, and keyword.", "warning");

    state.isEvaluating = true;
    el.evalSubmitBtn.disabled = true;
    el.evalSubmitBtn.textContent = "Running…";

    try {
      const ev = await api(`/api/evaluate/${encodeURIComponent(docId)}`, {
        method: "POST",
        body: JSON.stringify({ question, expected_keyword: expected, top_k: 6 }),
      });
      el.evalResultBanner.classList.remove("hidden");
      el.evalResultBanner.innerHTML = `
        <div class="eval-badges">
          <span class="badge ${ev.retrieval_hit ? "badge-hit" : "badge-miss"} mono">${ev.retrieval_hit ? "HIT" : "MISS"} (${Number(ev.retrieval_score).toFixed(2)})</span>
          <span class="badge ${ev.keyword_match ? "badge-hit" : "badge-warn"}">${ev.keyword_match ? "KEYWORD MATCH" : "NO KEYWORD"}</span>
          <span class="badge ${ev.faithfulness_pass ? "badge-hit" : "badge-miss"}">${ev.faithfulness_pass ? "FAITHFUL" : "CHECK"}</span>
          <span class="mono muted-xs">${fmtNum(ev.latency_ms)} ms</span>
        </div>
        <div class="muted-xs">${esc(ev.faithfulness_reason)}</div>`;
      toast("Evaluation saved", "success", 2400);
      await loadAnalytics();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      state.isEvaluating = false;
      el.evalSubmitBtn.disabled = false;
      el.evalSubmitBtn.textContent = "Run Check";
    }
  }

  // -------------------------------------------------------------------------
  // Event Binding & Boot
  // -------------------------------------------------------------------------
  function bindEvents() {
    el.authThemeToggle.addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
    el.authTabLogin.addEventListener("click", () => setAuthMode("login"));
    el.authTabSignup.addEventListener("click", () => setAuthMode("signup"));
    el.authForm.addEventListener("submit", handleAuthSubmit);
    el.logoutBtn.addEventListener("click", handleLogout);
    el.themeToggleBtn.addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
    el.sidebarCollapseBtn.addEventListener("click", () => setSidebarCollapsed(true));
    el.sidebarExpandBtn.addEventListener("click", () => setSidebarCollapsed(false));
    el.mobileMenuBtn.addEventListener("click", () => setMobileSidebar(true));
    el.sidebarBackdrop.addEventListener("click", () => setMobileSidebar(false));

    el.uploadBtn.addEventListener("click", () => el.fileInput.click());
    el.fileInput.addEventListener("change", () => uploadPdfFile(el.fileInput.files?.[0]));

    // Global Drag & Drop anywhere in app window
    let dragCounter = 0;
    window.addEventListener("dragenter", (e) => {
      if (!Array.from(e.dataTransfer?.types || []).includes("Files")) return;
      e.preventDefault();
      dragCounter++;
      el.globalDropOverlay.classList.remove("hidden");
    });
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("dragleave", () => {
      dragCounter = Math.max(0, dragCounter - 1);
      if (dragCounter === 0) el.globalDropOverlay.classList.add("hidden");
    });
    window.addEventListener("drop", (e) => {
      e.preventDefault();
      dragCounter = 0;
      el.globalDropOverlay.classList.add("hidden");
      const file = e.dataTransfer?.files?.[0];
      if (file) uploadPdfFile(file);
    });

    el.scopeAllBtn.addEventListener("click", () => { selectDocument(ALL_SCOPE); setMobileSidebar(false); });
    document.querySelectorAll(".nav-link").forEach((b) => {
      b.addEventListener("click", () => { switchView(b.dataset.view); setMobileSidebar(false); });
    });

    // Header actions
    el.pdfPreviewToggle.addEventListener("click", () => {
      if (state.pdfPanel.open) closePdfPanel();
      else openPdfPanel(state.selectedDocId !== ALL_SCOPE ? state.selectedDocId : state.documents[0]?.id, 1);
    });
    el.headerActionBtn.addEventListener("click", () => {
      if (state.activeView === "chat") switchView("extract", { autoExtract: true });
      else switchView("chat");
    });

    // Banner & Settings
    const openSettings = () => { renderHealthModal(); el.settingsModal.classList.remove("hidden"); };
    el.healthBtn.addEventListener("click", openSettings);
    el.bannerSettingsBtn.addEventListener("click", openSettings);
    el.bannerRetryBtn.addEventListener("click", async () => {
      await api("/api/settings/reconnect-db", { method: "POST" }).catch(() => {});
      await Promise.all([loadHealth(), loadDocuments()]);
      toast("Retried connection", "info", 2000);
    });
    el.retryMysqlBtn.addEventListener("click", async () => {
      const r = await api("/api/settings/reconnect-db", { method: "POST" });
      toast(r.message, r.database.backend === "mysql" ? "success" : "info");
      await loadHealth();
    });
    el.recheckHealthBtn.addEventListener("click", async () => { await loadHealth(); toast("Health refreshed", "info", 1800); });
    el.geminiKeyForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const key = el.geminiKeyInput.value.trim();
      if (key.length < 12) return toast("Enter a valid API key.", "warning");
      el.geminiSaveBtn.disabled = true;
      try {
        await api("/api/settings/gemini-key", { method: "POST", body: JSON.stringify({ api_key: key }) });
        el.geminiKeyInput.value = "";
        toast("Gemini API key saved", "success");
        await loadHealth();
      } catch (err) { toast(err.message, "error"); }
      finally { el.geminiSaveBtn.disabled = false; }
    });

    // PDF Preview panel controls
    el.pdfCloseBtn.addEventListener("click", closePdfPanel);
    el.pdfModeToggle.addEventListener("click", () => {
      state.pdfPanel.mode = state.pdfPanel.mode === "pdf" ? "text" : "pdf";
      renderPdfPanelContent();
    });
    el.pdfPrevBtn.addEventListener("click", () => {
      if (state.pdfPanel.page > 1) {
        state.pdfPanel.page--;
        state.pdfPanel.reloadNonce++;
        renderPdfPanelContent();
      }
    });
    el.pdfNextBtn.addEventListener("click", () => {
      const d = getDocById(state.pdfPanel.docId);
      if (d && state.pdfPanel.page < d.total_pages) {
        state.pdfPanel.page++;
        state.pdfPanel.reloadNonce++;
        renderPdfPanelContent();
      }
    });

    // Chat
    el.chatInput.addEventListener("input", autoResize);
    el.chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendQuestion(); }
    });
    el.chatSendBtn.addEventListener("click", sendQuestion);
    el.exportChatBtn.addEventListener("click", () => {
      if (!state.messages.length) return toast("No messages to export.", "info");
      window.open(`/api/documents/${encodeURIComponent(state.selectedDocId)}/export-chat`, "_blank");
    });
    el.clearChatBtn.addEventListener("click", () => {
      if (!state.messages.length) return toast("Chat is already empty.", "info");
      confirmAction("Clear chat history?", `Delete all messages for "${scopeDisplayName()}".`, "Clear", clearHistory);
    });

    // Extraction & Analytics
    el.extractRunBtn.addEventListener("click", runExtraction);
    el.extractCsvBtn.addEventListener("click", exportCsv);
    el.extractJsonBtn.addEventListener("click", exportJson);
    el.refreshAnalyticsBtn.addEventListener("click", loadAnalytics);
    el.evalForm.addEventListener("submit", submitEvaluation);

    // Modals & Escape
    document.querySelectorAll("[data-close-modal]").forEach((b) => b.addEventListener("click", () => closeModal(b.dataset.closeModal)));
    document.querySelectorAll(".modal-backdrop").forEach((m) => m.addEventListener("click", (e) => { if (e.target === m) closeModal(m.id); }));
    el.confirmOkBtn.addEventListener("click", async () => { const cb = state.confirmCallback; closeModal("confirm-modal"); if (cb) await cb(); });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeModal("confirm-modal");
        closeModal("settings-modal");
        setMobileSidebar(false);
        el.citeTooltip.classList.add("hidden");
      }
    });
  }

  async function bootWorkspace() {
    syncHeader();
    renderChatEmpty();
    await Promise.all([loadHealth(), loadDocuments()]);
    await loadChatHistory();
  }

  async function init() {
    applyTheme(state.theme);
    bindEvents();

    // Check existing session (HttpOnly cookie or localStorage JWT)
    try {
      const user = await api("/api/auth/me");
      showWorkspace(user);
      await bootWorkspace();
    } catch (_err) {
      showAuthScreen("login");
      loadHealth();
    }
  }

  init();
})();
