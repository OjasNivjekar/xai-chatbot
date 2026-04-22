const landingStage = document.getElementById("landingStage");
const uploadStage = document.getElementById("uploadStage");
const previewStage = document.getElementById("previewStage");
const workspaceStage = document.getElementById("workspaceStage");

const goToUploadButton = document.getElementById("goToUploadButton");
const dropzone = document.getElementById("dropzone");
const browseButton = document.getElementById("browseButton");
const datasetFileInput = document.getElementById("datasetFile");
const selectedFileText = document.getElementById("selectedFileText");
const progressWrapper = document.getElementById("progressWrapper");
const progressFill = document.getElementById("progressFill");
const messageArea = document.getElementById("messageArea");
const startAnalysisButton = document.getElementById("startAnalysisButton");

const rowsValue = document.getElementById("rowsValue");
const columnsValue = document.getElementById("columnsValue");
const targetValue = document.getElementById("targetValue");
const aiSummaryText = document.getElementById("aiSummaryText");
const columnIntelligence = document.getElementById("columnIntelligence");
const dataHealthList = document.getElementById("dataHealthList");
const highlightsStrip = document.getElementById("highlightsStrip");
const previewTableHead = document.getElementById("previewTableHead");
const previewTableBody = document.getElementById("previewTableBody");

const workspaceShape = document.getElementById("workspaceShape");
const workspaceTarget = document.getElementById("workspaceTarget");
const workspaceColumns = document.getElementById("workspaceColumns");
const chatMessages = document.getElementById("chatMessages");
const suggestedQuestions = document.getElementById("suggestedQuestions");
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const sendButton = document.getElementById("sendButton");
const highlightsList = document.getElementById("highlightsList");

let currentStage = "landing";
let uploadInterval = null;
let uploadProgress = 0;
let featureChart = null;
let previewFeatureChart = null;
let previewOutcomeChart = null;
let isWaitingForReply = false;
let chatHistory = [];
let datasetState = null;

function setMessage(text, ok = false) {
  messageArea.textContent = text;
  messageArea.style.color = ok ? "#84d5af" : "#9aa7c6";
}

function isCsv(file) {
  return file && file.name.toLowerCase().endsWith(".csv");
}

function showStage(stageName) {
  const mapping = { landing: landingStage, upload: uploadStage, preview: previewStage };
  Object.entries(mapping).forEach(([name, node]) => {
    node.classList.remove("stage--active", "stage--out");
    if (name === stageName) node.classList.add("stage--active");
  });
  currentStage = stageName;
}

function transitionToStage(nextStage) {
  if (currentStage === nextStage) return;
  const map = { landing: landingStage, upload: uploadStage, preview: previewStage };
  const current = map[currentStage];
  if (!current) {
    showStage(nextStage);
    return;
  }
  current.classList.add("stage--out");
  window.setTimeout(() => {
    current.classList.remove("stage--active", "stage--out");
    showStage(nextStage);
  }, 300);
}

function openWorkspace() {
  previewStage.classList.add("stage--out");
  window.setTimeout(() => {
    previewStage.classList.remove("stage--active", "stage--out");
    workspaceStage.classList.add("workspace--active");
    chatInput.focus();
  }, 300);
}

function renderTablePreview(columns, rows) {
  previewTableHead.innerHTML = "";
  previewTableBody.innerHTML = "";

  const headerRow = document.createElement("tr");
  columns.forEach((col) => {
    const th = document.createElement("th");
    th.textContent = col;
    headerRow.appendChild(th);
  });
  previewTableHead.appendChild(headerRow);

  rows.slice(0, 4).forEach((row) => {
    const tr = document.createElement("tr");
    columns.forEach((col) => {
      const td = document.createElement("td");
      td.textContent = row[col] ?? "";
      tr.appendChild(td);
    });
    previewTableBody.appendChild(tr);
  });
}

function buildMiniChart(targetId, existing, labels, values, color) {
  const node = document.getElementById(targetId);
  if (!node) return null;
  if (existing) existing.destroy();
  return new Chart(node, {
    type: "bar",
    data: { labels, datasets: [{ data: values, backgroundColor: color, borderRadius: 6 }] },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 450 },
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#9aa7c6", maxRotation: 0, autoSkip: true }, grid: { display: false } },
        y: { ticks: { color: "#9aa7c6" }, grid: { color: "#2a344a" } },
      },
    },
  });
}

function renderPreviewCharts(payload) {
  const fLabels = (payload.top_features || []).slice(0, 7).map((item) => item.name || "Feature");
  const fValues = (payload.top_features || []).slice(0, 7).map((item) => item.percent || 0);

  const distribution = payload.distribution_chart || { labels: [], values: [] };
  const oLabels = (distribution.labels || []).slice(0, 8);
  const oValues = (distribution.values || []).slice(0, 8);

  previewFeatureChart = buildMiniChart("previewFeatureChart", previewFeatureChart, fLabels, fValues, "rgba(126,157,255,0.85)");
  previewOutcomeChart = buildMiniChart("previewOutcomeChart", previewOutcomeChart, oLabels, oValues, "rgba(255,173,112,0.85)");
}

function renderPreview(payload) {
  const rows = Number(payload.rows || 0);
  const cols = Number(payload.column_count || 0);
  const top = (payload.top_features || []).slice(0, 2).map((item) => item.name).join(" and ");

  aiSummaryText.textContent =
    payload.ai_summary ||
    `This dataset has ${rows.toLocaleString()} rows and ${cols} columns with strong signals around ${top || "key variables"}. It is suitable for quick trend and driver analysis.`;

  rowsValue.textContent = payload.rows;
  columnsValue.textContent = payload.column_count;
  targetValue.textContent = payload.target_column || "Unknown";

  columnIntelligence.innerHTML = "";
  (payload.column_intelligence || []).slice(0, 4).forEach((entry) => {
    const item = document.createElement("div");
    item.className = "column-intelligence-item";
    const traits = Array.isArray(entry.traits) ? entry.traits.slice(0, 2).join(" | ") : "";
    item.innerHTML = `
      <p class="col-name">${entry.name}</p>
      <p class="col-meta">${entry.type}</p>
      <p class="col-traits">${traits}</p>
    `;
    columnIntelligence.appendChild(item);
  });

  dataHealthList.innerHTML = "";
  (payload.data_health || []).slice(0, 3).forEach((line) => {
    const li = document.createElement("li");
    li.className = `health-item health-item--${line.status || "ok"}`;
    li.textContent = `${line.status === "warn" ? "Warning:" : "OK:"} ${line.text}`;
    dataHealthList.appendChild(li);
  });

  highlightsStrip.innerHTML = "";
  (payload.highlights || []).slice(0, 3).forEach((text) => {
    const tag = document.createElement("span");
    tag.className = "highlight-pill";
    tag.textContent = text;
    highlightsStrip.appendChild(tag);
  });

  renderTablePreview(payload.columns || [], payload.preview || []);
  renderPreviewCharts(payload);
}

function renderWorkspaceContext(payload) {
  workspaceShape.textContent = `${payload.rows} rows x ${payload.column_count} columns`;
  workspaceTarget.textContent = payload.target_column || "Unknown";

  workspaceColumns.innerHTML = "";
  (payload.columns || []).forEach((col) => {
    const item = document.createElement("div");
    item.className = "column-item";
    item.textContent = col;
    workspaceColumns.appendChild(item);
  });

  highlightsList.innerHTML = "";
  [
    `Task type: ${payload.task_type || "classification"}`,
    `Missing values filled: ${payload.missing_values_before_fill || 0}`,
    `Top features detected: ${(payload.top_features || []).length}`,
  ].forEach((line) => {
    const li = document.createElement("li");
    li.textContent = line;
    highlightsList.appendChild(li);
  });
}

function renderFeatureChart(topFeatures) {
  const canvas = document.getElementById("featureChart");
  const labels = (topFeatures || []).slice(0, 6).map((item) => item.name || "Feature");
  const values = (topFeatures || []).slice(0, 6).map((item) => item.percent || 0);
  if (featureChart) featureChart.destroy();
  featureChart = new Chart(canvas, {
    type: "bar",
    data: { labels, datasets: [{ data: values, borderRadius: 8, backgroundColor: "rgba(138,160,255,0.86)" }] },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#9aa7c6" }, grid: { display: false } },
        y: { ticks: { color: "#9aa7c6" }, grid: { color: "#2a344a" }, beginAtZero: true },
      },
    },
  });
}

function addMessageCard(kind, text, title = null) {
  const wrapper = document.createElement("article");
  wrapper.className = `msg msg--${kind}`;
  if (title) {
    const h = document.createElement("p");
    h.className = "msg-title";
    h.textContent = title;
    wrapper.appendChild(h);
  }
  const body = document.createElement("p");
  body.className = "msg-body";
  body.textContent = text;
  wrapper.appendChild(body);
  chatMessages.appendChild(wrapper);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function addTypingIndicator() {
  const node = document.createElement("div");
  node.className = "typing";
  node.id = "typingNode";
  node.innerHTML = "<span class='typing-dot'></span><span class='typing-dot'></span><span class='typing-dot'></span>";
  chatMessages.appendChild(node);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function removeTypingIndicator() {
  const node = document.getElementById("typingNode");
  if (node) node.remove();
}

async function askQuestion(question) {
  const text = question.trim();
  if (!text || isWaitingForReply) return;

  addMessageCard("user", text);
  chatHistory.push({ role: "user", content: text });
  isWaitingForReply = true;
  sendButton.disabled = true;
  addTypingIndicator();

  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text, history: chatHistory.slice(-8) }),
    });
    const data = await response.json();
    removeTypingIndicator();
    addMessageCard("assistant", data.answer || "No response generated.", data.kind === "dataset" ? "Dataset Insight" : "AI Response");
    chatHistory.push({ role: "assistant", content: data.answer || "" });
    suggestedQuestions.classList.remove("hidden");
  } catch (_error) {
    removeTypingIndicator();
    addMessageCard("assistant", "Could not reach assistant right now. Please try again.", "Connection");
  } finally {
    isWaitingForReply = false;
    sendButton.disabled = false;
  }
}

function resetChatWorkspace() {
  chatHistory = [];
  chatMessages.innerHTML = "";
  suggestedQuestions.classList.add("hidden");
}

function beginProgress() {
  progressWrapper.classList.remove("hidden");
  uploadProgress = 0;
  progressFill.style.width = "0%";
  progressFill.textContent = "0%";
  if (uploadInterval) window.clearInterval(uploadInterval);
  uploadInterval = window.setInterval(() => {
    if (uploadProgress < 92) uploadProgress += 4;
    else if (uploadProgress < 98) uploadProgress += 1;
    progressFill.style.width = `${uploadProgress}%`;
    progressFill.textContent = `${uploadProgress}%`;
  }, 120);
}

function finishProgress() {
  if (uploadInterval) window.clearInterval(uploadInterval);
  uploadProgress = 100;
  progressFill.style.width = "100%";
  progressFill.textContent = "100%";
}

async function uploadFile(file) {
  if (!isCsv(file)) {
    setMessage("Please upload a valid CSV file.");
    return;
  }

  selectedFileText.textContent = file.name;
  setMessage("Uploading...");
  beginProgress();

  try {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetch("/upload-dataset", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Upload failed.");

    datasetState = data;
    finishProgress();
    setMessage("Upload complete. Dataset ready for preview.", true);
    document.getElementById("uploadIcon").textContent = "✓";
    renderPreview(data);
    renderWorkspaceContext(data);
    renderFeatureChart(data.top_features || []);
    resetChatWorkspace();
    transitionToStage("preview");
  } catch (err) {
    if (uploadInterval) window.clearInterval(uploadInterval);
    setMessage(err.message || "Upload failed. Please try again.");
  }
}

goToUploadButton.addEventListener("click", () => transitionToStage("upload"));
browseButton.addEventListener("click", () => datasetFileInput.click());
dropzone.addEventListener("click", () => datasetFileInput.click());
datasetFileInput.addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  if (file) uploadFile(file);
});

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("is-drag");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-drag"));
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("is-drag");
  const file = event.dataTransfer?.files?.[0];
  if (file) uploadFile(file);
});

startAnalysisButton.addEventListener("click", async () => {
  if (!datasetState) {
    setMessage("Upload a dataset first.");
    return;
  }
  openWorkspace();
  addMessageCard("assistant", "Generating initial analysis from your dataset...", "Initial Insight");
  await askQuestion("Summarize dataset");
});

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  askQuestion(chatInput.value);
  chatInput.value = "";
});

suggestedQuestions.addEventListener("click", (event) => {
  const button = event.target.closest(".suggestion-pill");
  if (!button) return;
  askQuestion(button.textContent);
});

showStage("landing");
