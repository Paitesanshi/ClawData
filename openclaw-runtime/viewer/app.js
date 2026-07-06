const state = {
  source: "none",
  serverFile: null,
  worker: null,
  localFile: null,
  localScanToken: 0,
  records: [],
  selectedId: null,
  detail: null,
  activeTab: "chat",
  filter: "",
  renderLimit: 1500,
  serverScanToken: 0,
  serverAbortController: null,
};

const els = {
  fileInput: document.getElementById("fileInput"),
  serverFileButton: document.getElementById("serverFileButton"),
  sourceLabel: document.getElementById("sourceLabel"),
  recordCount: document.getElementById("recordCount"),
  loadedSize: document.getElementById("loadedSize"),
  loadState: document.getElementById("loadState"),
  filterInput: document.getElementById("filterInput"),
  recordList: document.getElementById("recordList"),
  detailKicker: document.getElementById("detailKicker"),
  detailTitle: document.getElementById("detailTitle"),
  detailSubtitle: document.getElementById("detailSubtitle"),
  emptyState: document.getElementById("emptyState"),
  chatPanel: document.getElementById("chatPanel"),
  jsonPanel: document.getElementById("jsonPanel"),
  fieldsPanel: document.getElementById("fieldsPanel"),
  copyChatMLButton: document.getElementById("copyChatMLButton"),
};

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${value.toFixed(value >= 10 || index === 0 ? 0 : 1)} ${units[index]}`;
}

function setText(element, value) {
  element.textContent = value == null ? "" : String(value);
}

function resetDetail() {
  state.selectedId = null;
  state.detail = null;
  setText(els.detailKicker, "JSONL");
  setText(els.detailTitle, "选择一行");
  setText(els.detailSubtitle, "");
  els.chatPanel.replaceChildren();
  els.jsonPanel.textContent = "";
  els.fieldsPanel.replaceChildren();
  els.copyChatMLButton.disabled = true;
  els.emptyState.classList.remove("hidden");
}

function resetRecords() {
  state.records = [];
  renderRecords();
  resetDetail();
  setText(els.recordCount, "0");
  setText(els.loadedSize, "0 B");
}

function ensureWorker() {
  if (state.worker) state.worker.terminate();
  try {
    state.worker = new Worker("./worker.js");
  } catch (error) {
    state.worker = null;
    return false;
  }
  state.worker.onerror = (error) => {
    const file = state.localFile;
    const token = state.localScanToken;
    state.worker = null;
    if (file) {
      resetRecords();
      scanLocalFileInMainThread(file, token, error.message || "Worker error");
    }
  };
  state.worker.onmessageerror = () => {
    const file = state.localFile;
    const token = state.localScanToken;
    state.worker = null;
    if (file) {
      resetRecords();
      scanLocalFileInMainThread(file, token, "浏览器无法传递文件对象");
    }
  };
  state.worker.onmessage = (event) => {
    const message = event.data || {};
    if (message.type === "scanStart") {
      setText(els.sourceLabel, `${message.name} · ${formatBytes(message.size)}`);
      setText(els.loadState, "扫描中");
    }
    if (message.type === "records") {
      state.records.push(...message.records);
      setText(els.recordCount, state.records.length.toLocaleString());
      if (message.loadedBytes) setText(els.loadedSize, formatBytes(message.loadedBytes));
      renderRecords();
      if (!state.selectedId && state.records.length) selectRecord(state.records[0]);
    }
    if (message.type === "progress") {
      setText(els.loadedSize, `${formatBytes(message.loadedBytes)} / ${formatBytes(message.size)}`);
    }
    if (message.type === "done") {
      setText(els.loadState, "完成");
      setText(els.recordCount, message.count.toLocaleString());
      setText(els.loadedSize, formatBytes(message.loadedBytes));
    }
    if (message.type === "fatal") {
      setText(els.loadState, "失败");
      setText(els.detailTitle, message.message);
    }
    if (message.type === "detail" && message.id === state.selectedId) {
      state.detail = message;
      renderDetail();
    }
    if (message.type === "detailError" && message.id === state.selectedId) {
      renderDetailError(message.message);
    }
  };
  return true;
}

function recordMatches(record) {
  const query = state.filter.trim().toLowerCase();
  if (!query) return true;
  const haystack = [
    record.lineNumber,
    record.kind,
    record.title,
    record.subtitle,
    record.meta?.model,
    record.meta?.sessionId,
    record.meta?.requestId,
  ].filter(Boolean).join(" ").toLowerCase();
  return haystack.includes(query);
}

function renderRecords() {
  const fragment = document.createDocumentFragment();
  const filtered = state.records.filter(recordMatches);
  const visible = filtered.slice(0, state.renderLimit);

  for (const record of visible) {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "record-row";
    if (record.id === state.selectedId) row.classList.add("active");
    if (record.error) row.classList.add("error");
    row.addEventListener("click", () => selectRecord(record));

    const line = document.createElement("div");
    line.className = "line-no";
    line.textContent = `#${record.lineNumber}`;

    const main = document.createElement("div");
    main.className = "record-main";

    const title = document.createElement("div");
    title.className = "record-title";
    title.textContent = record.title || "Untitled";

    const subtitle = document.createElement("div");
    subtitle.className = "record-subtitle";
    subtitle.textContent = record.subtitle || `${formatBytes(record.byteLength)} · offset ${record.offset}`;

    const tags = document.createElement("div");
    tags.className = "record-tags";
    tags.append(tag(record.kind, record.error ? "error" : "kind"));
    tags.append(tag(`${record.stats?.messageCount || 0} msg`));
    tags.append(tag(formatBytes(record.byteLength)));

    main.append(title, subtitle, tags);
    row.append(line, main);
    fragment.append(row);
  }

  if (filtered.length > visible.length) {
    const note = document.createElement("div");
    note.className = "record-subtitle";
    note.style.padding = "12px 14px";
    note.textContent = `已显示 ${visible.length.toLocaleString()} / ${filtered.length.toLocaleString()}`;
    fragment.append(note);
  }

  els.recordList.replaceChildren(fragment);
}

function tag(text, extraClass) {
  const item = document.createElement("span");
  item.className = "tag" + (extraClass ? ` ${extraClass}` : "");
  item.textContent = text;
  return item;
}

async function selectRecord(record) {
  state.selectedId = record.id;
  state.detail = null;
  els.emptyState.classList.add("hidden");
  setText(els.detailKicker, `${record.kind} · line ${record.lineNumber}`);
  setText(els.detailTitle, record.title || "Untitled");
  setText(els.detailSubtitle, record.subtitle || `${formatBytes(record.byteLength)} · offset ${record.offset}`);
  els.copyChatMLButton.disabled = true;
  els.chatPanel.replaceChildren();
  els.jsonPanel.textContent = "Loading…";
  els.fieldsPanel.replaceChildren();
  renderRecords();

  if (state.source === "server") {
    try {
      const response = await fetch(`/api/record?offset=${record.offset}&length=${record.byteLength}`);
      if (!response.ok) throw new Error(await response.text());
      state.detail = await response.json();
      state.detail.id = record.id;
      renderDetail();
    } catch (error) {
      renderDetailError(error.message || String(error));
    }
    return;
  }

  if (state.worker) {
    state.worker.postMessage({ type: "readRecord", record });
    return;
  }
  if (state.source === "local" && state.localFile) {
    readLocalRecord(record);
  }
}

function renderDetailError(message) {
  els.chatPanel.replaceChildren();
  els.jsonPanel.textContent = message;
  els.fieldsPanel.replaceChildren();
  setText(els.detailTitle, "解析失败");
  setText(els.detailSubtitle, message);
}

function renderDetail() {
  const detail = state.detail;
  const normalized = detail.normalized;
  els.emptyState.classList.add("hidden");
  els.copyChatMLButton.disabled = !(normalized.messages && normalized.messages.length);
  setText(els.detailKicker, `${normalized.kind} · ${normalized.sourcePath}`);
  els.jsonPanel.textContent = detail.raw || "";
  renderChat(normalized.messages || []);
  renderFields(normalized);
}

function renderChat(messages) {
  const fragment = document.createDocumentFragment();
  if (!messages.length) {
    const empty = document.createElement("div");
    empty.className = "record-subtitle";
    empty.textContent = "没有识别到对话消息";
    fragment.append(empty);
  }

  for (const message of messages) {
    const item = document.createElement("article");
    item.className = "message";

    const role = document.createElement("div");
    role.className = `role ${message.role}`;
    const dot = document.createElement("span");
    dot.className = "role-dot";
    const roleText = document.createElement("span");
    roleText.textContent = message.name ? `${message.role} · ${message.name}` : message.role;
    role.append(dot, roleText);

    const blocks = document.createElement("div");
    blocks.className = "blocks";
    for (const block of message.blocks || []) {
      const blockNode = document.createElement("div");
      blockNode.className = "block";
      if (block.type !== "text") blockNode.classList.add("tool-block");

      if (block.type !== "text") {
        const label = document.createElement("div");
        label.className = "block-label";
        label.textContent = block.name ? `${block.type} · ${block.name}` : block.type;
        blockNode.append(label);
      }

      const pre = document.createElement("pre");
      pre.textContent = block.text || "";
      blockNode.append(pre);
      blocks.append(blockNode);
    }

    item.append(role, blocks);
    fragment.append(item);
  }

  els.chatPanel.replaceChildren(fragment);
}

function addField(fragment, key, value) {
  const keyNode = document.createElement("div");
  keyNode.className = "field-key";
  keyNode.textContent = key;
  const valueNode = document.createElement("div");
  valueNode.className = "field-value";
  valueNode.textContent = typeof value === "string" ? value : JsonlViewerCore.stableStringify(value, 2);
  fragment.append(keyNode, valueNode);
}

function renderFields(normalized) {
  const grid = document.createElement("div");
  grid.className = "fields-grid";
  const fragment = document.createDocumentFragment();
  addField(fragment, "kind", normalized.kind);
  addField(fragment, "sourcePath", normalized.sourcePath);
  addField(fragment, "stats", normalized.stats);
  for (const [key, value] of Object.entries(normalized.meta || {})) {
    if (value !== undefined && value !== null && value !== "") addField(fragment, `meta.${key}`, value);
  }
  for (const [key, value] of Object.entries(normalized.topFields || {})) {
    addField(fragment, `top.${key}`, value);
  }
  grid.append(fragment);
  els.fieldsPanel.replaceChildren(grid);
}

async function loadServerInfo() {
  try {
    const response = await fetch("/api/file");
    if (!response.ok) return;
    const info = await response.json();
    if (!info.available) return;
    state.serverFile = info;
    els.serverFileButton.hidden = false;
    setText(els.sourceLabel, `${info.path} · ${formatBytes(info.size)}`);
    startServerScan();
  } catch (_error) {
    // Opening index.html directly is supported through the file input.
  }
}

async function startServerScan() {
  if (!state.serverFile) return;
  state.serverScanToken += 1;
  const token = state.serverScanToken;
  if (state.serverAbortController) state.serverAbortController.abort();
  state.serverAbortController = new AbortController();
  state.source = "server";
  resetRecords();
  setText(els.sourceLabel, `${state.serverFile.path} · ${formatBytes(state.serverFile.size)}`);
  setText(els.loadState, "扫描中");

  try {
    const response = await fetch("/api/scan", { signal: state.serverAbortController.signal });
    if (!response.ok || !response.body) throw new Error(await response.text());
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let carry = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      carry += decoder.decode(value, { stream: true });
      const lines = carry.split("\n");
      carry = lines.pop() || "";
      for (const line of lines) handleServerEvent(line, token);
    }
    if (carry.trim()) handleServerEvent(carry, token);
  } catch (error) {
    if (error.name === "AbortError") return;
    setText(els.loadState, "失败");
    setText(els.detailTitle, error.message || String(error));
  }
}

function handleServerEvent(line, token) {
  if (token !== state.serverScanToken) return;
  if (!line.trim()) return;
  const event = JSON.parse(line);
  if (event.type === "record") {
    state.records.push(event.record);
    setText(els.recordCount, state.records.length.toLocaleString());
    if (event.loadedBytes) setText(els.loadedSize, formatBytes(event.loadedBytes));
    if (state.records.length % 25 === 0) renderRecords();
    if (!state.selectedId) selectRecord(event.record);
  }
  if (event.type === "progress") {
    setText(els.loadedSize, `${formatBytes(event.loadedBytes)} / ${formatBytes(event.size)}`);
  }
  if (event.type === "done") {
    renderRecords();
    setText(els.loadState, "完成");
    setText(els.recordCount, event.count.toLocaleString());
    setText(els.loadedSize, formatBytes(event.loadedBytes));
  }
}

function scanLocalFile(file) {
  if (!file) return;
  state.serverScanToken += 1;
  state.localScanToken += 1;
  const token = state.localScanToken;
  state.localFile = file;
  if (state.serverAbortController) state.serverAbortController.abort();
  state.source = "local";
  resetRecords();
  setText(els.sourceLabel, `${file.name} · ${formatBytes(file.size)}`);
  setText(els.loadState, "准备读取");
  if (ensureWorker()) {
    state.worker.postMessage({ type: "scanFile", file });
    return;
  }
  scanLocalFileInMainThread(file, token, "Worker 被浏览器安全策略拦截，已切换到兼容读取");
}

function concatBytes(left, right) {
  if (!left.length) return right.slice();
  const merged = new Uint8Array(left.length + right.length);
  merged.set(left, 0);
  merged.set(right, left.length);
  return merged;
}

async function* readLocalFileChunks(file) {
  const chunkSize = 1024 * 1024;
  for (let offset = 0; offset < file.size; offset += chunkSize) {
    const buffer = await file.slice(offset, Math.min(offset + chunkSize, file.size)).arrayBuffer();
    yield new Uint8Array(buffer);
  }
}

function processLocalLine(bytes, lineNumber, offset, byteLength, batch, decoder) {
  if (!byteLength) return;
  const text = decoder.decode(bytes);
  try {
    const record = JSON.parse(text);
    batch.push(JsonlViewerCore.summarizeRecord(record, lineNumber, offset, byteLength));
  } catch (error) {
    batch.push(JsonlViewerCore.summarizeParseError(error, lineNumber, offset, byteLength));
  }
}

function appendLocalBatch(batch, loadedBytes) {
  if (!batch.length) return;
  state.records.push(...batch);
  setText(els.recordCount, state.records.length.toLocaleString());
  setText(els.loadedSize, formatBytes(loadedBytes));
  renderRecords();
  if (!state.selectedId && state.records.length) selectRecord(state.records[0]);
  batch.length = 0;
}

async function scanLocalFileInMainThread(file, token, reason) {
  if (token !== state.localScanToken) return;
  setText(els.loadState, "扫描中");
  setText(els.detailTitle, "兼容模式读取");
  setText(els.detailSubtitle, reason || "");

  const decoder = new TextDecoder();
  let carry = new Uint8Array(0);
  let lineStart = 0;
  let absoluteOffset = 0;
  let lineNumber = 1;
  const batch = [];

  try {
    for await (const chunk of readLocalFileChunks(file)) {
      if (token !== state.localScanToken) return;
      let segmentStart = 0;

      for (let index = 0; index < chunk.length; index += 1) {
        if (chunk[index] !== 10) continue;
        const absoluteNewline = absoluteOffset + index;
        let linePart = chunk.subarray(segmentStart, index);
        let lineLength = absoluteNewline - lineStart;

        if (linePart.length && linePart[linePart.length - 1] === 13) {
          linePart = linePart.subarray(0, linePart.length - 1);
          lineLength -= 1;
        }

        processLocalLine(concatBytes(carry, linePart), lineNumber, lineStart, lineLength, batch, decoder);
        if (batch.length >= (lineNumber === 1 ? 1 : 25)) appendLocalBatch(batch, absoluteNewline);

        lineNumber += 1;
        lineStart = absoluteNewline + 1;
        segmentStart = index + 1;
        carry = new Uint8Array(0);
      }

      carry = concatBytes(carry, chunk.subarray(segmentStart));
      absoluteOffset += chunk.length;
      setText(els.loadedSize, `${formatBytes(absoluteOffset)} / ${formatBytes(file.size)}`);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }

    if (carry.length) {
      let finalBytes = carry;
      let lineLength = absoluteOffset - lineStart;
      if (finalBytes[finalBytes.length - 1] === 13) {
        finalBytes = finalBytes.subarray(0, finalBytes.length - 1);
        lineLength -= 1;
      }
      processLocalLine(finalBytes, lineNumber, lineStart, lineLength, batch, decoder);
    }

    appendLocalBatch(batch, absoluteOffset);
    setText(els.loadState, "完成");
    setText(els.recordCount, state.records.length.toLocaleString());
    setText(els.loadedSize, formatBytes(absoluteOffset));
  } catch (error) {
    if (token !== state.localScanToken) return;
    setText(els.loadState, "失败");
    setText(els.detailTitle, "读取失败");
    setText(els.detailSubtitle, error.message || String(error));
  }
}

async function readLocalRecord(record) {
  try {
    const buffer = await state.localFile.slice(record.offset, record.offset + record.byteLength).arrayBuffer();
    const text = new TextDecoder().decode(buffer);
    const json = JSON.parse(text);
    state.detail = {
      id: record.id,
      normalized: JsonlViewerCore.normalizeRecord(json),
      raw: JsonlViewerCore.stableStringify(json, 2),
    };
    renderDetail();
  } catch (error) {
    renderDetailError(error.message || String(error));
  }
}

els.fileInput.addEventListener("change", () => {
  const file = els.fileInput.files && els.fileInput.files[0];
  scanLocalFile(file);
});

els.serverFileButton.addEventListener("click", startServerScan);

els.filterInput.addEventListener("input", () => {
  state.filter = els.filterInput.value;
  renderRecords();
});

document.querySelectorAll(".tab").forEach((button) => {
  button.addEventListener("click", () => {
    state.activeTab = button.dataset.tab;
    document.querySelectorAll(".tab").forEach((tab) => tab.classList.toggle("active", tab === button));
    document.querySelectorAll(".panel").forEach((panel) => panel.classList.toggle("active", panel.id === `${state.activeTab}Panel`));
  });
});

els.copyChatMLButton.addEventListener("click", async () => {
  if (!state.detail?.normalized?.messages) return;
  const text = JsonlViewerCore.toChatML(state.detail.normalized.messages);
  await navigator.clipboard.writeText(text);
  els.copyChatMLButton.textContent = "已复制";
  window.setTimeout(() => {
    els.copyChatMLButton.textContent = "复制 ChatML";
  }, 900);
});

resetDetail();
loadServerInfo();
