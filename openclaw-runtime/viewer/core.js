(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.JsonlViewerCore = api;
  }
})(typeof self !== "undefined" ? self : globalThis, function () {
  const ROLE_MAP = {
    human: "user",
    user: "user",
    assistant: "assistant",
    gpt: "assistant",
    bot: "assistant",
    ai: "assistant",
    system: "system",
    tool: "tool",
    function: "tool",
    observation: "tool",
  };

  function isObject(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
  }

  function normalizeRole(value) {
    const role = String(value || "unknown").trim().toLowerCase();
    return ROLE_MAP[role] || role || "unknown";
  }

  function truncate(value, maxLength) {
    const text = String(value || "").replace(/\s+/g, " ").trim();
    if (text.length <= maxLength) return text;
    return text.slice(0, Math.max(0, maxLength - 1)).trimEnd() + "…";
  }

  function stableStringify(value, spaces) {
    try {
      return JSON.stringify(value, null, spaces);
    } catch (_error) {
      return String(value);
    }
  }

  function blockToText(block) {
    if (block == null) return "";
    if (typeof block === "string") return block;
    if (Array.isArray(block)) return block.map(blockToText).join("\n");
    if (!isObject(block)) return String(block);
    if (typeof block.text === "string") return block.text;
    if (typeof block.value === "string") return block.value;
    if (typeof block.content === "string") return block.content;
    if (Array.isArray(block.content)) return block.content.map(blockToText).join("\n");
    if (typeof block.input === "string") return block.input;
    if (block.input !== undefined) return stableStringify(block.input, 2);
    return stableStringify(block, 2);
  }

  function normalizeBlock(block) {
    if (block == null) return { type: "empty", text: "" };
    if (typeof block === "string") return { type: "text", text: block };
    if (!isObject(block)) return { type: "value", text: String(block) };

    const type = String(block.type || block.kind || "object");
    if (type === "text") return { type: "text", text: block.text || "" };
    if (type === "image_url") {
      const url = isObject(block.image_url) ? block.image_url.url : block.image_url;
      return { type: "image_url", text: url || "" };
    }
    if (type === "tool_use") {
      return {
        type: "tool_use",
        name: block.name || block.id || "tool",
        text: stableStringify(block.input || {}, 2),
      };
    }
    if (type === "tool_result") {
      return {
        type: "tool_result",
        name: block.tool_use_id || block.id || "tool_result",
        text: blockToText(block.content),
        isError: Boolean(block.is_error),
      };
    }
    if (type === "function_call") {
      return {
        type: "function_call",
        name: block.name || "function_call",
        text: stableStringify(block.arguments || block, 2),
      };
    }
    if (typeof block.text === "string" || typeof block.value === "string" || typeof block.content === "string") {
      return { type, text: blockToText(block) };
    }
    return { type, text: stableStringify(block, 2) };
  }

  function normalizeContent(content, fallback) {
    const source = content === undefined ? fallback : content;
    if (Array.isArray(source)) return source.map(normalizeBlock);
    return [normalizeBlock(source)];
  }

  function messageText(message) {
    return (message.blocks || []).map((block) => block.text || "").join("\n").trim();
  }

  function normalizeMessage(message, index) {
    if (typeof message === "string") {
      return {
        role: "unknown",
        name: "",
        blocks: [{ type: "text", text: message }],
        rawIndex: index,
      };
    }

    const raw = isObject(message) ? message : { content: message };
    const role = normalizeRole(raw.role || raw.from || raw.author?.role || raw.sender || raw.type);
    const fallback = raw.value ?? raw.text ?? raw.prompt ?? raw.completion ?? raw.response ?? raw.output;
    const blocks = normalizeContent(raw.content, fallback);

    if (Array.isArray(raw.tool_calls) && raw.tool_calls.length) {
      blocks.push({
        type: "tool_calls",
        name: "tool_calls",
        text: stableStringify(raw.tool_calls, 2),
      });
    }
    if (raw.function_call) {
      blocks.push({
        type: "function_call",
        name: raw.function_call.name || "function_call",
        text: stableStringify(raw.function_call.arguments || raw.function_call, 2),
      });
    }

    return {
      role,
      name: raw.name || raw.recipient || raw.author?.name || "",
      blocks,
      rawIndex: index,
    };
  }

  function normalizeMessageArray(messages) {
    return messages.map((message, index) => normalizeMessage(message, index));
  }

  function normalizeSystem(system) {
    if (!system) return [];
    if (Array.isArray(system)) {
      if (!system.length) return [];
      return [{
        role: "system",
        name: "",
        blocks: normalizeContent(system),
        rawIndex: -1,
      }];
    }
    return [normalizeMessage({ role: "system", content: system }, -1)];
  }

  function normalizeResponse(response) {
    if (!response) return [];
    if (Array.isArray(response)) return normalizeMessageArray(response);
    if (isObject(response)) {
      return [normalizeMessage({
        role: response.role || "assistant",
        content: response.content ?? response.text ?? response.output ?? response.message,
        name: response.name,
        tool_calls: response.tool_calls,
      }, 0)];
    }
    return [normalizeMessage({ role: "assistant", content: response }, 0)];
  }

  function parseChatMLString(text) {
    if (typeof text !== "string" || !text.includes("<|im_start|>")) return [];
    const messages = [];
    const pattern = /<\|im_start\|>\s*([^\n<|]+)\n([\s\S]*?)(?:<\|im_end\|>|$)/g;
    let match;
    while ((match = pattern.exec(text))) {
      const role = normalizeRole(match[1]);
      const content = match[2].replace(/\n?$/, "");
      messages.push(normalizeMessage({ role, content }, messages.length));
    }
    return messages;
  }

  function rootCandidates(record) {
    const candidates = [{ path: "$", value: record }];
    if (isObject(record)) {
      for (const key of ["raw_payload", "payload", "data", "body", "sample", "example", "record"]) {
        if (isObject(record[key]) || Array.isArray(record[key]) || typeof record[key] === "string") {
          candidates.push({ path: "$." + key, value: record[key] });
        }
      }
    }
    return candidates;
  }

  function fromShareGPT(root) {
    const source = Array.isArray(root.conversations) ? root.conversations : root.conversation;
    if (!Array.isArray(source)) return null;
    return normalizeMessageArray(source.map((item) => ({
      role: item.role || item.from || item.speaker,
      content: item.content ?? item.value ?? item.text,
    })));
  }

  function fromInstruction(root) {
    const hasInstruction = root.instruction || root.prompt || root.input || root.output || root.response || root.completion;
    if (!hasInstruction) return null;

    const userParts = [];
    if (root.instruction) userParts.push(root.instruction);
    if (root.prompt && !String(root.prompt).includes("<|im_start|>")) userParts.push(root.prompt);
    if (root.input && root.input !== root.instruction) userParts.push(root.input);
    const assistant = root.output ?? root.response ?? root.completion;

    const messages = [];
    if (userParts.length) {
      messages.push(normalizeMessage({ role: "user", content: userParts.join("\n\n") }, 0));
    }
    if (assistant !== undefined) {
      messages.push(normalizeMessage({ role: "assistant", content: assistant }, 1));
    }
    return messages.length ? messages : null;
  }

  function extractMessages(record) {
    if (typeof record === "string") {
      const chatml = parseChatMLString(record);
      return chatml.length ? { kind: "chatml", path: "$", messages: chatml } : {
        kind: "text",
        path: "$",
        messages: [normalizeMessage({ role: "unknown", content: record }, 0)],
      };
    }

    for (const candidate of rootCandidates(record)) {
      const root = candidate.value;
      if (typeof root === "string") {
        const chatml = parseChatMLString(root);
        if (chatml.length) return { kind: "chatml", path: candidate.path, messages: chatml };
        continue;
      }

      if (Array.isArray(root)) {
        if (root.length && isObject(root[0]) && (root[0].role || root[0].from || root[0].content || root[0].value)) {
          return { kind: "messages", path: candidate.path, messages: normalizeMessageArray(root) };
        }
        continue;
      }

      if (!isObject(root)) continue;

      for (const key of ["chatml", "text"]) {
        const chatml = parseChatMLString(root[key]);
        if (chatml.length) return { kind: "chatml", path: candidate.path + "." + key, messages: chatml };
      }
      const promptChatML = parseChatMLString(root.prompt);
      if (promptChatML.length) {
        return { kind: "chatml", path: candidate.path + ".prompt", messages: promptChatML.concat(normalizeResponse(root.completion || root.response || root.output)) };
      }

      if (Array.isArray(root.messages)) {
        const kind = candidate.path.includes("raw_payload") ? "trajectory" : "messages";
        return {
          kind,
          path: candidate.path + ".messages",
          messages: normalizeSystem(root.system).concat(normalizeMessageArray(root.messages), normalizeResponse(root.response)),
        };
      }

      const shareGPT = fromShareGPT(root);
      if (shareGPT) return { kind: "sharegpt", path: candidate.path, messages: shareGPT };

      const instruction = fromInstruction(root);
      if (instruction) return { kind: "instruction", path: candidate.path, messages: instruction };
    }

    return { kind: "json", path: "$", messages: [] };
  }

  function firstDefined(values) {
    return values.find((value) => value !== undefined && value !== null && value !== "");
  }

  function normalizeTime(value) {
    if (value === undefined || value === null || value === "") return "";
    if (typeof value === "number" && Number.isFinite(value)) {
      const millis = value > 100000000000 ? value : value * 1000;
      const date = new Date(millis);
      return Number.isNaN(date.getTime()) ? String(value) : date.toISOString();
    }
    return String(value);
  }

  function extractMeta(record) {
    const rawPayload = isObject(record) ? record.raw_payload : null;
    const root = rawPayload || (isObject(record) ? record : {});
    const response = isObject(root.response) ? root.response : {};
    const meta = isObject(root.meta) ? root.meta : {};

    return {
      model: firstDefined([root.model, response.model, record?.model_from_trajectory, meta.routed_model]),
      sessionId: firstDefined([root.session_id, record?.session_id]),
      requestId: firstDefined([root.request_id, record?.request_id, meta.request_id]),
      status: firstDefined([root.status, meta.status_code]),
      callType: firstDefined([root.call_type, meta.path]),
      turnIndex: firstDefined([record?.turn_index, root.turn_index]),
      createdAt: normalizeTime(firstDefined([root.start_time, meta.created_at, root.timestamp, record?.timestamp])),
      rawBytes: firstDefined([record?.raw_json_bytes, root.raw_json_bytes]),
      sha256: firstDefined([record?.raw_json_sha256, root.raw_json_sha256]),
      source: firstDefined([meta.source, meta.agent_kind, root.user_agent]),
    };
  }

  function topFields(record) {
    if (!isObject(record)) return {};
    const result = {};
    for (const [key, value] of Object.entries(record)) {
      if (value == null || typeof value !== "object") result[key] = value;
    }
    return result;
  }

  function roleCounts(messages) {
    const counts = {};
    for (const message of messages) {
      counts[message.role] = (counts[message.role] || 0) + 1;
    }
    return counts;
  }

  function normalizeRecord(record) {
    const extracted = extractMessages(record);
    const messages = extracted.messages;
    const meta = extractMeta(record);
    const counts = roleCounts(messages);
    const charCount = messages.reduce((sum, message) => sum + messageText(message).length, 0);

    return {
      kind: extracted.kind,
      sourcePath: extracted.path,
      meta,
      stats: {
        messageCount: messages.length,
        charCount,
        roleCounts: counts,
      },
      topFields: topFields(record),
      messages,
    };
  }

  function makeTitle(normalized, lineNumber) {
    const messages = normalized.messages || [];
    const meta = normalized.meta || {};
    const user = findTitleMessage(messages, "user");
    const assistant = findTitleMessage(messages, "assistant");
    const any = findTitleMessage(messages);
    if (normalized.kind === "trajectory" && !user && meta.requestId) {
      return truncate([meta.model, meta.requestId].filter(Boolean).join(" · "), 120);
    }
    const titleText = messageText(user || assistant || any || {});
    return truncate(
      cleanTitleText(titleText) || titleText ||
      meta.requestId ||
      meta.sessionId ||
      "Line " + lineNumber,
      120
    );
  }

  function cleanTitleText(text) {
    return String(text || "")
      .replace(/<antThinking>[\s\S]*?<\/antThinking>/g, "")
      .replace(/<system-hint>[\s\S]*?<\/system-hint>/g, "")
      .trim();
  }

  function lowSignalTitle(text) {
    const clean = cleanTitleText(text);
    return !clean ||
      clean.startsWith("OBSERVATION:") ||
      clean.startsWith("{") ||
      clean.startsWith("[") ||
      clean.includes("tool_use_id") ||
      clean.includes("<system-reminder>");
  }

  function findTitleMessage(messages, role) {
    return messages.find((message) => {
      if (role && message.role !== role) return false;
      const hasTextBlock = (message.blocks || []).some((block) => block.type === "text" && block.text);
      return hasTextBlock && !lowSignalTitle(messageText(message));
    });
  }

  function makeSubtitle(normalized) {
    const meta = normalized.meta || {};
    return [meta.model, meta.sessionId, meta.requestId, meta.createdAt]
      .filter(Boolean)
      .map((value) => truncate(value, 48))
      .join(" · ");
  }

  function summarizeRecord(record, lineNumber, offset, byteLength) {
    const normalized = normalizeRecord(record);
    return {
      id: lineNumber,
      lineNumber,
      offset,
      byteLength,
      kind: normalized.kind,
      title: makeTitle(normalized, lineNumber),
      subtitle: makeSubtitle(normalized),
      stats: normalized.stats,
      meta: normalized.meta,
    };
  }

  function summarizeParseError(error, lineNumber, offset, byteLength) {
    return {
      id: lineNumber,
      lineNumber,
      offset,
      byteLength,
      kind: "error",
      title: error && error.message ? error.message : "Parse error",
      subtitle: "",
      stats: { messageCount: 0, charCount: 0, roleCounts: {} },
      meta: {},
      error: true,
    };
  }

  function toChatML(messages) {
    return (messages || []).map((message) => {
      const role = message.role || "unknown";
      return "<|im_start|>" + role + "\n" + messageText(message) + "\n<|im_end|>";
    }).join("\n");
  }

  return {
    normalizeRecord,
    summarizeRecord,
    summarizeParseError,
    messageText,
    stableStringify,
    toChatML,
    truncate,
  };
});
