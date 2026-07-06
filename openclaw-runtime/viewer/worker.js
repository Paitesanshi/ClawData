importScripts("./core.js");

let currentFile = null;
let currentRecords = new Map();
let scanToken = 0;
const decoder = new TextDecoder();

self.onmessage = async (event) => {
  const message = event.data || {};
  if (message.type === "scanFile") {
    scanToken += 1;
    currentFile = message.file;
    currentRecords = new Map();
    await scanFile(currentFile, scanToken);
  }
  if (message.type === "readRecord") {
    await readRecord(message.record);
  }
};

function concatBytes(left, right) {
  if (!left.length) return right.slice();
  const merged = new Uint8Array(left.length + right.length);
  merged.set(left, 0);
  merged.set(right, left.length);
  return merged;
}

function processLine(bytes, lineNumber, offset, byteLength, batch) {
  if (!byteLength) return;
  const text = decoder.decode(bytes);
  try {
    const record = JSON.parse(text);
    const summary = JsonlViewerCore.summarizeRecord(record, lineNumber, offset, byteLength);
    currentRecords.set(summary.id, summary);
    batch.push(summary);
  } catch (error) {
    const summary = JsonlViewerCore.summarizeParseError(error, lineNumber, offset, byteLength);
    currentRecords.set(summary.id, summary);
    batch.push(summary);
  }
}

async function scanFile(file, token) {
  if (!file) return;
  self.postMessage({ type: "scanStart", name: file.name, size: file.size });
  let carry = new Uint8Array(0);
  let lineStart = 0;
  let absoluteOffset = 0;
  let lineNumber = 1;
  let batch = [];

  try {
    for await (const chunk of readFileChunks(file)) {
      if (token !== scanToken) break;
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

        const lineBytes = concatBytes(carry, linePart);
        processLine(lineBytes, lineNumber, lineStart, lineLength, batch);

        if (batch.length >= (lineNumber === 1 ? 1 : 25)) {
          self.postMessage({ type: "records", records: batch, loadedBytes: absoluteNewline });
          batch = [];
        }

        lineNumber += 1;
        lineStart = absoluteNewline + 1;
        segmentStart = index + 1;
        carry = new Uint8Array(0);
      }

      carry = concatBytes(carry, chunk.subarray(segmentStart));
      absoluteOffset += chunk.length;
      self.postMessage({ type: "progress", loadedBytes: absoluteOffset, size: file.size });
    }

    if (token === scanToken && carry.length) {
      let finalBytes = carry;
      let lineLength = absoluteOffset - lineStart;
      if (finalBytes[finalBytes.length - 1] === 13) {
        finalBytes = finalBytes.subarray(0, finalBytes.length - 1);
        lineLength -= 1;
      }
      processLine(finalBytes, lineNumber, lineStart, lineLength, batch);
    }

    if (batch.length) self.postMessage({ type: "records", records: batch, loadedBytes: absoluteOffset });
    if (token === scanToken) self.postMessage({ type: "done", loadedBytes: absoluteOffset, count: currentRecords.size });
  } catch (error) {
    self.postMessage({ type: "fatal", message: error.message || String(error) });
  }
}

async function* readFileChunks(file) {
  if (file.stream) {
    try {
      const reader = file.stream().getReader();
      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          yield value;
        }
      } finally {
        reader.releaseLock();
      }
      return;
    } catch (_error) {
      // Fall through to slice reads for browsers that expose a partial File.stream API.
    }
  }

  const chunkSize = 1024 * 1024;
  for (let offset = 0; offset < file.size; offset += chunkSize) {
    const buffer = await file.slice(offset, Math.min(offset + chunkSize, file.size)).arrayBuffer();
    yield new Uint8Array(buffer);
  }
}

async function readRecord(record) {
  if (!currentFile || !record) return;
  try {
    const buffer = await currentFile.slice(record.offset, record.offset + record.byteLength).arrayBuffer();
    const text = decoder.decode(buffer);
    const json = JSON.parse(text);
    const normalized = JsonlViewerCore.normalizeRecord(json);
    self.postMessage({
      type: "detail",
      id: record.id,
      normalized,
      raw: JsonlViewerCore.stableStringify(json, 2),
    });
  } catch (error) {
    self.postMessage({
      type: "detailError",
      id: record.id,
      message: error.message || String(error),
    });
  }
}
