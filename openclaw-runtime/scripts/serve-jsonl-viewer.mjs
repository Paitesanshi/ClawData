import { createRequire } from "node:module";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const core = require("../viewer/core.js");
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const staticRoot = path.resolve(__dirname, "../viewer");
const requestedFile = process.argv[2] ? path.resolve(process.argv[2]) : "";
const host = process.env.HOST || "127.0.0.1";
const preferredPort = Number(process.env.PORT || 4173);

const mimeTypes = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
};

function json(res, status, value) {
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
  });
  res.end(JSON.stringify(value));
}

function text(res, status, value) {
  res.writeHead(status, {
    "content-type": "text/plain; charset=utf-8",
    "cache-control": "no-store",
  });
  res.end(value);
}

function fileInfo() {
  if (!requestedFile) return { available: false };
  const stat = fs.statSync(requestedFile);
  return {
    available: true,
    path: requestedFile,
    name: path.basename(requestedFile),
    size: stat.size,
  };
}

function sendStatic(req, res) {
  const url = new URL(req.url, `http://${req.headers.host}`);
  const pathname = url.pathname === "/" ? "/index.html" : decodeURIComponent(url.pathname);
  const candidate = path.resolve(staticRoot, "." + pathname);
  if (!candidate.startsWith(staticRoot + path.sep) && candidate !== staticRoot) {
    text(res, 403, "Forbidden");
    return;
  }
  fs.stat(candidate, (error, stat) => {
    if (error || !stat.isFile()) {
      text(res, 404, "Not found");
      return;
    }
    res.writeHead(200, {
      "content-type": mimeTypes[path.extname(candidate)] || "application/octet-stream",
      "cache-control": "no-store",
    });
    fs.createReadStream(candidate).pipe(res);
  });
}

function writeNdjson(res, value) {
  return res.write(JSON.stringify(value) + "\n");
}

function processServerLine(lineBuffer, lineNumber, offset, byteLength) {
  try {
    const record = JSON.parse(lineBuffer.toString("utf8"));
    return core.summarizeRecord(record, lineNumber, offset, byteLength);
  } catch (error) {
    return core.summarizeParseError(error, lineNumber, offset, byteLength);
  }
}

function scanServerFile(_req, res) {
  if (!requestedFile) {
    text(res, 404, "No server file was provided.");
    return;
  }

  const size = fs.statSync(requestedFile).size;
  res.writeHead(200, {
    "content-type": "application/x-ndjson; charset=utf-8",
    "cache-control": "no-store",
  });

  const stream = fs.createReadStream(requestedFile, { highWaterMark: 1024 * 1024 });
  let carry = Buffer.alloc(0);
  let lineStart = 0;
  let absoluteOffset = 0;
  let lineNumber = 1;
  let count = 0;
  let lastProgress = 0;

  stream.on("data", (chunk) => {
    let segmentStart = 0;
    for (let index = 0; index < chunk.length; index += 1) {
      if (chunk[index] !== 10) continue;

      const absoluteNewline = absoluteOffset + index;
      let part = chunk.subarray(segmentStart, index);
      let lineLength = absoluteNewline - lineStart;
      if (part.length && part[part.length - 1] === 13) {
        part = part.subarray(0, part.length - 1);
        lineLength -= 1;
      }

      const lineBuffer = carry.length ? Buffer.concat([carry, part]) : part;
      if (lineLength) {
        const summary = processServerLine(lineBuffer, lineNumber, lineStart, lineLength);
        count += 1;
        writeNdjson(res, { type: "record", record: summary, loadedBytes: absoluteNewline });
      }

      lineNumber += 1;
      lineStart = absoluteNewline + 1;
      segmentStart = index + 1;
      carry = Buffer.alloc(0);
    }

    carry = carry.length ? Buffer.concat([carry, chunk.subarray(segmentStart)]) : chunk.subarray(segmentStart);
    absoluteOffset += chunk.length;
    if (absoluteOffset - lastProgress >= 8 * 1024 * 1024) {
      writeNdjson(res, { type: "progress", loadedBytes: absoluteOffset, size });
      lastProgress = absoluteOffset;
    }
  });

  stream.on("end", () => {
    if (carry.length) {
      let lineBuffer = carry;
      let lineLength = absoluteOffset - lineStart;
      if (lineBuffer[lineBuffer.length - 1] === 13) {
        lineBuffer = lineBuffer.subarray(0, lineBuffer.length - 1);
        lineLength -= 1;
      }
      if (lineLength) {
        const summary = processServerLine(lineBuffer, lineNumber, lineStart, lineLength);
        count += 1;
        writeNdjson(res, { type: "record", record: summary, loadedBytes: absoluteOffset });
      }
    }
    writeNdjson(res, { type: "done", loadedBytes: absoluteOffset, size, count });
    res.end();
  });

  stream.on("error", (error) => {
    writeNdjson(res, { type: "fatal", message: error.message });
    res.end();
  });

  res.on("close", () => {
    stream.destroy();
  });
}

function readRecord(res, url) {
  if (!requestedFile) {
    text(res, 404, "No server file was provided.");
    return;
  }

  const offset = Number(url.searchParams.get("offset"));
  const length = Number(url.searchParams.get("length"));
  if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(length) || offset < 0 || length < 0) {
    text(res, 400, "Invalid offset or length.");
    return;
  }

  const chunks = [];
  const stream = fs.createReadStream(requestedFile, { start: offset, end: offset + length - 1 });
  stream.on("data", (chunk) => chunks.push(chunk));
  stream.on("error", (error) => text(res, 500, error.message));
  stream.on("end", () => {
    try {
      const textValue = Buffer.concat(chunks).toString("utf8");
      const record = JSON.parse(textValue);
      json(res, 200, {
        normalized: core.normalizeRecord(record),
        raw: core.stableStringify(record, 2),
      });
    } catch (error) {
      text(res, 500, error.message);
    }
  });
}

function createServer() {
  return http.createServer((req, res) => {
    const url = new URL(req.url, `http://${req.headers.host}`);
    if (url.pathname === "/api/file") {
      try {
        json(res, 200, fileInfo());
      } catch (error) {
        json(res, 200, { available: false, error: error.message });
      }
      return;
    }
    if (url.pathname === "/api/scan") {
      scanServerFile(req, res);
      return;
    }
    if (url.pathname === "/api/record") {
      readRecord(res, url);
      return;
    }
    sendStatic(req, res);
  });
}

function listen(port) {
  const server = createServer();
  server.on("error", (error) => {
    if (error.code === "EADDRINUSE" && port < preferredPort + 20) {
      listen(port + 1);
      return;
    }
    throw error;
  });
  server.listen(port, host, () => {
    const target = requestedFile ? ` with ${requestedFile}` : "";
    console.log(`JSONL viewer${target}`);
    console.log(`http://${host}:${port}`);
  });
}

listen(preferredPort);
