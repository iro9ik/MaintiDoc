#!/usr/bin/env node
/**
 * Zero-dependency Node 24+ CDP browser verification harness for MaintiDoc.
 * Drives headless Chrome or Edge via globalThis.WebSocket + fetch against a running Streamlit app.
 */

import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";

const DEFAULT_URL = "http://localhost:8501";
const DEFAULT_TIMEOUT_MS = 45000;

function printUsage() {
  const lines = [
    "Usage: node tests/e2e_suite/live_browser_check.mjs [options]",
    "",
    "Options:",
    `  --url <url>                 Streamlit base URL (default: ${DEFAULT_URL})`,
    "  --browser auto|chrome|edge  Headless browser binary selection (default: auto)",
    "  --expect-ollama auto|up|down Expected Ollama availability (default: auto)",
    `  --timeout-ms <ms>           Timeout per stage in milliseconds (default: ${DEFAULT_TIMEOUT_MS})`,
    "  --keep-session              Keep the Stage 4 chat session in sidebar history",
    "  --help                      Show this help message and exit",
  ];
  console.log(lines.join("\n"));
}

function parseArgs(argv) {
  const opts = {
    url: DEFAULT_URL,
    browser: "auto",
    expectOllama: "auto",
    timeoutMs: DEFAULT_TIMEOUT_MS,
    keepSession: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") {
      opts.help = true;
      return opts;
    }
    if (arg === "--keep-session") {
      opts.keepSession = true;
      continue;
    }
    if (arg === "--url") {
      const val = argv[++i];
      if (!val) throw new Error("Missing value for --url");
      opts.url = val;
      continue;
    }
    if (arg.startsWith("--url=")) {
      opts.url = arg.slice("--url=".length);
      continue;
    }
    if (arg === "--browser") {
      const val = argv[++i];
      if (!val) throw new Error("Missing value for --browser");
      opts.browser = val;
      continue;
    }
    if (arg.startsWith("--browser=")) {
      opts.browser = arg.slice("--browser=".length);
      continue;
    }
    if (arg === "--expect-ollama") {
      const val = argv[++i];
      if (!val) throw new Error("Missing value for --expect-ollama");
      opts.expectOllama = val;
      continue;
    }
    if (arg.startsWith("--expect-ollama=")) {
      opts.expectOllama = arg.slice("--expect-ollama=".length);
      continue;
    }
    if (arg === "--timeout-ms") {
      const val = Number(argv[++i]);
      if (!Number.isFinite(val) || val <= 0) {
        throw new Error(`Invalid --timeout-ms value: ${val}`);
      }
      opts.timeoutMs = Math.floor(val);
      continue;
    }
    if (arg.startsWith("--timeout-ms=")) {
      const val = Number(arg.slice("--timeout-ms=".length));
      if (!Number.isFinite(val) || val <= 0) {
        throw new Error(`Invalid --timeout-ms value: ${val}`);
      }
      opts.timeoutMs = Math.floor(val);
      continue;
    }
    throw new Error(`Unknown argument: ${arg}`);
  }

  if (!["auto", "chrome", "edge"].includes(opts.browser)) {
    throw new Error(`Invalid --browser value: ${opts.browser}`);
  }
  if (!["auto", "up", "down"].includes(opts.expectOllama)) {
    throw new Error(`Invalid --expect-ollama value: ${opts.expectOllama}`);
  }
  try {
    new URL(opts.url);
  } catch {
    throw new Error(`Invalid --url value: ${opts.url}`);
  }
  return opts;
}

function resolveBrowserBinary(browserPref) {
  const chromeCandidates = [
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  ];
  const edgeCandidates = [
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
    "/usr/bin/microsoft-edge",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
  ];

  const candidates = [];
  if (browserPref === "auto" && process.env.BROWSER_BIN) {
    candidates.push(process.env.BROWSER_BIN);
  }
  if (browserPref === "chrome") {
    candidates.push(...chromeCandidates);
  } else if (browserPref === "edge") {
    candidates.push(...edgeCandidates);
  } else {
    candidates.push(...chromeCandidates, ...edgeCandidates);
  }

  for (const candidate of candidates) {
    if (candidate && fs.existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error(
    `No compatible Chrome/Edge executable found for --browser=${browserPref}. Checked: ${candidates.join(", ")}`
  );
}

async function resolveOllamaExpectation(mode) {
  if (mode === "up" || mode === "down") {
    return mode;
  }
  try {
    const resp = await fetch("http://127.0.0.1:11434/api/tags", {
      signal: AbortSignal.timeout(2000),
    });
    return resp.status === 200 ? "up" : "down";
  } catch {
    return "down";
  }
}

async function preflightStreamlitHealth(baseUrl) {
  const healthUrl = new URL("/_stcore/health", baseUrl).toString();
  let resp;
  try {
    resp = await fetch(healthUrl, { signal: AbortSignal.timeout(5000) });
  } catch (err) {
    throw new Error(`Streamlit server unreachable at ${healthUrl}: ${err?.message || err}`);
  }
  if (resp.status !== 200) {
    throw new Error(`Streamlit health check at ${healthUrl} returned HTTP ${resp.status}`);
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

class CdpClient {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
    this.closed = false;

    ws.addEventListener("message", (event) => {
      let msg;
      try {
        msg = JSON.parse(String(event.data));
      } catch {
        return;
      }
      if (msg.id !== undefined) {
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        this.pending.delete(msg.id);
        clearTimeout(entry.timer);
        if (msg.error) {
          entry.reject(new Error(`CDP ${entry.method} failed: ${msg.error.message || JSON.stringify(msg.error)}`));
        } else {
          entry.resolve(msg.result || {});
        }
      } else if (msg.method) {
        const handlers = this.listeners.get(msg.method);
        if (handlers) {
          for (const handler of handlers) {
            try {
              handler(msg.params || {}, msg.sessionId);
            } catch {
              // ignore listener exceptions
            }
          }
        }
      }
    });

    ws.addEventListener("close", () => {
      this.closed = true;
      for (const [, entry] of this.pending) {
        clearTimeout(entry.timer);
        entry.reject(new Error(`CDP WebSocket closed before ${entry.method} completed`));
      }
      this.pending.clear();
    });
  }

  on(method, handler) {
    if (!this.listeners.has(method)) {
      this.listeners.set(method, new Set());
    }
    this.listeners.get(method).add(handler);
  }

  send(method, params = {}, sessionId = undefined, timeoutMs = 15000) {
    if (this.closed || this.ws.readyState !== WebSocket.OPEN) {
      return Promise.reject(new Error(`CDP socket not open for ${method}`));
    }
    const id = this.nextId++;
    const payload = { id, method, params };
    if (sessionId) {
      payload.sessionId = sessionId;
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`CDP command timed out (${timeoutMs}ms): ${method}`));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer, method });
      this.ws.send(JSON.stringify(payload));
    });
  }
}

async function launchHeadlessBrowser(browserBin, profileDir) {
  const args = [
    "--headless=new",
    "--disable-gpu",
    "--no-first-run",
    "--no-default-browser-check",
    "--no-sandbox",
    "--remote-debugging-port=0",
    `--user-data-dir=${profileDir}`,
    "--window-size=1440,900",
    "about:blank",
  ];

  const child = spawn(browserBin, args, {
    stdio: ["ignore", "ignore", "pipe"],
    windowsHide: true,
  });

  const wsUrl = await new Promise((resolve, reject) => {
    let stderrBuf = "";
    const timer = setTimeout(() => {
      reject(new Error(`Timed out waiting for DevTools WebSocket URL. stderr=${stderrBuf}`));
    }, 10000);

    const onData = (chunk) => {
      stderrBuf += chunk.toString("utf8");
      const match = stderrBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (match) {
        clearTimeout(timer);
        child.stderr.off("data", onData);
        child.off("exit", onExit);
        resolve(match[1]);
      }
    };

    const onExit = (code, signal) => {
      clearTimeout(timer);
      reject(new Error(`Browser exited early (code=${code}, signal=${signal}). stderr=${stderrBuf}`));
    };

    child.stderr.on("data", onData);
    child.once("exit", onExit);
  });

  return { child, wsUrl };
}

async function waitForProcessExit(child, timeoutMs) {
  if (child.exitCode !== null || child.signalCode !== null) {
    return true;
  }
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      child.off("exit", onExit);
      resolve(false);
    }, timeoutMs);
    const onExit = () => {
      clearTimeout(timer);
      resolve(true);
    };
    child.once("exit", onExit);
  });
}

async function connectWebSocket(wsUrl) {
  const ws = new WebSocket(wsUrl);
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("Timed out connecting to CDP WebSocket")), 8000);
    ws.addEventListener("open", () => {
      clearTimeout(timer);
      resolve();
    });
    ws.addEventListener("error", () => {
      clearTimeout(timer);
      reject(new Error("CDP WebSocket connection error"));
    });
  });
  return ws;
}

class CheckReporter {
  constructor() {
    this.results = [];
  }

  record(name, ok, detail = "") {
    this.results.push({ name, ok: Boolean(ok), detail });
    const tag = ok ? "PASS" : "FAIL";
    const suffix = detail ? ` - ${detail}` : "";
    console.log(`[${tag}] ${name}${suffix}`);
  }

  assert(name, condition, detailOnFail = "") {
    if (condition) {
      this.record(name, true);
      return true;
    }
    this.record(name, false, detailOnFail || "Assertion failed");
    return false;
  }

  summary() {
    const passed = this.results.filter((r) => r.ok).length;
    const failed = this.results.length - passed;
    console.log("");
    console.log(`Summary: ${passed} passed, ${failed} failed (${this.results.length} total)`);
    return failed === 0 ? 0 : 1;
  }
}

async function main() {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (err) {
    console.error(`Argument error: ${err.message}`);
    printUsage();
    process.exit(1);
  }

  if (opts.help) {
    printUsage();
    process.exit(0);
  }

  if (typeof globalThis.WebSocket !== "function" || typeof globalThis.fetch !== "function") {
    console.error("Node 24+ with native WebSocket and fetch is required.");
    process.exit(1);
  }

  const browserBin = resolveBrowserBinary(opts.browser);
  await preflightStreamlitHealth(opts.url);
  const ollamaMode = await resolveOllamaExpectation(opts.expectOllama);

  const profileDir = await fsp.mkdtemp(path.join(os.tmpdir(), "maintidoc-e2e-"));
  let child = null;
  let ws = null;
  let cdp = null;
  let sessionId = null;

  const reporter = new CheckReporter();
  const runtimeExceptions = [];

  const cleanup = async () => {
    try {
      if (cdp && !cdp.closed) {
        await cdp.send("Browser.close", {}, undefined, 2000).catch(() => {});
      }
    } catch {
      // ignore
    }
    try {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.close();
      }
    } catch {
      // ignore
    }
    if (child) {
      const exited = await waitForProcessExit(child, 2500);
      if (!exited) {
        try {
          child.kill("SIGKILL");
        } catch {
          // ignore
        }
        const killed = await waitForProcessExit(child, 500);
        if (!killed && process.platform === "win32" && child.pid) {
          spawnSync("taskkill", ["/PID", String(child.pid), "/T", "/F"], { stdio: "ignore" });
        }
      }
    }
    try {
      await fsp.rm(profileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
    } catch {
      // ignore cleanup failures
    }
  };

  let signalAborted = false;
  const onSignal = (sig) => {
    if (signalAborted) return;
    signalAborted = true;
    console.error(`Received ${sig}, cleaning up headless browser...`);
    cleanup().finally(() => process.exit(1));
  };
  process.on("SIGINT", onSignal);
  process.on("SIGTERM", onSignal);

  const evalInPage = async (expression) => {
    const res = await cdp.send(
      "Runtime.evaluate",
      { expression, returnByValue: true, awaitPromise: true },
      sessionId,
      opts.timeoutMs
    );
    if (res.exceptionDetails) {
      const msg =
        res.exceptionDetails.exception?.description ||
        res.exceptionDetails.text ||
        "Unknown page evaluation error";
      throw new Error(`Page evaluation error: ${msg}`);
    }
    return res.result ? res.result.value : undefined;
  };

  const waitUntil = async (fn, description, timeoutMs = opts.timeoutMs, intervalMs = 150) => {
    const deadline = Date.now() + timeoutMs;
    let lastErr = null;
    while (Date.now() < deadline) {
      try {
        const val = await fn();
        if (val) return val;
      } catch (err) {
        lastErr = err;
      }
      await sleep(intervalMs);
    }
    if (lastErr) {
      throw new Error(`Timed out waiting for ${description}: ${lastErr.message}`);
    }
    throw new Error(`Timed out waiting for ${description}`);
  };

  const waitForStreamlitIdle = async (timeoutMs = opts.timeoutMs) => {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const ready = await evalInPage(`(() => {
        const app = document.querySelector('[data-testid="stApp"]');
        if (!app) return false;
        const skeleton = document.querySelector('[data-testid="stSkeleton"]');
        if (skeleton !== null) return false;
        const statusWidget = document.querySelector('[data-testid="stStatusWidget"]');
        const runningIcon = document.querySelector('[data-testid="stStatusWidgetRunningIcon"]');
        if (statusWidget !== null && runningIcon !== null) return false;
        const mainBlock = document.querySelector('[data-testid="stMainBlockContainer"]');
        if (!mainBlock || mainBlock.innerText.trim().length === 0) return false;
        return true;
      })()`);
      if (ready) {
        await sleep(250);
        const stillIdle = await evalInPage(`(() => {
          const skeleton = document.querySelector('[data-testid="stSkeleton"]');
          const runningIcon = document.querySelector('[data-testid="stStatusWidgetRunningIcon"]');
          return skeleton === null && runningIcon === null;
        })()`);
        if (stillIdle) {
          return true;
        }
      }
      await sleep(150);
    }
    throw new Error(`Streamlit did not reach idle hydrated state within ${timeoutMs}ms`);
  };

  const clickPoint = async (x, y) => {
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y }, sessionId);
    await cdp.send(
      "Input.dispatchMouseEvent",
      { type: "mousePressed", x, y, button: "left", clickCount: 1 },
      sessionId
    );
    await cdp.send(
      "Input.dispatchMouseEvent",
      { type: "mouseReleased", x, y, button: "left", clickCount: 1 },
      sessionId
    );
  };

  const clickSelector = async (selector) => {
    const coords = await evalInPage(`(() => {
      const root = document.querySelector(${JSON.stringify(selector)});
      if (!root) return null;
      const target = root.matches("button, a, textarea, input, [role='button']")
        ? root
        : (root.querySelector("button, a, textarea, input, [role='button']") || root);
      target.scrollIntoView({ block: "center", inline: "center" });
      const rect = target.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    })()`);
    if (!coords) {
      throw new Error(`Clickable element not found or invisible for selector: ${selector}`);
    }
    await clickPoint(coords.x, coords.y);
  };

  const clickButtonByText = async (containerSelector, patterns, exact = false) => {
    const coords = await evalInPage(`((sel, pats, isExact) => {
      const container = document.querySelector(sel);
      if (!container) return null;
      const buttons = Array.from(container.querySelectorAll("button"));
      for (const btn of buttons) {
        const clone = btn.cloneNode(true);
        clone.querySelectorAll('[data-testid="stIconMaterial"], svg').forEach((n) => n.remove());
        const txt = clone.innerText.trim();
        const low = txt.toLowerCase();
        for (const p of pats) {
          const pLow = p.toLowerCase();
          if (isExact ? low === pLow : low.includes(pLow)) {
            btn.scrollIntoView({ block: "center", inline: "center" });
            const rect = btn.getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0 && !btn.disabled) {
              return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2, label: txt };
            }
          }
        }
      }
      return null;
    })(${JSON.stringify(containerSelector)}, ${JSON.stringify(patterns)}, ${JSON.stringify(exact)})`);
    if (!coords) {
      return null;
    }
    await clickPoint(coords.x, coords.y);
    return coords.label;
  };

  const typeIntoChatInput = async (text) => {
    await clickSelector('[data-testid="stChatInputTextArea"]');
    await evalInPage(`(() => {
      const ta = document.querySelector('[data-testid="stChatInputTextArea"]');
      if (ta && document.activeElement !== ta) ta.focus();
    })()`);
    await cdp.send("Input.insertText", { text }, sessionId);
    await evalInPage(`((val) => {
      const ta = document.querySelector('[data-testid="stChatInputTextArea"]');
      if (!ta) return;
      if (!ta.value) {
        const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
        setter.call(ta, val);
        ta.dispatchEvent(new Event("input", { bubbles: true }));
      }
    })(${JSON.stringify(text)})`);

    await waitUntil(
      () =>
        evalInPage(`(() => {
          const btn = document.querySelector('[data-testid="stChatInputSubmitButton"]');
          return Boolean(btn && !btn.disabled);
        })()`),
      "chat submit button enabled",
      5000,
      100
    );
    await clickSelector('[data-testid="stChatInputSubmitButton"]');
  };

  const checkNoExceptions = async (stageName) => {
    const domExc = await evalInPage(`(() => {
      const exc = document.querySelector('[data-testid="stException"]');
      return exc ? exc.innerText.trim() : null;
    })()`);
    reporter.assert(
      `${stageName}: zero Streamlit or JS runtime exceptions`,
      runtimeExceptions.length === 0 && domExc === null,
      domExc || runtimeExceptions.join("; ")
    );
  };

  const auditUnslopUI = async (pageName) => {
    const audit = await evalInPage(`(() => {
      const rootSelectors = [
        '[data-testid="stSidebarUserContent"]',
        '[data-testid="stMainBlockContainer"]',
        '[data-testid="stBottom"]',
        '[data-testid="stDialog"]',
      ];
      const excludeSelector = '[data-testid="stSkillsNudge"], [data-testid="stSkillsNudgeAnchor"], [data-testid="stIconMaterial"], svg, style, script';
      const isExcluded = (el) => Boolean(el.closest(excludeSelector));

      const emojiRe = /[\\u{1F300}-\\u{1FAFF}\\u2600-\\u27BF\\uFE0F]/u;
      const buzzRe = /\\b(?:delve|seamless|elevate|empower|flywheel|synergy)\\b/i;
      const numPrefixRe = /\\b(?:01|02|03)\\s*(?:\\/\\/|[.|:-])/;
      const fakeBadgeRe = /\\b(?:LIVE|BETA|PRO|POPULAR)\\b/;
      const genericBtnRe = /^(click here|learn more|read more|submit|cliquez ici|en savoir plus|soumettre)$/i;
      const trailArrowRe = /(?:->|\\u2192|\\u2190)\\s*$/;
      const acronymAllow = new Set(["PDF", "CLIP", "MCP", "CMMS", "GMAO", "HITL", "API", "RAG", "SVG", "LLM", "SQL", "URL", "UI", "UX", "AI", "IA"]);

      const violations = {
        emojis: [],
        shadows: [],
        gradients: [],
        stripes: [],
        weights: [],
        animations: [],
        transitions: [],
        copy: [],
      };

      const parseRgb = (str) => {
        const m = String(str || "").match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([0-9.]+))?\\)/i);
        if (!m) return null;
        const alpha = m[4] !== undefined ? Number(m[4]) : 1;
        if (alpha === 0) return null;
        return [Number(m[1]), Number(m[2]), Number(m[3])];
      };

      let appBg = "transparent";
      let rgb = null;
      for (const bgEl of [
        document.querySelector('[data-testid="stApp"]'),
        document.querySelector('[data-testid="stAppViewContainer"]'),
        document.body,
        document.documentElement,
      ]) {
        if (!bgEl) continue;
        const bgVal = getComputedStyle(bgEl).backgroundColor;
        const parsed = parseRgb(bgVal);
        if (parsed) {
          appBg = bgVal;
          rgb = parsed;
          break;
        }
      }
      const darkThemeOk = Boolean(rgb && (rgb[0] + rgb[1] + rgb[2]) / 3 < 64);

      for (const rootSel of rootSelectors) {
        const root = document.querySelector(rootSel);
        if (!root) continue;

        // Walk text nodes skipping excluded subtrees
        const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = walker.nextNode())) {
          const parent = node.parentElement;
          if (!parent || isExcluded(parent)) continue;
          const text = (node.nodeValue || "").trim();
          if (!text) continue;
          if (emojiRe.test(text)) violations.emojis.push(text.slice(0, 60));
          if (buzzRe.test(text)) violations.copy.push("buzzword: " + text.slice(0, 60));
          if (numPrefixRe.test(text)) violations.copy.push("decorative-num: " + text.slice(0, 60));
          if (fakeBadgeRe.test(text)) violations.copy.push("fake-badge: " + text.slice(0, 60));
          if (/Oops!/i.test(text)) violations.copy.push("oops: " + text.slice(0, 60));
          if (text.includes("\\u2014") && text.length > 2) violations.copy.push("em-dash: " + text.slice(0, 60));
        }

        const elements = [root, ...root.querySelectorAll("*")];
        for (const el of elements) {
          if (isExcluded(el)) continue;
          const cs = getComputedStyle(el);
          if (cs.display === "none") continue;

          if (el.classList.contains("animate-pulse") || el.classList.contains("animate-bounce")) {
            violations.animations.push(el.tagName);
          }

          const tProps = String(cs.transitionProperty || "").split(",").map((p) => p.trim());
          const tDurs = String(cs.transitionDuration || "").split(",").map((d) => parseFloat(d) || 0);
          const hasActiveTransitionAll = tProps.some((prop, idx) => {
            const dur = tDurs[idx % Math.max(tDurs.length, 1)] || 0;
            return prop === "all" && dur > 0;
          });
          if (hasActiveTransitionAll && (el.matches('[data-testid="stMainBlockContainer"], [data-testid="stChatMessage"], [data-testid="stChatInput"], button'))) {
            violations.transitions.push(el.tagName);
          }

          const fw = Number(cs.fontWeight);
          if (Number.isFinite(fw) && fw > 700) {
            violations.weights.push(el.tagName + ":" + fw);
          }

          if (cs.boxShadow && cs.boxShadow !== "none") {
            const isFocusRing = el.matches("button:focus, input:focus, textarea:focus");
            if (!isFocusRing && el.matches('[data-testid="stChatInput"], [data-testid="stChatMessage"], button, [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stMetric"], [data-testid="stExpander"]')) {
              violations.shadows.push(el.tagName + ":" + cs.boxShadow.slice(0, 40));
            }
          }

          if (cs.backgroundImage && /gradient\\(/i.test(cs.backgroundImage)) {
            violations.gradients.push(el.tagName + ":" + cs.backgroundImage.slice(0, 40));
          }
          if (cs.webkitBackgroundClip === "text" || cs.backgroundClip === "text") {
            violations.gradients.push("bg-clip-text:" + el.tagName);
          }

          const isAlert = Boolean(el.closest('[role="alert"], [data-testid="stAlert"]'));
          if (!isAlert) {
            const bl = parseFloat(cs.borderLeftWidth || "0");
            const br = parseFloat(cs.borderRightWidth || "0");
            const bt = parseFloat(cs.borderTopWidth || "0");
            const bb = parseFloat(cs.borderBottomWidth || "0");
            if (bl >= 3 && br <= 1 && bt <= 1 && bb <= 1) {
              violations.stripes.push(el.tagName + ":bl=" + bl);
            }
          }

          if (el.matches("button, a")) {
            const clone = el.cloneNode(true);
            clone.querySelectorAll('[data-testid="stIconMaterial"], svg').forEach((n) => n.remove());
            const btxt = clone.innerText.trim();
            if (btxt) {
              if (genericBtnRe.test(btxt)) violations.copy.push("generic-btn:" + btxt);
              if (trailArrowRe.test(btxt)) violations.copy.push("trail-arrow:" + btxt);
            }
          }

          if (el.matches("p, span, div") && el.children.length === 0) {
            const txt = (el.innerText || "").trim();
            const fsPx = parseFloat(cs.fontSize || "16");
            const words = txt.split(/\\s+/).filter(Boolean);
            const next = el.nextElementSibling;
            if (
              txt &&
              fsPx <= 13 &&
              words.length >= 1 &&
              words.length <= 4 &&
              cs.textTransform === "uppercase" &&
              next &&
              next.matches("h1, h2, h3") &&
              !words.every((w) => acronymAllow.has(w))
            ) {
              violations.copy.push("eyebrow:" + txt);
            }
          }
        }
      }

      return { darkThemeOk, appBg, violations };
    })()`);

    reporter.assert(`${pageName} unslop-ui: dark theme active`, audit.darkThemeOk, `bg=${audit.appBg}`);
    reporter.assert(`${pageName} unslop-ui: zero emojis`, audit.violations.emojis.length === 0, audit.violations.emojis.join(", "));
    reporter.assert(`${pageName} unslop-ui: zero drop shadows`, audit.violations.shadows.length === 0, audit.violations.shadows.join(", "));
    reporter.assert(`${pageName} unslop-ui: zero gradients`, audit.violations.gradients.length === 0, audit.violations.gradients.join(", "));
    reporter.assert(`${pageName} unslop-ui: zero decorative edge stripes`, audit.violations.stripes.length === 0, audit.violations.stripes.join(", "));
    reporter.assert(
      `${pageName} unslop-ui: font-weight <= 700, no pulse/bounce, no transition-all`,
      audit.violations.weights.length === 0 && audit.violations.animations.length === 0 && audit.violations.transitions.length === 0,
      JSON.stringify({
        weights: audit.violations.weights,
        animations: audit.violations.animations,
        transitions: audit.violations.transitions,
      })
    );
    reporter.assert(`${pageName} unslop-ui: clean copy (no slop badges/numbers/buzzwords/em-dashes)`, audit.violations.copy.length === 0, audit.violations.copy.join(", "));
  };

  try {
    const launched = await launchHeadlessBrowser(browserBin, profileDir);
    child = launched.child;
    ws = await connectWebSocket(launched.wsUrl);
    cdp = new CdpClient(ws);

    cdp.on("Runtime.exceptionThrown", (params) => {
      const desc = params?.exceptionDetails?.exception?.description || params?.exceptionDetails?.text || "Runtime exception";
      runtimeExceptions.push(desc);
    });

    const { targetId } = await cdp.send("Target.createTarget", { url: opts.url });
    const attached = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
    sessionId = attached.sessionId;

    await cdp.send("Page.enable", {}, sessionId);
    await cdp.send("Runtime.enable", {}, sessionId);
    await cdp.send("DOM.enable", {}, sessionId);

    await waitForStreamlitIdle(opts.timeoutMs);

    // -----------------------------------------------------------------------
    // Stage 1: Shell, Chrome Hiding & Sidebar Collapse
    // -----------------------------------------------------------------------
    const stage1 = await evalInPage(`(() => {
      const header = document.querySelector('[data-testid="stHeader"]') || document.querySelector("header");
      const headerStyle = header ? getComputedStyle(header) : null;
      const headerVisible = Boolean(headerStyle && headerStyle.display !== "none" && headerStyle.visibility !== "hidden");

      const hiddenSelectors = [
        ".stDeployButton",
        ".stAppDeployButton",
        '[data-testid="stAppDeployButton"]',
        '[data-testid="stToolbar"]',
        "footer",
        "#MainMenu",
        '[data-testid="stMainMenu"]',
        '[data-testid="stDecoration"]',
      ];
      const exposedChrome = [];
      for (const sel of hiddenSelectors) {
        for (const el of document.querySelectorAll(sel)) {
          const cs = getComputedStyle(el);
          const rect = el.getBoundingClientRect();
          if (cs.display !== "none" && cs.visibility !== "hidden" && rect.height > 0 && rect.width > 0) {
            exposedChrome.push(sel);
          }
        }
      }

      const sidebar = document.querySelector('[data-testid="stSidebar"]');
      const sidebarRect = sidebar ? sidebar.getBoundingClientRect() : null;
      const navButtons = Array.from(
        document.querySelectorAll('[data-testid="stSidebarUserContent"] button')
      ).map((btn) => {
        const clone = btn.cloneNode(true);
        clone.querySelectorAll('[data-testid="stIconMaterial"], svg').forEach((n) => n.remove());
        return clone.innerText.trim();
      }).filter(Boolean);

      return {
        headerVisible,
        exposedChrome,
        sidebarWidth: sidebarRect ? sidebarRect.width : 0,
        topNav: navButtons.slice(0, 4),
      };
    })()`);

    reporter.assert("Stage 1: header remains visible for sidebar collapse", stage1.headerVisible);
    reporter.assert("Stage 1: Streamlit deploy/toolbar/footer chrome hidden", stage1.exposedChrome.length === 0, stage1.exposedChrome.join(", "));
    reporter.assert("Stage 1: sidebar starts expanded", stage1.sidebarWidth > 200, `width=${stage1.sidebarWidth}`);
    reporter.assert(
      "Stage 1: exact top 4 sidebar nav buttons",
      JSON.stringify(stage1.topNav) === JSON.stringify(["New chat", "Artifacts", "Tickets", "Connectors"]),
      JSON.stringify(stage1.topNav)
    );

    await clickSelector('[data-testid="stSidebarCollapseButton"]');
    await waitUntil(
      () =>
        evalInPage(`(() => {
          const sb = document.querySelector('[data-testid="stSidebar"]');
          const expand = document.querySelector('[data-testid="stExpandSidebarButton"]');
          const sbWidth = sb ? sb.getBoundingClientRect().width : 999;
          const expandRect = expand ? expand.getBoundingClientRect() : null;
          return (sbWidth < 50 || (sb && sb.getAttribute("aria-expanded") === "false")) && Boolean(expandRect && expandRect.width > 0 && expandRect.height > 0);
        })()`),
      "sidebar collapse and expand button visibility"
    );
    reporter.record("Stage 1: stSidebarCollapseButton collapses sidebar and reveals stExpandSidebarButton", true);

    await clickSelector('[data-testid="stExpandSidebarButton"]');
    await waitUntil(
      () =>
        evalInPage(`(() => {
          const sb = document.querySelector('[data-testid="stSidebar"]');
          return Boolean(sb && sb.getBoundingClientRect().width > 200);
        })()`),
      "sidebar re-expansion"
    );
    await sleep(350);
    reporter.record("Stage 1: stExpandSidebarButton re-expands sidebar", true);
    await checkNoExceptions("Stage 1");

    // -----------------------------------------------------------------------
    // Stage 2: Chat Layout, Empty State, Pill Input & unslop-ui Audit
    // -----------------------------------------------------------------------
    const stage2 = await evalInPage(`(() => {
      const hasForm = document.querySelector('[data-testid="stForm"]') !== null;
      const bodyText = document.body.innerText || "";
      const legacyStrings = ["Question technique", "Photo ou schema", "Photo ou sch\\u00e9ma", "Rechercher une r\\u00e9ponse", "Rechercher une reponse", "maintidoc_qa_form"];
      const legacyFound = legacyStrings.filter((s) => bodyText.includes(s));

      const stMain = document.querySelector('[data-testid="stMain"], section.stMain, #stMain, [data-testid="stAppScrollToBottomContainer"]');
      const mainBlock = document.querySelector('[data-testid="stMainBlockContainer"]');
      const bottomBlock = document.querySelector('[data-testid="stBottomBlockContainer"]');
      const stMainRect = stMain ? stMain.getBoundingClientRect() : null;
      const mainRect = mainBlock ? mainBlock.getBoundingClientRect() : null;
      const bottomRect = bottomBlock ? bottomBlock.getBoundingClientRect() : null;
      const mainCs = mainBlock ? getComputedStyle(mainBlock) : null;
      const bottomCs = bottomBlock ? getComputedStyle(bottomBlock) : null;

      const stMainCenter = stMainRect ? (stMainRect.left + stMainRect.right) / 2 : 0;
      const mainCenter = mainRect ? (mainRect.left + mainRect.right) / 2 : 0;
      const bottomCenter = bottomRect ? (bottomRect.left + bottomRect.right) / 2 : 0;

      const mainText = mainBlock ? mainBlock.innerText : "";
      const starterChips = mainBlock ? Array.from(mainBlock.querySelectorAll("button")).filter((b) => {
        const r = b.getBoundingClientRect();
        return r.width > 0 && r.height > 0 && b.innerText.trim().length > 0;
      }).map((b) => b.innerText.trim()) : [];

      const chatInput = document.querySelector('[data-testid="stChatInput"]');
      const ta = document.querySelector('[data-testid="stChatInputTextArea"]');
      const uploadBtn = document.querySelector('[data-testid="stChatInputFileUploadButton"]');
      const submitBtn = document.querySelector('[data-testid="stChatInputSubmitButton"]');
      const micBtn = document.querySelector('[data-testid="stChatInputMicButton"]');

      const pillNodes = chatInput ? [chatInput, ...chatInput.querySelectorAll("div")] : [];
      const has28pxRadius = pillNodes.some((el) => getComputedStyle(el).borderRadius === "28px");
      const redRgb = "rgb(255, 75, 75)";
      const hasRedPreFocus = pillNodes.some((el) => {
        const cs = getComputedStyle(el);
        return cs.borderColor === redRgb || cs.borderTopColor === redRgb || cs.outlineColor === redRgb;
      });
      const submitCs = submitBtn ? getComputedStyle(submitBtn) : null;
      const submitVisible = Boolean(submitBtn && submitBtn.getBoundingClientRect().width > 0);
      const submitNonRed = Boolean(submitCs && submitCs.backgroundColor !== redRgb && submitCs.color !== redRgb);
      const uploadVisible = Boolean(uploadBtn && uploadBtn.getBoundingClientRect().width > 0);
      const micHiddenOrAbsent = !micBtn || getComputedStyle(micBtn).display === "none" || micBtn.getBoundingClientRect().width === 0;

      return {
        hasForm,
        legacyFound,
        mainMaxWidthOk: Boolean(mainCs && (mainCs.maxWidth === "780px" || (mainRect && mainRect.width <= 781))),
        bottomMaxWidthOk: Boolean(bottomCs && (bottomCs.maxWidth === "780px" || (bottomRect && bottomRect.width <= 781))),
        mainCenteredOk: Boolean(stMainRect && mainRect && Math.abs(mainCenter - stMainCenter) <= 32),
        bottomCenteredOk: Boolean(stMainRect && bottomRect && Math.abs(bottomCenter - stMainCenter) <= 32),
        hasMaintiDocTitle: mainText.includes("MaintiDoc"),
        lineCount: mainText.split(/\\n+/).map((s) => s.trim()).filter(Boolean).length,
        starterChipsCount: starterChips.length,
        has28pxRadius,
        hasRedPreFocus,
        uploadVisible,
        submitVisible,
        submitNonRed,
        micHiddenOrAbsent,
      };
    })()`);

    reporter.assert("Stage 2: legacy QA form completely absent", !stage2.hasForm && stage2.legacyFound.length === 0, stage2.legacyFound.join(", "));
    reporter.assert("Stage 2: 780px centered main and bottom workspace", stage2.mainMaxWidthOk && stage2.bottomMaxWidthOk && stage2.mainCenteredOk && stage2.bottomCenteredOk, JSON.stringify(stage2));
    reporter.assert("Stage 2: empty state shows MaintiDoc title, subtitle, and 3 starter chips", stage2.hasMaintiDocTitle && stage2.lineCount >= 2 && stage2.starterChipsCount === 3, `chips=${stage2.starterChipsCount}`);
    reporter.assert("Stage 2: pill chat input has border-radius 28px and neutral pre-focus border", stage2.has28pxRadius && !stage2.hasRedPreFocus);

    await clickSelector('[data-testid="stChatInputTextArea"]');
    await sleep(100);
    const hasRedOnFocus = await evalInPage(`(() => {
      const redRgb = "rgb(255, 75, 75)";
      const root = document.querySelector('[data-testid="stChatInput"]');
      if (!root) return true;
      for (const el of [root, ...root.querySelectorAll("*")]) {
        const cs = getComputedStyle(el);
        if (cs.borderColor === redRgb || cs.borderTopColor === redRgb || cs.outlineColor === redRgb) {
          return true;
        }
      }
      return false;
    })()`);
    reporter.assert("Stage 2: focused chat input has no red focus outline", !hasRedOnFocus);
    reporter.assert("Stage 2: + upload button visible, non-red submit visible, mic absent", stage2.uploadVisible && stage2.submitVisible && stage2.submitNonRed && stage2.micHiddenOrAbsent);

    await auditUnslopUI("Chat");
    await checkNoExceptions("Stage 2");

    // -----------------------------------------------------------------------
    // Stage 3: Dedicated Pages (Artifacts, Tickets, Connectors, New chat)
    // -----------------------------------------------------------------------
    await clickButtonByText('[data-testid="stSidebarUserContent"]', ["Artifacts"], true);
    await waitUntil(
      () =>
        evalInPage(`(() => {
          const main = document.querySelector('[data-testid="stMainBlockContainer"]');
          const txt = main ? main.innerText : "";
          return /artifacts/i.test(txt) && document.querySelector('[data-testid="stFileUploader"]') !== null;
        })()`),
      "Artifacts page render"
    );
    await waitForStreamlitIdle();
    const artifactsInfo = await evalInPage(`(() => {
      const main = document.querySelector('[data-testid="stMainBlockContainer"]');
      const txt = main ? main.innerText : "";
      const hasLegacyLabels = ["Documents PDF", "Documents index\\u00e9s", "PDFs / Documents"].some((l) => txt.includes(l));
      const hasUploader = document.querySelector('[data-testid="stFileUploader"]') !== null;
      const deleteButtons = Array.from(main ? main.querySelectorAll("button") : []).filter((b) =>
        /(delete|suppr)/i.test(b.innerText)
      );
      return {
        hasArtifactsWord: /artifacts/i.test(txt),
        hasLegacyLabels,
        hasUploader,
        deleteCount: deleteButtons.length,
      };
    })()`);
    reporter.assert("Stage 3: Artifacts page renders Artifacts label, uploader, and no legacy PDFs/Documents labels", artifactsInfo.hasArtifactsWord && !artifactsInfo.hasLegacyLabels && artifactsInfo.hasUploader);

    if (artifactsInfo.deleteCount > 0) {
      await clickButtonByText('[data-testid="stMainBlockContainer"]', ["delete", "suppr"], false);
      await waitUntil(
        () => evalInPage(`Boolean(document.querySelector('[data-testid="stDialog"], [role="dialog"]'))`),
        "Artifacts delete confirmation dialog"
      );
      reporter.record("Stage 3: Artifacts delete opens @st.dialog modal", true);

      await clickButtonByText('[data-testid="stDialog"], [role="dialog"]', ["cancel", "annuler", "non"], false);
      await waitUntil(
        () => evalInPage(`!document.querySelector('[data-testid="stDialog"], [role="dialog"]')`),
        "Artifacts dialog close on Cancel"
      );
      const afterCancelCount = await evalInPage(`(() => {
        const main = document.querySelector('[data-testid="stMainBlockContainer"]');
        return Array.from(main ? main.querySelectorAll("button") : []).filter((b) => /(delete|suppr)/i.test(b.innerText)).length;
      })()`);
      reporter.assert("Stage 3: Artifacts dialog Cancel preserves indexed artifacts", afterCancelCount === artifactsInfo.deleteCount);
    }
    await auditUnslopUI("Artifacts");
    await checkNoExceptions("Stage 3 (Artifacts)");

    await clickButtonByText('[data-testid="stSidebarUserContent"]', ["Tickets"], true);
    await waitUntil(
      () =>
        evalInPage(`(() => {
          const txt = (document.querySelector('[data-testid="stMainBlockContainer"]')?.innerText || "").toLowerCase();
          return txt.includes("pending drafts") || txt.includes("brouillons");
        })()`),
      "Tickets page render"
    );
    await waitForStreamlitIdle();
    const ticketsInfo = await evalInPage(`(() => {
      const txt = (document.querySelector('[data-testid="stMainBlockContainer"]')?.innerText || "").toLowerCase();
      return {
        hasPending: txt.includes("pending drafts") || txt.includes("brouillons"),
        hasApproved: txt.includes("approved tickets") || txt.includes("tickets approuv"),
        hasHistory: txt.includes("intervention history") || txt.includes("historique"),
        hasEtape3: txt.includes("etape 3") || txt.includes("\\u00e9tape 3"),
      };
    })()`);
    reporter.assert("Stage 3: Tickets page shows all 3 Etape 3 sections", ticketsInfo.hasPending && ticketsInfo.hasApproved && ticketsInfo.hasHistory && ticketsInfo.hasEtape3, JSON.stringify(ticketsInfo));
    await auditUnslopUI("Tickets");
    await checkNoExceptions("Stage 3 (Tickets)");

    await clickButtonByText('[data-testid="stSidebarUserContent"]', ["Connectors"], true);
    await waitUntil(
      () =>
        evalInPage(`(() => {
          const txt = (document.querySelector('[data-testid="stMainBlockContainer"]')?.innerText || "").toLowerCase();
          return txt.includes("telegram") && txt.includes("fastmcp");
        })()`),
      "Connectors page render"
    );
    await waitForStreamlitIdle();
    const connectorsInfo = await evalInPage(`(() => {
      const txt = (document.querySelector('[data-testid="stMainBlockContainer"]')?.innerText || "").toLowerCase();
      return {
        hasMessaging: txt.includes("telegram") && txt.includes("discord") && txt.includes("whatsapp"),
        hasMcp: (txt.includes("cmms") || txt.includes("gmao")) && txt.includes("fastmcp"),
        hasMultimodalRag: txt.includes("multimodal rag") || txt.includes("rag multimodal"),
      };
    })()`);
    reporter.assert("Stage 3: Connectors page shows Messaging Channels and External MCP without Multimodal RAG", connectorsInfo.hasMessaging && connectorsInfo.hasMcp && !connectorsInfo.hasMultimodalRag, JSON.stringify(connectorsInfo));
    await auditUnslopUI("Connectors");
    await checkNoExceptions("Stage 3 (Connectors)");

    await clickButtonByText('[data-testid="stSidebarUserContent"]', ["New chat"], true);
    await waitUntil(
      () =>
        evalInPage(`(() => {
          const msgs = document.querySelectorAll('[data-testid="stChatMessage"]').length;
          const mainText = document.querySelector('[data-testid="stMainBlockContainer"]')?.innerText || "";
          return msgs === 0 && mainText.includes("MaintiDoc");
        })()`),
      "New chat page render"
    );
    await waitForStreamlitIdle();
    const returnedEmpty = await evalInPage(`(() => {
      const msgs = document.querySelectorAll('[data-testid="stChatMessage"]').length;
      const mainText = document.querySelector('[data-testid="stMainBlockContainer"]')?.innerText || "";
      return msgs === 0 && mainText.includes("MaintiDoc");
    })()`);
    reporter.assert("Stage 3: New chat returns cleanly to empty Chat view", returnedEmpty);

    // -----------------------------------------------------------------------
    // Stage 4: Live Chat Interaction, Bubbles & Streaming/Error Handling
    // -----------------------------------------------------------------------
    await typeIntoChatInput("Resumer les procedures de maintenance principales");
    await waitUntil(
      () =>
        evalInPage(`(() => {
          const ta = document.querySelector('[data-testid="stChatInputTextArea"]');
          const msgs = document.querySelectorAll('[data-testid="stChatMessage"]');
          return Boolean(ta && !ta.disabled && msgs.length >= 2);
        })()`),
      "live chat response and unlocked input",
      opts.timeoutMs
    );
    await waitForStreamlitIdle(opts.timeoutMs);

    const chatCheck = await evalInPage(`(() => {
      const mainBlock = document.querySelector('[data-testid="stMainBlockContainer"]');
      const mainRect = mainBlock ? mainBlock.getBoundingClientRect() : null;
      const msgs = Array.from(document.querySelectorAll('[data-testid="stChatMessage"]'));
      if (msgs.length < 2 || !mainRect) return { count: msgs.length };

      const userMsg = msgs[0];
      const assistantMsg = msgs[msgs.length - 1];
      const userAvatar = userMsg.querySelector('[data-testid="stChatMessageAvatarUser"]');
      const userAvatarHidden = !userAvatar || getComputedStyle(userAvatar).display === "none" || userAvatar.getBoundingClientRect().width === 0;

      const userBubbleTarget = userMsg.querySelector('[data-testid="stChatMessageContent"]') || userMsg;
      const userRect = userBubbleTarget.getBoundingClientRect();
      const userMsgRect = userMsg.getBoundingClientRect();
      const rightGap = mainRect.right - userRect.right;
      const leftOffset = userRect.left - mainRect.left;
      const rightAligned = rightGap <= 36 || leftOffset > rightGap;
      const compactWidth = userRect.width <= mainRect.width * 0.78 || userMsgRect.width <= mainRect.width * 0.78;

      const parseOpaqueRgb = (str) => {
        const m = String(str || "").match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([0-9.]+))?\\)/i);
        if (!m) return null;
        if (m[4] !== undefined && Number(m[4]) === 0) return null;
        return [Number(m[1]), Number(m[2]), Number(m[3])];
      };
      let bubbleBg = null;
      for (const cand of [userMsg, userBubbleTarget, ...userBubbleTarget.querySelectorAll("div")]) {
        if (!cand) continue;
        const parsed = parseOpaqueRgb(getComputedStyle(cand).backgroundColor);
        if (parsed) {
          bubbleBg = parsed;
          break;
        }
      }
      const darkCharcoalBg = Boolean(bubbleBg && (bubbleBg[0] + bubbleBg[1] + bubbleBg[2]) / 3 < 95);

      const assistantMsgRect = assistantMsg.getBoundingClientRect();
      const assistantContent = assistantMsg.querySelector('[data-testid="stChatMessageContent"]') || assistantMsg;
      const assistantRect = assistantContent.getBoundingClientRect();
      const assistantLeftAligned =
        assistantMsgRect.left - mainRect.left <= mainRect.right - assistantMsgRect.right + 20 &&
        assistantRect.left < userRect.left;

      const assistantText = assistantMsg.innerText.trim();
      const ta = document.querySelector('[data-testid="stChatInputTextArea"]');
      return {
        count: msgs.length,
        userAvatarHidden,
        rightAligned,
        compactWidth,
        darkCharcoalBg,
        assistantLeftAligned,
        assistantText,
        hasTraceback: assistantText.includes("Traceback (most recent call last)") || document.body.innerText.includes("Traceback (most recent call last)"),
        hasRawUri: assistantText.includes("postgresql://"),
        inputUnlocked: Boolean(ta && !ta.disabled),
      };
    })()`);

    reporter.assert("Stage 4: renders user and assistant chat bubbles", chatCheck.count >= 2);
    reporter.assert("Stage 4: user bubble is right-aligned, compact, dark charcoal, with hidden default avatar", Boolean(chatCheck.userAvatarHidden && chatCheck.rightAligned && chatCheck.compactWidth && chatCheck.darkCharcoalBg), JSON.stringify(chatCheck));
    reporter.assert("Stage 4: assistant bubble is left-aligned", Boolean(chatCheck.assistantLeftAligned));
    reporter.assert("Stage 4: zero Python tracebacks or raw DB URIs", !chatCheck.hasTraceback && !chatCheck.hasRawUri);

    if (ollamaMode === "up") {
      reporter.assert(
        "Stage 4 (Ollama UP): assistant returned substantial answer",
        Boolean(chatCheck.assistantText && chatCheck.assistantText.length >= 10),
        `len=${chatCheck.assistantText?.length || 0}`
      );
    } else {
      const lowAns = (chatCheck.assistantText || "").toLowerCase();
      reporter.assert(
        "Stage 4 (Ollama DOWN): inline notice names Ollama or PostgreSQL",
        lowAns.includes("ollama") || lowAns.includes("postgresql") || lowAns.includes("docker"),
        chatCheck.assistantText
      );
    }
    reporter.assert("Stage 4: chat input re-enabled after response", Boolean(chatCheck.inputUnlocked));
    await checkNoExceptions("Stage 4");

    if (!opts.keepSession) {
      await clickButtonByText('[data-testid="stSidebarUserContent"]', ["delete", "suppr"], false).catch(() => null);
      await waitForStreamlitIdle(5000).catch(() => {});
    }
  } finally {
    await cleanup();
  }

  const exitCode = reporter.summary();
  process.exit(exitCode);
}

main().catch((err) => {
  console.error(`[FAIL] Fatal error: ${err?.stack || err?.message || err}`);
  process.exit(1);
});
