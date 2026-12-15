// codemem-recall-lite — WorkBuddy 式召回注入（python hook 直读 SQLite，无 npm/npx）
//
// 背景：官方 @codemem/opencode-plugin 每次加载都用 npx 探测 CLI，
// 在 Windows 上弹出可见控制台窗口。本插件只做"提示召回"这一件事，
// 复用 WorkBuddy 的 ~/.codebuddy/hooks/codemem_recall.py（毫秒级、直接读库），
// 所有子进程显式 windowsHide: true。
//
// 记忆写入仍由 codemem MCP 工具承担（opencode.jsonc 中的独立 mcp 配置）。
import { spawn } from "node:child_process";
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

// 路径可移植：优先环境变量，其次探测常见解释器，最后落 PATH。
// （原写死本机绝对路径，别设备不可用；corepack/python 均可。）
const PYTHON_CANDIDATES = [
  join(homedir(), "AppData", "Local", "Programs", "Python", "Python312", "python.exe"),
  join(homedir(), "AppData", "Local", "Programs", "Python", "Python313", "python.exe"),
];
const PYTHON =
  process.env.CODEMEM_PYTHON ||
  PYTHON_CANDIDATES.find((p) => existsSync(p)) ||
  (process.platform === "win32" ? "python" : "python3");
const HOOK =
  process.env.CODEMEM_RECALL_HOOK ||
  join(homedir(), ".codebuddy", "hooks", "codemem_recall.py");
const TIMEOUT_MS = 4000;
const DEBUG_LOG = join(homedir(), ".codemem", "plugin-recall-lite.log");

// 召回是静默的：没有日志就无法回答"它到底跑没跑、拿到什么 prompt"。
const trace = (fields) => {
  try {
    const line = JSON.stringify({ ts: new Date().toISOString(), ...fields }) + "\n";
    appendFileSync(DEBUG_LOG, line, "utf8");
    const lines = readFileSync(DEBUG_LOG, "utf8").split("\n").filter(Boolean);
    if (lines.length > 300) writeFileSync(DEBUG_LOG, lines.slice(-300).join("\n") + "\n", "utf8");
  } catch { /* 诊断失败不影响召回 */ }
};

const runRecall = (prompt) => new Promise((resolve) => {
  let settled = false;
  const finish = (value) => { if (!settled) { settled = true; resolve(value); } };
  if (!prompt || !prompt.trim()) return finish(null);

  let child;
  try {
    child = spawn(PYTHON, [HOOK, "--host=plain"], { windowsHide: true, stdio: ["pipe", "pipe", "pipe"] });
  } catch {
    return finish(null);
  }

  let out = "";
  child.stdout.on("data", (chunk) => { out += chunk; });
  child.stderr.on("data", () => {});
  child.on("error", () => finish(null));
  child.on("exit", () => {
    try {
      const parsed = JSON.parse(out);
      const rawText =
        parsed?.additionalContext ?? parsed?.hookSpecificOutput?.additionalContext;
      const text = Array.isArray(rawText) ? rawText.join("\n") : rawText;
      finish(typeof text === "string" && text.trim() ? text.trim() : null);
    } catch {
      finish(null);
    }
  });

  const timer = setTimeout(() => {
    try { child.kill(); } catch { /* ignore */ }
    finish(null);
  }, TIMEOUT_MS);
  if (timer.unref) timer.unref();

  try {
    child.stdin.write(JSON.stringify({ prompt }));
    child.stdin.end();
  } catch {
    finish(null);
  }
});

const latestUserMessage = (messages) => {
  if (!Array.isArray(messages)) return null;
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.role !== "user" || !Array.isArray(message.content)) continue;
    const text = message.content
      .filter((part) => part?.type === "text" && typeof part.text === "string")
      .map((part) => part.text)
      .join("\n");
    if (!text.trim()) continue;

    // 上下文压缩后，宿主的"最后一条 user 消息"可能是 <conversation-checkpoint> 摘要块，
    // 里面混着工具调用内容和历史；真实诉求在 [User]: 行里，取最后一条。
    if (text.includes("<conversation-checkpoint")) {
      let last = null;
      let match;
      const ask = /\[User\]:\s*([^\n]+)/g;
      while ((match = ask.exec(text)) !== null) last = match[1];
      if (last && last.trim()) return { id: message.id || null, text: last };
      continue;
    }
    return { id: message.id || null, text };
  }
  return null;
};

// 兜底：无论来源如何，超长文本只取尾部（真实诉求总在最后），并压平换行/标记。
const RECALL_CHAR_LIMIT = 2000;
const promptForRecall = (text) => {
  const flat = text.replace(/<[^>]{1,60}>/g, " ").replace(/\s+/g, " ").trim();
  return flat.length > RECALL_CHAR_LIMIT ? flat.slice(-RECALL_CHAR_LIMIT) : flat;
};

// 同一轮对话内每一步请求都要重新注入（system 数组按请求重建），
// 但 python 只跑一次：按 session 缓存最后一条用户消息的召回结果。
const cache = new Map();

export default {
  id: "codemem-recall-lite",
  async setup(ctx) {
    await ctx.session.hook("context", async (input) => {
      const message = latestUserMessage(input?.messages);
      if (!message) return;

      const sessionID = input?.sessionID || "unknown";
      const prompt = promptForRecall(message.text);
      const key = message.id || message.text.slice(0, 120);
      let entry = cache.get(sessionID);
      const cached = Boolean(entry && entry.key === key);
      if (!cached) {
        entry = { key, text: await runRecall(prompt) };
        cache.set(sessionID, entry);
      }
      trace({
        sid: String(sessionID).slice(-8),
        msg: message.id,
        cached,
        promptChars: prompt.length,
        promptHead: prompt.slice(0, 70),
        recallChars: entry.text ? entry.text.length : 0,
        systemParts: Array.isArray(input.system) ? input.system.length : null,
      });
      if (!entry.text) return;

      if (Array.isArray(input.system)) {
        input.system.push({ type: "text", text: entry.text });
      } else if (Array.isArray(input.messages)) {
        const target = [...input.messages].reverse().find((m) => m?.role === "user");
        if (target && Array.isArray(target.content)) {
          target.content.push({ type: "text", text: entry.text });
        }
      }
    });
  },
};
