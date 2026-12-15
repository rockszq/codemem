# codemem recall hook（contrib）

被动召回层：每轮提问时从本地 `~/.codemem/mem.sqlite` 粗筛相关记忆并注入上下文。
不属于上游核心（不在 `packages/` 内），是 fork 的本地使用层；官方 MCP 工具面不变。

## 分档

| 档 | 内容 | 依赖 |
|---|---|---|
| 必带档（关键词） | `codemem_recall.py` 标准库部分：IDF 粗筛 + 质量闸门 + trace，缺语义依赖时自动降级 | Python 3.10+ |
| 语义档（可选） | `semantic_recall`：读 `~/.codemem/rag/vectors.npz` + bge-small-zh ONNX 模型 | numpy、onnxruntime、tokenizers + 向量索引（`CODEMEM_SEMANTIC=0` 可关） |

向量索引由本目录 `recall_embed.py` 全量生成（ONNX 版，无 torch）：
先把 Release 的 `codemem-bge-model.zip` 解压到 `~/.codemem/onnx/bge-small-zh-v1.5/`，
`pip install numpy onnxruntime tokenizers` 后跑 `python recall_embed.py`。
没有它时自动只跑关键词档，不报错。
分块（100 字符、句界优先）与取代标记剥离规则须与作者侧 `codemem_rag.py` 逐字一致——
后者用锚定整行的 `^\[已被 #\d+ 取代\][^\n]*\n?`，不是任意位置的子串；两边改一侧须同步另一侧，
否则条目 chunk 数会漂移（2026-12-15 实测 17 条各多 1 chunk）。
本机存在 `codemem_rag.py` 时用 `python recall_embed.py --check-parity` 校验正则与全库分块逐条一致（缺失脚本自动 SKIP）。

时间感知边界（2026-12-15 论证后定）：渲染块标注的是条目**入库日期**
（`ingested=`，UTC 转本地），不是事件发生时间——批量导入时两者可差数月，
不要据此断言「这件事最近才发生」。时间词条件加权（最近/上周→新条目加权）
已论证否决并延期：本库时间型问法实测已全对（见回归集时间型守卫 case）、
语义通道不吃该加权会造成通道间不一致、且无真实时间型语料可验证。
需要重议时先补带负对照的时间型回归 case 再谈。

## 宿主矩阵

| 宿主 | MCP | 被动召回 |
|---|---|---|
| WorkBuddy | `mcp.json` → 全局 codemem | 原生 `UserPromptSubmit` hook（`--host=workbuddy` 默认双形状输出） |
| OpenCode | `opencode.jsonc` 的 `mcp.codemem` | 本目录 `opencode-plugin/`（`ctx.session.hook("context")`，spawn `--host=plain`） |
| Codex | `config.toml` 的 `mcp_servers.codemem` | `--host=codex` 输出档已实现，**未经真机验证**；注册法见下，未验证通过前按 MCP-only 使用 |
| QODER / DSH | 各自 MCP 配置 → 同一全局 dist | 无 hook 注册面：仅 MCP 显式检索（软 Hook：任务开始先 `memory_search`） |

## 安装

前置：全局已装 codemem（上游 `npm i -g codemem` + 本 fork 的 core dist 补丁），
且 `~/.codemem/mem.sqlite` 已有记忆条目。

Windows 一键版：`powershell -File install.ps1`（只拷文件 + 打印片段 + 探针，
不自动修改任何宿主配置；`-DryRun` 先看计划，`-TargetHome` 可指向隔离目录测试）。

### WorkBuddy（原生 hook）

把 `codemem_recall.py` 放到任意路径（建议 `~/.codebuddy/hooks/`），在
`~/.workbuddy/settings.json` 的 `hooks.UserPromptSubmit` 下追加一项
（注意是嵌套的 `UserPromptSubmit[].hooks[]`，不是顶层 hooks 数组）：

```json
{
  "hooks": {
    "UserPromptSubmit": [
      { "hooks": [
          { "type": "command",
            "command": "\"<python.exe>\" \"<path>/codemem_recall.py\"",
            "timeout": 15, "statusMessage": "Recalling codemem" }
      ]}
    ]
  }
}
```

注意同仓的 `~/.codebuddy/settings.json` 不会被加载，必须注册在 `.workbuddy` 下。

### OpenCode（插件）

把 `opencode-plugin/index.js` 放到 `~/.config/opencode/plugins/codemem-recall-lite/index.js`，
并把 `codemem_recall.py` 放到 `~/.codebuddy/hooks/codemem_recall.py`（插件默认按此探测）。
解释器/脚本路径可用环境变量覆盖：`CODEMEM_PYTHON`、`CODEMEM_RECALL_HOOK`。

### Codex（未验证）

其 hook 输出契约与 Claude 系同形（`hookSpecificOutput.additionalContext`），脚本支持
`--host=codex`。注册命令为 `python codemem_recall.py --host=codex`。
真机验证前请按 MCP-only 预期使用；验证结果回填本节。

## 自检

```sh
python codemem_recall.py --selftest           # 关键词通道（基线 18/21，kFP 不计）
python codemem_recall.py --selftest-semantic  # 语义通道（基线 16/16，缺索引时失败关闭）
echo '{"prompt":"codemem 中文检索"}' | python codemem_recall.py --host=plain
```

`--selftest` 读 `~/.codemem/hook_regression.json`（结论须有载体，已复核的误报写在
该文件 `known_false_positive` 字段，不计失败）。本目录附带这两份回归集的副本
（`hook_regression.json`、`semantic_regression.json`）作参考——期望里写死的条目 ID
绑定作者本机库，别的设备直接跑会出现期望外失败，先拷到 `~/.codemem/` 后按自己库的
实际命中修订再当门禁。trace 写 `~/.codemem/hook-trace.jsonl`
（含 `plen` 列，排查宿主没送 prompt 时先看它）。
