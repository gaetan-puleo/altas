"""DeepSeek-V4.1-Flash conversation formatter, output parser, and streaming splitter (pure Python, zero deps).

Matches ~/models/DeepSeek-V4.1-Flash-1017/chat_template.jinja:
  - Roles: system, user, assistant, tool, latest_reminder
  - Modes: thinking_mode="thinking" | "chat" + reasoning_effort (1..100 or none/minimal/low/medium/high/xhigh/max)
  - Multi-turn drop_thinking (drops old assistant reasoning_content unless tools are present)
  - DSML tool schemas & tool_calls rendering + parsing (<｜DSML｜ calls> ... </｜DSML｜ calls>)
  - Streaming parser separating reasoning_content (<think>...</think>) from final content & tool calls
"""
import json, re, uuid

BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
SYS = "<｜System｜>"
USR = "<｜User｜>"
AST = "<｜Assistant｜>"
IMG = "<｜deepseek_image｜>"
DSML = "｜DSML｜"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

EFFORT_MAP = {
    "none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100,
}

_TOOLS_HEADER = (
    '## Tools\n\n'
    'You have access to a set of tools to help answer the user\'s question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:\n\n'
    '<｜DSML｜ calls>\n'
    '<｜DSML｜ invoke name="$TOOL_NAME">\n'
    '<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>\n'
    '...\n'
    '</｜DSML｜ invoke>\n'
    '<｜DSML｜ invoke name="$TOOL_NAME2">\n'
    '...\n'
    '</｜DSML｜ invoke>\n'
    '</｜DSML｜ calls>\n\n'
    'String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n\n'
    'If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n'
    'Otherwise, output directly after </think> with tool calls or final response.\n\n'
    '### Available Tool Schemas\n\n'
)

_TOOLS_FOOTER = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"


def _joined_text(blocks):
    parts = []
    for b in blocks:
        tp = b.get("type")
        if tp == "text":
            txt = b.get("text") or ""
            if IMG in txt:
                raise ValueError(f"Text block contains image placeholder {IMG}")
            parts.append(txt)
        elif tp in ("image", "image_url"):
            parts.append(IMG)
    return "\n\n".join(parts)


def _qualified_name(name, ns):
    if isinstance(ns, dict):
        ns = ns.get("name")
    parts = name.split("::", 1)
    if len(parts) == 2:
        if ns is not None and ns != parts[0]:
            raise ValueError(f"Conflicting tool namespaces: {ns} != {parts[0]}")
        ns, name = parts[0], parts[1]
    if "::" in name:
        raise ValueError(f"Tool name must not contain '::': {name}")
    if ns is not None and "::" in ns:
        raise ValueError(f"Tool namespace must not contain '::': {ns}")
    return name if ns is None else f"{ns}::{name}"


def _render_tools(tool_list):
    schemas = []
    for tool in tool_list:
        fn = tool.get("function", tool)
        ns = tool.get("namespace") if tool.get("namespace") is not None else fn.get("namespace")
        schema = {k: v for k, v in fn.items() if k != "namespace"}
        schema["name"] = _qualified_name(fn["name"], ns)
        if isinstance(ns, dict) and ns.get("description"):
            schema["description"] = ns["description"] + "\n" + (fn.get("description") or "")
        schemas.append(json.dumps(schema, ensure_ascii=False))
    return _TOOLS_HEADER + "\n".join(schemas) + _TOOLS_FOOTER


def format_chat(
    messages,
    tools=None,
    thinking_mode=None,
    thinking=None,
    enable_thinking=None,
    reasoning_effort="high",
    drop_thinking=True,
    add_generation_prompt=True,
):
    """Render OpenAI-style messages into exact DeepSeek-V4.1 prompt text (including BOS)."""
    if thinking_mode is None:
        if thinking is not None:
            thinking_mode = "thinking" if thinking else "chat"
        elif enable_thinking is not None:
            thinking_mode = "thinking" if enable_thinking else "chat"
        else:
            thinking_mode = "chat" if reasoning_effort == "none" else "thinking"
    if thinking_mode not in ("chat", "thinking"):
        raise ValueError(f"Invalid thinking_mode: {thinking_mode}")

    if reasoning_effort is None:
        reasoning_effort = "high"
    if isinstance(reasoning_effort, str) and reasoning_effort in EFFORT_MAP:
        budget = EFFORT_MAP[reasoning_effort]
    elif isinstance(reasoning_effort, int) and not isinstance(reasoning_effort, bool) and 1 <= reasoning_effort <= 100:
        budget = reasoning_effort
    else:
        raise ValueError(f"Invalid reasoning_effort: {reasoning_effort}")

    # 1. Merge tool results & consecutive user turns into user messages with content_blocks
    merged = []
    for msg in messages:
        role = msg["role"]
        if role == "developer":
            role = "system"
            msg = {**msg, "role": "system"}
        content = msg.get("content")
        if role == "user" and msg.get("content_blocks") is not None:
            content = msg["content_blocks"]
        elif role == "tool" and msg.get("content_blocks") and not isinstance(content, str):
            content = msg["content_blocks"]
        is_blocks = isinstance(content, (list, tuple))
        prev = merged[-1] if merged else None
        if role == "tool":
            tblock = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": _joined_text(content) if is_blocks else (content or ""),
            }
            if prev is not None and prev["role"] == "user" and prev.get("task") is None:
                merged[-1] = {**prev, "content_blocks": prev["content_blocks"] + [tblock]}
            else:
                merged.append({"role": "user", "content_blocks": [tblock]})
        elif role == "user":
            blocks = list(content) if is_blocks else [{"type": "text", "text": content or ""}]
            if prev is not None and prev["role"] == "user" and prev.get("task") is None and msg.get("task") is None:
                merged[-1] = {**prev, "content_blocks": prev["content_blocks"] + blocks}
            else:
                merged.append({**msg, "content_blocks": blocks})
        else:
            merged.append(dict(msg))

    if tools:
        if merged and merged[0]["role"] == "system":
            if not merged[0].get("tools"):
                merged[0] = {**merged[0], "tools": tools}
        else:
            merged = [{"role": "system", "content": "", "tools": tools}] + merged

    # 2. Reorder tool results to match preceding assistant tool_calls order
    msgs = []
    tc_ids = []
    for m in merged:
        if m["role"] == "assistant" and m.get("tool_calls"):
            tc_ids = [tc.get("id") or tc.get("function", {}).get("id", "") for tc in m["tool_calls"]]
            msgs.append(m)
        elif m["role"] == "user" and m.get("content_blocks"):
            tblocks = []
            for b in m["content_blocks"]:
                if b.get("type") == "tool_result":
                    oidx = len(tc_ids)
                    for k_i, tcid in enumerate(tc_ids):
                        if tcid and tcid == b.get("tool_use_id", ""):
                            oidx = k_i
                            break
                    tblocks.append((oidx, b))
            if len(tblocks) > 1:
                tblocks.sort(key=lambda x: x[0])
                ti = 0
                rblocks = []
                for b in m["content_blocks"]:
                    if b.get("type") == "tool_result":
                        rblocks.append(tblocks[ti][1])
                        ti += 1
                    else:
                        rblocks.append(b)
                msgs.append({**m, "content_blocks": rblocks})
            else:
                msgs.append(m)
        else:
            msgs.append(m)

    last_user = -1
    has_tools = False
    for idx, m in enumerate(msgs):
        starts_turn = (m["role"] == "system" and idx > 0)
        if m["role"] == "user":
            blocks = m.get("content_blocks") or []
            starts_turn = (not blocks) or any(b.get("type") in ("text", "image", "image_url") for b in blocks)
        if starts_turn:
            last_user = idx
        if m.get("tools"):
            has_tools = True

    effective_drop = drop_thinking and not has_tools
    is_think = (thinking_mode == "thinking")

    out = [BOS]
    n_msgs = len(msgs)
    for idx, m in enumerate(msgs):
        role = m["role"]
        content = m.get("content")
        if isinstance(content, (list, tuple)):
            content = _joined_text(content)

        if idx == 0:
            if is_think or role == "system":
                out.append(SYS)
            if is_think:
                out.append(f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")

        if role == "system":
            if idx > 0:
                out.append(SYS)
            out.append(content or "")
            if m.get("tools"):
                out.append("\n\n" + _render_tools(m["tools"]))
            if m.get("response_format"):
                out.append("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" + json.dumps(m["response_format"], ensure_ascii=False))

        elif role == "user":
            out.append(USR)
            up = []
            for b in m.get("content_blocks") or []:
                bt = b.get("type")
                if bt == "text":
                    txt = b.get("text") or ""
                    if IMG in txt:
                        raise ValueError("Text content must not contain image placeholder token")
                    up.append(txt)
                elif bt in ("image", "image_url"):
                    up.append(IMG)
                elif bt == "tool_result":
                    tc = b.get("content", "")
                    if isinstance(tc, (list, tuple)):
                        tc = _joined_text(tc)
                    up.append(f"<tool_result>{tc}</tool_result>")
                else:
                    up.append(f"[Unsupported {bt}]")
            out.append("\n\n".join(up))

        elif role == "latest_reminder":
            out.append("<｜latest_reminder｜>" + (content or ""))

        elif role == "assistant":
            prev_has_task = idx > 0 and msgs[idx - 1].get("task") is not None
            if is_think and not prev_has_task and (not effective_drop or idx > last_user):
                rc = m.get("reasoning_content")
                if rc is None:
                    rc = m.get("thinking")
                out.append((rc or "") + THINK_CLOSE)
            out.append(content or "")
            if m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    fn = tc["function"]
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {"arguments": args}
                    if not isinstance(args, dict):
                        args = {"arguments": args}
                    params = []
                    for k_a, v_a in args.items():
                        is_s = isinstance(v_a, str)
                        val_str = v_a if is_s else json.dumps(v_a, ensure_ascii=False)
                        params.append(f'<{DSML} parameter name="{k_a}" string="{"true" if is_s else "false"}">{val_str}</{DSML} parameter>')
                    qname = _qualified_name(fn["name"], tc.get("namespace") or fn.get("namespace"))
                    body_p = ("\n".join(params) + "\n") if params else ""
                    tcs.append(f'<{DSML} invoke name="{qname}">\n{body_p}</{DSML} invoke>')
                out.append(f'\n\n<{DSML} calls>\n' + "\n".join(tcs) + f'\n</{DSML} calls>')
            if not m.get("wo_eos", False):
                out.append(EOS)
        else:
            raise ValueError(f"Unknown role: {role}")

        is_last = (idx == n_msgs - 1)
        if is_last or msgs[idx + 1]["role"] in ("assistant", "latest_reminder"):
            task = m.get("task")
            if task is not None:
                task_tokens = {
                    "action": "<｜action｜>", "query": "<｜query｜>", "authority": "<｜authority｜>",
                    "domain": "<｜domain｜>", "title": "<｜title｜>", "read_url": "<｜read_url｜>",
                }
                if task == "action":
                    out.append(AST + (THINK_OPEN if is_think else THINK_CLOSE))
                out.append(task_tokens[task])
            elif (role == "user" or (role == "system" and idx > 0)) and (add_generation_prompt or not is_last):
                want_think = is_think and (not effective_drop or idx >= last_user)
                out.append(AST + (THINK_OPEN if want_think else THINK_CLOSE))

    return "".join(out), is_think


_CALLS_RE = re.compile(r"<｜DSML｜ calls>(.*?)</｜DSML｜ calls>", re.DOTALL)
_INVOKE_RE = re.compile(r'<｜DSML｜ invoke\s+name="([^"]+)"\s*>(.*?)</｜DSML｜ invoke>', re.DOTALL)
_PARAM_RE = re.compile(r'<｜DSML｜ parameter\s+([^>]+)>(.*?)</｜DSML｜ parameter>', re.DOTALL)
_ATTR_NAME_RE = re.compile(r'\bname="([^"]+)"')
_ATTR_STR_RE = re.compile(r'\bstring="(true|false)"')


def parse_tool_calls(text):
    """Extract OpenAI-format tool_calls from DeepSeek DSML blocks, returning (clean_text, tool_calls)."""
    calls = []
    def _extract(match):
        body = match.group(1)
        for inv in _INVOKE_RE.finditer(body):
            name = inv.group(1)
            args = {}
            for pm in _PARAM_RE.finditer(inv.group(2)):
                attrs, pv = pm.group(1), pm.group(2)
                mn = _ATTR_NAME_RE.search(attrs)
                if not mn:
                    continue
                pk = mn.group(1)
                ms = _ATTR_STR_RE.search(attrs)
                is_s = (ms.group(1) == "true") if ms else True
                if is_s:
                    args[pk] = pv
                else:
                    try:
                        args[pk] = json.loads(pv)
                    except Exception:
                        args[pk] = pv
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            })
        return ""
    clean = _CALLS_RE.sub(_extract, text)
    return (clean.strip() if calls else clean), calls


def parse_assistant_output(raw_text, is_thinking=True):
    """Split raw assistant output into (reasoning_content, content, tool_calls)."""
    reasoning = None
    body = raw_text
    if is_thinking:
        if THINK_CLOSE in raw_text:
            reasoning, body = raw_text.split(THINK_CLOSE, 1)
            reasoning = reasoning.strip()
        else:
            # Model ran out of max_tokens while still thinking
            return raw_text.strip(), "", []
    clean, tool_calls = parse_tool_calls(body)
    return reasoning, clean, tool_calls


class StreamSplitter:
    """Incremental streaming splitter for reasoning_content (<think>...</think>) vs content & DSML tool calls."""

    def __init__(self, is_thinking=True):
        self.in_think = bool(is_thinking)
        self.in_calls = False
        self.buf = ""
        self.calls_buf = ""
        self.parsed_calls = []

    def feed(self, chunk):
        """Yield (kind, text) pairs where kind is 'reasoning' or 'content'."""
        out = []
        self.buf += chunk
        open_tag = f"<{DSML} calls>"
        close_tag = f"</{DSML} calls>"
        while self.buf:
            if self.in_think:
                idx = self.buf.find(THINK_CLOSE)
                if idx >= 0:
                    if idx > 0:
                        out.append(("reasoning", self.buf[:idx]))
                    self.buf = self.buf[idx + len(THINK_CLOSE):]
                    self.in_think = False
                    continue
                # Hold back possible partial suffix of '</think>'
                keep = len(THINK_CLOSE) - 1
                if len(self.buf) > keep:
                    out.append(("reasoning", self.buf[:-keep]))
                    self.buf = self.buf[-keep:]
                break
            if self.in_calls:
                self.calls_buf += self.buf
                self.buf = ""
                cidx = self.calls_buf.find(close_tag)
                if cidx >= 0:
                    end = cidx + len(close_tag)
                    block = self.calls_buf[:end]
                    rem = self.calls_buf[end:]
                    self.calls_buf = ""
                    self.in_calls = False
                    _, tcs = parse_tool_calls(block)
                    self.parsed_calls.extend(tcs)
                    self.buf = rem
                    continue
                break
            idx = self.buf.find(open_tag)
            if idx >= 0:
                if idx > 0:
                    out.append(("content", self.buf[:idx]))
                self.buf = self.buf[idx:]
                self.in_calls = True
                continue
            keep = len(open_tag) - 1
            if len(self.buf) > keep:
                out.append(("content", self.buf[:-keep]))
                self.buf = self.buf[-keep:]
            break
        return out

    def flush(self):
        out = []
        if self.buf:
            out.append(("reasoning" if self.in_think else "content", self.buf))
            self.buf = ""
        tool_calls = list(self.parsed_calls)
        self.parsed_calls.clear()
        if self.calls_buf:
            clean, tcs = parse_tool_calls(self.calls_buf)
            tool_calls.extend(tcs)
            if clean:
                out.append(("content", clean))
            self.calls_buf = ""
            self.in_calls = False
        return out, tool_calls
