#!/usr/bin/env python3
"""Minimalist, 100% Model-Agnostic OpenAI-compatible HTTP/SSE server for Athena.

Powered by `athena_serve.ContinuousScheduler` + `RadixPrefixCache`:
  - Serves up to `max_batch` (default 6) simultaneous conversations via true continuous batching!
  - Automatically switches B == 1 -> speculative decoding (e.g. DSpark 35-41 tok/s) and B >= 2 -> batched GPU decode!
  - Shares KV prefixes (system prompts, tool schemas, multi-turn history) across 32+ cached conversations!
  - Zero model-specific imports: any model under models/<name>/ implementing `create_serve_adapter()` works automatically!
"""
import argparse, importlib.util, json, math, os, signal, sys, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY_BYTES = 32 << 20  # 32 MiB request body cap

ROOT = os.path.dirname(os.path.realpath(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
sys.path.insert(0, ROOT)
from athena_dist import Link, PeerProcess, detect_second_cable, CMD_QUIT, DEFAULT_PEER, DEFAULT_PORT, DEFAULT_TRANSPORT
from athena_serve import ContinuousScheduler, ConversationRequest


class _AthenaHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 256


def load_model_module(name):
    path = os.path.join(MODELS_DIR, name, "model.py")
    if not os.path.isfile(path):
        sys.exit(f"unknown model: {name}")
    spec = importlib.util.spec_from_file_location(f"athena_model_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_model_class(mod):
    """Discover the model class inside models/<name>/model.py cleanly without hardcoding model names."""
    for attr in dir(mod):
        obj = getattr(mod, attr)
        if isinstance(obj, type) and hasattr(obj, "create_serve_adapter"):
            return obj
    sys.exit("model.py does not expose a class with create_serve_adapter()")


def serve(model_name, host="127.0.0.1", port=8080, weights=None,
          two_machines=False, peer=DEFAULT_PEER, peer2=None, dist_port=DEFAULT_PORT,
          transport=DEFAULT_TRANSPORT, dspark=False, lookup=True, lookup_max_k=None, preload_gb=0.0,
          cache_gb=None, max_seq=1048576, max_batch=64, max_sessions=128):
    mod = load_model_module(model_name)
    ModelCls = _find_model_class(mod)
    weights_dir = weights or mod.DEFAULT_WEIGHTS
    gpu = mod.open_gpu(lock=True)
    peer_proc = None
    link = None
    scheduler = None
    srv = None
    try:
        if two_machines:
            if transport in ("usb4", "tbstream"):
                p2 = None
            elif peer2 is not None:
                p2 = peer2
            elif peer == DEFAULT_PEER:
                p2 = detect_second_cable()
            else:
                p2 = None
            fargs = ["--rank", "1", "--port", str(dist_port), "--preload-gb", str(preload_gb),
                     "--weights", weights_dir, "--transport", transport]
            if cache_gb is not None:
                fargs += ["--cache-gb", str(cache_gb)]
            if not lookup:
                fargs.append("--no-lookup")
            if lookup_max_k is not None:
                fargs += ["--lookup-max-k", str(lookup_max_k)]
            if p2:
                fargs.append("--dual")
            peer_proc = PeerProcess(peer, ROOT, f"models/{model_name}/model.py", fargs, port=dist_port)
            peer_proc.__enter__()
            link = Link.connect(peer, port=dist_port, peer2=p2, spin=True, transport=transport, timeout=900.0)

        model = ModelCls(weights_dir, gpu, link=link, max_seq=max_seq, cache_gb=cache_gb, preload_gb=preload_gb, load_weights=True)
        model.lookup_enabled = lookup
        model.lookup_max_k = lookup_max_k
        adapter = model.create_serve_adapter(max_batch=max_batch, dspark=dspark)
        scheduler = ContinuousScheduler(adapter, max_batch=max_batch, max_cached_sessions=max_sessions, use_speculative=dspark)

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 60.0

            def _json(self, code, payload, close=False):
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                if close:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    self.close_connection = True

            def _sse_begin(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

            def _sse_send(self, payload):
                line = (f"data: {json.dumps(payload, ensure_ascii=False)}\n\n").encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

            def do_OPTIONS(self):
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    st = scheduler.stats()
                    ok = st.get("scheduler_alive", True)
                    spec = {}
                    sp = getattr(model, "_spec_pilot", None)
                    if sp is not None:
                        spec.update(t_step=sp.t_step, t_draft=sp.t_draft, t_ver=sp.t_ver)
                    spec["kstats"] = getattr(model, "_spec_kstats", None)
                    self._json(200 if ok else 503, {
                        "status": "ok" if ok else "unhealthy", "model": model_name, "world": model.world,
                        "transport": transport if two_machines else "local",
                        "dspark": bool(dspark), "max_seq": model.max_seq,
                        "kernels": len(gpu.kt), **st,
                        "expert_cache": {
                            "hits": getattr(model, "exp_hits", 0),
                            "misses": getattr(model, "exp_misses", 0),
                            "size": len(getattr(model, "exp_cache", {})),
                            "max": getattr(model, "max_cached_experts", 0),
                            "unique_reads": len(getattr(model, "_read_unique", ())),
                            "rereads": getattr(model, "_rereads", 0),
                            "pf_keys": len(getattr(model, "_pf_keys", ())),
                            "pf_rereads": getattr(model, "_pf_rereads", 0),
                            "pf_hits": getattr(model, "_pf_hits", 0),
                            "pf_lens_submits": getattr(model, "pf_lens_submits", 0),
                            "pf_lens_used": getattr(model, "pf_lens_used", 0),
                            "pf_lens_reaped": getattr(model, "pf_lens_reaped", 0),
                            "fast_cold_skipped": getattr(model, "fast_cold_skipped", 0),
                            "fast_cold_bg_submits": getattr(model, "fast_cold_bg_submits", 0),
                        },
                        "spec": spec,
                    })
                elif path == "/v1/models":
                    self._json(200, {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "athena"}]})
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self):
                path = self.path.split("?", 1)[0]
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    self._json(501, {"error": {"message": "Transfer-Encoding: chunked is not supported", "type": "invalid_request_error"}}, close=True)
                    return
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    if n < 0:
                        raise ValueError("negative Content-Length")
                except Exception as e:
                    self._json(400, {"error": {"message": f"invalid Content-Length: {e}", "type": "invalid_request_error"}}, close=True)
                    return
                if n > MAX_BODY_BYTES:
                    self._json(413, {"error": {"message": f"request body exceeds {MAX_BODY_BYTES} bytes", "type": "invalid_request_error"}}, close=True)
                    return
                try:
                    raw = self.rfile.read(n) if n > 0 else b""
                    if len(raw) < n:
                        self.close_connection = True
                        raise ValueError("incomplete request body")
                    req_body = json.loads(raw or b"{}")
                    if not isinstance(req_body, dict):
                        raise ValueError("JSON body must be an object")
                except Exception as e:
                    self._json(400, {"error": {"message": f"invalid JSON request: {e}", "type": "invalid_request_error"}}, close=True)
                    return

                if path == "/v1/reset":
                    scheduler.reset_cache()
                    self._json(200, {"status": "reset"})
                    return

                if path not in ("/v1/completions", "/v1/chat/completions"):
                    self._json(404, {"error": "not found"})
                    return

                is_chat = (path == "/v1/chat/completions")
                req_id = f"chatcmpl-{uuid.uuid4().hex}"
                created = int(time.time())
                is_thinking = False
                try:
                    if is_chat and "messages" in req_body:
                        ids, is_thinking = adapter.encode_chat(
                            req_body["messages"],
                            tools=req_body.get("tools"),
                            thinking_mode=req_body.get("thinking_mode"),
                            thinking=req_body.get("thinking"),
                            enable_thinking=req_body.get("enable_thinking"),
                            reasoning_effort=req_body.get("reasoning_effort", "high"),
                            drop_thinking=req_body.get("drop_thinking", True),
                        )
                    else:
                        prompt = req_body.get("prompt", "")
                        if not prompt and "messages" in req_body:
                            prompt = "\n".join(str(m.get("content", "")) for m in req_body["messages"])
                        ids = adapter.encode_text(prompt)
                    if not ids:
                        raise ValueError("prompt encoded to 0 tokens")
                    if len(ids) >= model.max_seq - 4:
                        raise ValueError(f"prompt length {len(ids)} exceeds max_seq {model.max_seq}")
                    raw_mt = req_body.get("max_tokens")
                    if raw_mt is None:
                        raw_mt = req_body.get("max_completion_tokens")
                    max_tokens = 512 if raw_mt is None else int(raw_mt)
                    if max_tokens < 0:
                        raise ValueError("max_tokens must be >= 0")
                    temp = 0.0 if req_body.get("temperature") is None else float(req_body["temperature"])
                    top_p = 0.95 if req_body.get("top_p") is None else float(req_body["top_p"])
                    top_k = 40 if req_body.get("top_k") is None else int(req_body["top_k"])
                    pres_pen = 0.0 if req_body.get("presence_penalty") is None else float(req_body["presence_penalty"])
                    if not (math.isfinite(temp) and temp >= 0.0):
                        raise ValueError("temperature must be a finite number >= 0")
                    if not (math.isfinite(top_p) and 0.0 < top_p <= 1.0):
                        raise ValueError("top_p must be in (0, 1]")
                    if top_k < 0:
                        raise ValueError("top_k must be >= 0")
                    if not math.isfinite(pres_pen):
                        raise ValueError("presence_penalty must be finite")
                    creq = ConversationRequest(
                        req_id=req_id, token_ids=ids,
                        max_tokens=max_tokens,
                        temperature=temp,
                        top_p=top_p,
                        top_k=top_k,
                        presence_penalty=pres_pen,
                        stop=req_body.get("stop"),
                        seed=req_body.get("seed"),
                        is_thinking=is_thinking,
                    )
                except Exception as e:
                    self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                    return

                out_q = scheduler.submit(creq)
                stream = bool(req_body.get("stream", False))

                if not stream:
                    raw_parts = []
                    done_ev = {}
                    while True:
                        ev = out_q.get()
                        if ev["type"] == "token":
                            raw_parts.append(ev["text"])
                        elif ev["type"] == "error":
                            self._json(500, {"error": {"message": ev["error"]}})
                            return
                        elif ev["type"] == "done":
                            done_ev = ev
                            break
                    raw_text = "".join(raw_parts)
                    usage = {
                        "prompt_tokens": done_ev.get("prompt_tokens", len(ids)),
                        "completion_tokens": done_ev.get("completion_tokens", 0),
                        "total_tokens": done_ev.get("prompt_tokens", len(ids)) + done_ev.get("completion_tokens", 0),
                        "prompt_tokens_details": {"cached_tokens": done_ev.get("cached_tokens", 0)},
                    }
                    if is_chat:
                        reasoning, content, tool_calls = adapter.parse_output(raw_text, is_thinking=is_thinking)
                        msg = {"role": "assistant", "content": content}
                        if reasoning: msg["reasoning_content"] = reasoning
                        if tool_calls: msg["tool_calls"] = tool_calls
                        finish = "tool_calls" if tool_calls else done_ev.get("finish_reason", "stop")
                        self._json(200, {
                            "id": req_id, "object": "chat.completion", "created": created, "model": model_name,
                            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                            "usage": usage,
                            "timings": {
                                "prefill_ms": round(done_ev.get("prefill_ms", 0.0), 1),
                                "decode_ms": round(done_ev.get("decode_ms", 0.0), 1),
                                "tok_per_sec": round(done_ev.get("tok_per_sec", 0.0), 2),
                            },
                        })
                    else:
                        self._json(200, {
                            "id": req_id, "object": "text_completion", "created": created, "model": model_name,
                            "choices": [{"index": 0, "text": raw_text, "finish_reason": done_ev.get("finish_reason", "stop")}],
                            "usage": usage,
                        })
                else:
                    splitter = adapter.make_stream_splitter(is_thinking=is_thinking) if is_chat else None
                    done_ev = {}
                    err_msg = None
                    sent_role = False
                    try:
                        self._sse_begin()
                        while True:
                            ev = out_q.get()
                            if ev["type"] == "token":
                                if is_chat and splitter is not None:
                                    for kind, txt in splitter.feed(ev["text"]):
                                        delta = {"role": "assistant"} if not sent_role else {}
                                        sent_role = True
                                        delta["reasoning_content" if kind == "reasoning" else "content"] = txt
                                        self._sse_send({
                                            "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                        })
                                else:
                                    self._sse_send({
                                        "id": req_id, "object": "text_completion", "created": created, "model": model_name,
                                        "choices": [{"index": 0, "text": ev["text"], "finish_reason": None}],
                                    })
                            elif ev["type"] == "error":
                                err_msg = ev["error"]
                                break
                            elif ev["type"] == "done":
                                done_ev = ev
                                break
                        if err_msg is not None:
                            self._sse_send({"error": {"message": err_msg, "type": "server_error"}})
                        else:
                            finish = done_ev.get("finish_reason", "stop")
                            if is_chat and splitter is not None:
                                tail, tool_calls = splitter.flush()
                                for kind, txt in tail:
                                    delta = {"role": "assistant"} if not sent_role else {}
                                    sent_role = True
                                    delta["reasoning_content" if kind == "reasoning" else "content"] = txt
                                    self._sse_send({
                                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                    })
                                if tool_calls:
                                    finish = "tool_calls"
                                    for ti, tc in enumerate(tool_calls):
                                        delta = {"role": "assistant"} if not sent_role else {}
                                        sent_role = True
                                        delta["tool_calls"] = [{"index": ti, **tc}]
                                        self._sse_send({
                                            "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                        })
                                ptoks = done_ev.get("prompt_tokens", len(ids))
                                ctoks = done_ev.get("completion_tokens", 0)
                                self._sse_send({
                                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                                    "usage": {
                                        "prompt_tokens": ptoks,
                                        "completion_tokens": ctoks,
                                        "total_tokens": ptoks + ctoks,
                                        "prompt_tokens_details": {"cached_tokens": done_ev.get("cached_tokens", 0)},
                                    },
                                })
                            else:
                                self._sse_send({
                                    "id": req_id, "object": "text_completion", "created": created, "model": model_name,
                                    "choices": [{"index": 0, "text": "", "finish_reason": finish}],
                                })
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        creq.cancelled = True

            def log_message(self, fmt, *args):
                print(f"[serve] {self.address_string()} {fmt % args}", file=sys.stderr, flush=True)

        srv = _AthenaHTTPServer((host, port), Handler)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        print(
            f"athena serve: {model_name} ({model.world}x Strix Halo, max_batch={max_batch}, sessions={max_sessions}, dspark={dspark}) "
            f"on http://{host}:{port} ({len(gpu.kt)} asm kernels)",
            file=sys.stderr, flush=True,
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if srv is not None:
            srv.server_close()
        sched_stopped = True
        if scheduler is not None:
            sched_stopped = scheduler.close(timeout=30.0)
        if sched_stopped:
            if link is not None:
                try: link.send_cmd(CMD_QUIT)
                except Exception: pass
                link.close()
            if peer_proc is not None:
                peer_proc.__exit__(None, None, None)
            gpu.release()
        else:
            print("[serve] scheduler thread did not stop in time; skipping unsafe resource teardown", file=sys.stderr, flush=True)
            if peer_proc is not None:
                peer_proc.__exit__(None, None, None)


def main():
    ap = argparse.ArgumentParser(prog="athena serve")
    ap.add_argument("model")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--two-machines", action="store_true")
    ap.add_argument("--peer", default=DEFAULT_PEER)
    ap.add_argument("--peer2", default=None)
    ap.add_argument("--dist-port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--transport", choices=("tcp", "usb4", "tbstream"), default=DEFAULT_TRANSPORT,
                    help="bulk-data transport: 'tcp' (thunderbolt_net), 'usb4' (tbrelay), or 'tbstream' (direct /dev/tbstream)")
    ap.add_argument("--dspark", action="store_true")
    ap.add_argument("--no-lookup", dest="lookup", action="store_false",
                    help="disable the n-gram lookup drafter on top of DSpark")
    ap.add_argument("--lookup-max-k", type=int, default=None,
                    help="max lookup drafts per step")
    ap.set_defaults(lookup=True)
    ap.add_argument("--preload-gb", default="0", help="GiB of popular experts to preload per machine (or 'auto' for 60 GiB)")
    ap.add_argument("--cache-gb", type=float, default=None, help="max GiB of routed experts cached per machine (default: ATHENA_CACHE_GB or 64)")
    ap.add_argument("--max-seq", type=int, default=1048576)
    ap.add_argument("--max-batch", type=int, default=64, help="max simultaneous conversations in continuous batching")
    ap.add_argument("--max-sessions", type=int, default=128, help="max cached conversation prefixes in RadixPrefixCache")
    a = ap.parse_args()
    pgb = 60.0 if str(a.preload_gb).lower() == "auto" else float(a.preload_gb)
    serve(a.model, a.host, a.port, a.weights, a.two_machines, a.peer, a.peer2, a.dist_port,
          a.transport, a.dspark, a.lookup, a.lookup_max_k, pgb, a.cache_gb, a.max_seq, a.max_batch, a.max_sessions)


if __name__ == "__main__":
    main()
