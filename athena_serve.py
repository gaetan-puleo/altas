"""Model-agnostic Multi-Conversation Serving Engine for Athena (100% pure Python, zero deps).

Reusable across ANY model under models/<name>/:
  1. RadixPrefixCache    : LRU prefix-matched KV snapshot pool (shares system+tools prompts & multi-turn KV across 32+ conversations).
  2. ContinuousScheduler : Iteration-level continuous batching engine:
       - B = 1 active conversation  -> automatically runs speculative decoding (DSpark / MTP / DFlash) when eligible!
       - B = 2..max_batch concurrent -> runs ALL B conversations simultaneously in ONE shared-weight GPU step!
       - Immediate slot admission & retirement on every step (0 queueing, per-request SSE streaming & sampling).

Model Adapter contract (implement on any future model to inherit the entire engine for free):
  - max_batch: int, max_seq: int, stop_token_ids: set[int]
  - encode_chat(messages, **kwargs) -> (token_ids: list[int], is_thinking: bool)
  - encode_text(text) -> list[int]
  - decode_tokens(ids) -> str
  - parse_output(raw_text, is_thinking) -> (reasoning, content, tool_calls)
  - make_stream_splitter(is_thinking) -> StreamSplitter
  - alloc_slot(slot_id) -> slot
  - snapshot_slot(slot_id) -> opaque_snap
  - restore_slot(slot_id, snap) -> None
  - clear_slot(slot_id) -> None
  - prefill_slot(slot_id, token_ids, cached_len, params) -> (first_tok, turn_snap_or_None)
  - step_speculative(slot_id, req) -> list[int]   (optional, used when B == 1 & greedy)
  - step_batch(slot_ids, tokens, reqs) -> list[int]
"""
import collections, os, queue, sys, threading, time


class RadixPrefixCache:
    """Model-agnostic LRU prefix cache mapping exact token prefixes -> opaque KV snapshots.

    Handles:
      - Multi-turn exact append hits (Turn 2 matches Turn 1's full prompt+reply)
      - System + tools prefix sharing across different users/conversations
      - Turn-boundary snapshots (e.g. drop_thinking=True stripping previous turn's <think>...</think>)
    """

    def __init__(self, max_entries=32, on_evict=None):
        if int(max_entries) < 0:
            raise ValueError(f"max_entries must be >= 0 (got {max_entries})")
        self.max_entries = int(max_entries)
        self._entries = collections.OrderedDict()  # tuple(tokens) -> snap
        self._on_evict = on_evict
        self.hits = 0
        self.misses = 0

    def put(self, tokens, snap):
        if not tokens or snap is None or self.max_entries <= 0:
            return
        key = tuple(tokens)
        old = self._entries.get(key)
        if old is not None and old is not snap and self._on_evict is not None:
            self._on_evict(old)
        self._entries[key] = snap
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            _, evicted = self._entries.popitem(last=False)
            if self._on_evict is not None:
                self._on_evict(evicted)

    def snapshot_keys(self):
        return list(self._entries.keys())

    @staticmethod
    def _match_len_keys(tokens, keys):
        n = len(tokens)
        best_len = 0
        for key in keys:
            klen = len(key)
            if best_len < klen < n:
                if tokens[klen - 1] == key[-1] and tokens[0] == key[0]:
                    if tuple(tokens[:klen]) == key:
                        best_len = klen
        return best_len

    def peek_match_len(self, tokens):
        """Read-only longest prefix match length (does not mutate LRU order or hit/miss stats)."""
        return self._match_len_keys(tokens, self._entries.keys())

    def match_longest(self, tokens):
        """Return (snap, matched_len) for the longest cached prefix strictly shorter than `tokens`."""
        n = len(tokens)
        best_key = None
        best_len = 0
        for key in self._entries:
            klen = len(key)
            if best_len < klen < n:
                # Quick boundary check before full slice comparison
                if tokens[klen - 1] == key[-1] and tokens[0] == key[0]:
                    if tuple(tokens[:klen]) == key:
                        best_key = key
                        best_len = klen
        if best_key is not None:
            self._entries.move_to_end(best_key)
            self.hits += 1
            return self._entries[best_key], best_len
        self.misses += 1
        return None, 0

    def clear(self):
        if self._on_evict is not None:
            for snap in self._entries.values():
                self._on_evict(snap)
        self._entries.clear()

    def __len__(self):
        return len(self._entries)


class ConversationRequest:
    """One active or waiting generation request (chat or completion, sync or streaming)."""

    def __init__(self, req_id, token_ids, max_tokens=256, temperature=0.0, top_p=0.95, top_k=40,
                 presence_penalty=0.0, stop=None, seed=None, is_thinking=False):
        self.req_id = req_id
        self.prompt_ids = list(token_ids)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.presence_penalty = float(presence_penalty)
        if stop is None:
            self.stop_strs = []
        elif isinstance(stop, str):
            self.stop_strs = [stop]
        elif isinstance(stop, (list, tuple)) and all(isinstance(s, str) for s in stop):
            self.stop_strs = list(stop)
        else:
            raise ValueError("stop must be a string or list of strings")
        self.seed = seed
        self.is_thinking = bool(is_thinking)

        self.out_q = queue.Queue()
        self.slot_id = None
        self.next_tok = None
        self.gen_ids = []
        self.seen_set = set()
        self.decoded_prev = ""
        self._dec_prefix = ""
        self._dec_tok_idx = 0
        self.emitted_len = 0
        self.finish_reason = "length"
        self.cached_tokens = 0
        self.prefill_ms = 0.0
        self.t_decode0 = 0.0
        self.t_submit = time.monotonic()
        self.bypasses = 0
        self.done = False
        self.cancelled = False


class ContinuousScheduler:
    """Model-agnostic iteration-level continuous batching scheduler (B = 1..max_batch)."""

    def __init__(self, adapter, max_batch=6, max_cached_sessions=32, use_speculative=True):
        self.adapter = adapter
        self.max_batch = min(int(max_batch), int(getattr(adapter, "max_batch", 6)))
        if self.max_batch < 1:
            raise ValueError(f"max_batch must be >= 1 (got {self.max_batch})")
        self.use_speculative = bool(use_speculative)
        self.prefix_cache = RadixPrefixCache(
            max_entries=max_cached_sessions,
            on_evict=getattr(adapter, "free_snapshot", None),
        )

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._waiting = collections.deque()
        self._active = []
        self._free_slots = list(range(self.max_batch))
        self._stop = False
        self._reset_cond = threading.Condition(self._lock)
        self._reset_req_gen = 0
        self._reset_done_gen = 0
        self._loop_alive = True

        # Pre-allocate GPU KV slots on the adapter (all ranks in lockstep!)
        for sid in range(self.max_batch):
            self.adapter.alloc_slot(sid)

        self._thread = threading.Thread(target=self._engine_loop, name="athena-scheduler", daemon=True)
        self._thread.start()

    def submit(self, req):
        with self._lock:
            if self._stop or not self._loop_alive:
                req.out_q.put({"type": "error", "error": "scheduler is not running"})
                return req.out_q
            self._waiting.append(req)
        self._wake.set()
        return req.out_q

    def reset_cache(self):
        with self._reset_cond:
            if self._stop or not self._loop_alive:
                return
            self._reset_req_gen += 1
            target = self._reset_req_gen
            self._wake.set()
            self._reset_cond.wait_for(lambda: self._reset_done_gen >= target or self._stop or not self._loop_alive, timeout=10.0)

    def stats(self):
        with self._lock:
            return {
                "scheduler_alive": bool(self._loop_alive and self._thread.is_alive()),
                "active_conversations": len(self._active),
                "waiting_conversations": len(self._waiting),
                "max_batch": self.max_batch,
                "cached_prefixes": len(self.prefix_cache),
                "prefix_hits": self.prefix_cache.hits,
                "prefix_misses": self.prefix_cache.misses,
            }

    def close(self, timeout=30.0):
        with self._reset_cond:
            self._stop = True
            self._reset_cond.notify_all()
        self._wake.set()
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    def _flush_pending(self, req):
        if len(req.decoded_prev) > req.emitted_len:
            req.out_q.put({"type": "token", "text": req.decoded_prev[req.emitted_len:]})
            req.emitted_len = len(req.decoded_prev)

    def _emit_token(self, req, tok):
        """Process one generated token for `req`, pushing UTF-8 & stop-string safe deltas to `req.out_q`."""
        if tok in self.adapter.stop_token_ids:
            self._flush_pending(req)
            req.finish_reason = "stop"
            req.done = True
            return True
        if req.max_tokens <= 0:
            req.finish_reason = "length"
            req.done = True
            return True
        req.gen_ids.append(tok)
        req.seen_set.add(tok)
        tail = self.adapter.decode_tokens(req.gen_ids[req._dec_tok_idx:])
        full_dec = req._dec_prefix + tail
        if req.stop_strs:
            cut = -1
            for ss in req.stop_strs:
                if ss:
                    start = max(0, len(req._dec_prefix) - len(ss) + 1)
                    pos = full_dec.find(ss, start)
                    if pos >= 0 and (cut < 0 or pos < cut):
                        cut = pos
            if cut >= 0:
                if cut > req.emitted_len:
                    req.out_q.put({"type": "token", "text": full_dec[req.emitted_len:cut]})
                req.emitted_len = cut
                req.decoded_prev = full_dec[:cut]
                req.finish_reason = "stop"
                req.done = True
                return True
        req.decoded_prev = full_dec
        if not tail.endswith("\ufffd"):
            req._dec_prefix = full_dec
            req._dec_tok_idx = len(req.gen_ids)
        # Hold back incomplete UTF-8 replacement chars and possible partial stop-string suffixes.
        safe_end = len(full_dec)
        while safe_end > req.emitted_len and full_dec[safe_end - 1] == "\ufffd":
            safe_end -= 1
        if req.stop_strs:
            hold = max((len(s) for s in req.stop_strs if s), default=0) - 1
            if hold > 0:
                safe_end = max(req.emitted_len, safe_end - hold)
        if safe_end > req.emitted_len:
            req.out_q.put({"type": "token", "text": full_dec[req.emitted_len:safe_end]})
            req.emitted_len = safe_end
        max_seq = int(getattr(self.adapter, "max_seq", 1048576))
        if len(req.gen_ids) >= req.max_tokens or len(req.prompt_ids) + len(req.gen_ids) >= max_seq - 2:
            self._flush_pending(req)
            req.finish_reason = "length"
            req.done = True
            return True
        return False

    def _retire(self, req, errored=False):
        """Save completed conversation KV state into RadixPrefixCache, emit final stats, and release its GPU slot."""
        cleanup = getattr(self.adapter, "cleanup_request", None)
        if cleanup is not None:
            cleanup(req.req_id)
        if errored:
            try:
                self.adapter.clear_slot(req.slot_id)
            except Exception:
                pass
            self._free_slots.append(req.slot_id)
            return
        self._flush_pending(req)
        t_dc = max(time.perf_counter() - req.t_decode0, 1e-6)
        n_gen = len(req.gen_ids)
        # Save final KV state into RadixPrefixCache for instant next-turn continuation (skip if cancelled mid-way)!
        if not req.cancelled:
            try:
                snap, full_toks = self.adapter.snapshot_slot(req.slot_id)
                if snap is not None and full_toks:
                    with self._lock:
                        self.prefix_cache.put(full_toks, snap)
            except Exception as e:
                print(f"[scheduler] snapshot warn: {e}", file=sys.stderr, flush=True)
        self._free_slots.append(req.slot_id)
        m_obj = getattr(self.adapter, "m", None)
        dh = (getattr(m_obj, "exp_hits", 0) - getattr(req, "_h0", 0)) if m_obj is not None else 0
        dm = (getattr(m_obj, "exp_misses", 0) - getattr(req, "_m0", 0)) if m_obj is not None else 0
        print(
            f"[serve] done pp={len(req.prompt_ids)} (cached={req.cached_tokens}, pf={req.prefill_ms:.0f}ms) "
            f"tg={n_gen} ({n_gen / t_dc:.2f} tok/s) spec={getattr(req, '_spec_used', False)} "
            f"temp={req.temperature} stop={len(req.stop_strs)} cache={dh}h/{dm}m",
            file=sys.stderr, flush=True,
        )
        req.out_q.put({
            "type": "done",
            "finish_reason": req.finish_reason,
            "prompt_tokens": len(req.prompt_ids),
            "cached_tokens": req.cached_tokens,
            "completion_tokens": n_gen,
            "prefill_ms": req.prefill_ms,
            "decode_ms": t_dc * 1e3,
            "tok_per_sec": n_gen / t_dc,
        })

    @staticmethod
    def _is_fatal_dist_err(e):
        return isinstance(e, (BrokenPipeError, ConnectionResetError, EOFError)) or "athena_dist:" in str(e)

    def _admit_waiting(self):
        """Admit waiting requests into free GPU KV slots (prefix-cache aware + prompt-packed multi-request prefill!)."""
        staged = []  # [(req, sid, matched_len)]
        while self._free_slots:
            with self._lock:
                if not self._waiting:
                    break
                wait_snap = list(self._waiting)
                keys_snap = self.prefix_cache.snapshot_keys() if len(wait_snap) > 1 else []
            # Pick outside _lock so large prefix comparisons don't stall submit() or /health.
            pick_req = wait_snap[0]
            if len(wait_snap) > 1 and keys_snap and wait_snap[0].bypasses < 4:
                best_m = -1
                for wreq in wait_snap:
                    ml = RadixPrefixCache._match_len_keys(wreq.prompt_ids, keys_snap)
                    if ml > best_m:
                        best_m = ml; pick_req = wreq
            with self._lock:
                if not self._waiting:
                    break
                try:
                    self._waiting.remove(pick_req)
                    req = pick_req
                    if pick_req is not wait_snap[0]:
                        wait_snap[0].bypasses += 1
                except ValueError:
                    req = self._waiting.popleft()

            if req.cancelled:
                continue
            sid = self._free_slots.pop(0)
            req.slot_id = sid
            try:
                with self._lock:
                    snap, matched_len = self.prefix_cache.match_longest(req.prompt_ids)
                if snap is not None and matched_len > 0:
                    self.adapter.restore_slot(sid, snap)
                else:
                    self.adapter.clear_slot(sid)
                    matched_len = 0
                staged.append((req, sid, matched_len))
            except Exception as e:
                cleanup = getattr(self.adapter, "cleanup_request", None)
                if cleanup is not None:
                    cleanup(req.req_id)
                self._free_slots.append(sid)
                req.out_q.put({"type": "error", "error": str(e)})
                if self._is_fatal_dist_err(e):
                    self._stop = True
                    break

        if not staged:
            return

        def _finish_admit(req, first_tok, matched_len, pf_ms, turn_snap=None):
            req.prefill_ms = pf_ms
            req.cached_tokens = matched_len
            req.next_tok = first_tok
            req.t_decode0 = time.perf_counter()
            m_obj = getattr(self.adapter, "m", None)
            req._h0 = getattr(m_obj, "exp_hits", 0) if m_obj is not None else 0
            req._m0 = getattr(m_obj, "exp_misses", 0) if m_obj is not None else 0
            req._spec_used = False
            if turn_snap is not None:
                with self._lock:
                    self.prefix_cache.put(turn_snap[0], turn_snap[1])
            req.out_q.put({
                "type": "meta", "prompt_tokens": len(req.prompt_ids),
                "cached_tokens": matched_len, "prefill_ms": req.prefill_ms,
            })
            if req.max_tokens <= 0:
                req.finish_reason = "length"
                req.done = True
                self._retire(req)
            else:
                with self._lock:
                    self._active.append(req)

        # 1) Multi-Slot Packed CED + Request-Boundary SP-Encoder WMMA Prefill for >= 2 fresh prompts!
        # Packs up to 2048 total tokens per mega-batch (e.g. C4x512, C8x256, C16x128, C32x64) -> 100% bit-exact!
        can_ced_pack = hasattr(self.adapter, "prefill_slots_ced_pack") and len(staged) >= 2 and os.environ.get("ATHENA_CED_PACK", "1") != "0"
        ced_elig = []
        rest_staged = []
        for req, sid, ml in staged:
            L_p = len(req.prompt_ids)
            if can_ced_pack and ml == 0 and 2 <= L_p <= 1536 and req.presence_penalty == 0.0:
                ced_elig.append((req, sid, ml))
            else:
                rest_staged.append((req, sid, ml))
        if len(ced_elig) < 2:
            rest_staged.extend(ced_elig)
            ced_elig = []

        # Dispatch CED-SP packed mega-batches of sum(len) <= 2176 (so 4x515=2060 packs into 1 balanced 2:2 pass!)
        ced_cap = min(2304, max(256, int(os.environ.get("ATHENA_CED_PACK_MAX", "2176"))))
        while len(ced_elig) >= 2:
            mb = []; mb_toks = 0
            rem_next = []
            for ent in ced_elig:
                L_p = len(ent[0].prompt_ids)
                if len(mb) < 64 and mb_toks + L_p <= ced_cap:
                    mb.append(ent); mb_toks += L_p
                else:
                    rem_next.append(ent)
            if len(mb) < 2:
                rest_staged.extend(mb); rest_staged.extend(rem_next)
                break
            ced_elig = rem_next
            try:
                t0 = time.perf_counter()
                items_c = [(sid, req.prompt_ids, req) for req, sid, _ml in mb]
                first_toks = self.adapter.prefill_slots_ced_pack(items_c)
                pf_ms = (time.perf_counter() - t0) * 1e3
                for (req, sid, ml), ftok in zip(mb, first_toks):
                    _finish_admit(req, ftok, ml, pf_ms, turn_snap=None)
            except Exception as e:
                import traceback; traceback.print_exc()
                for req, sid, _ml in mb:
                    cleanup = getattr(self.adapter, "cleanup_request", None)
                    if cleanup is not None:
                        cleanup(req.req_id)
                    self._free_slots.append(sid)
                    req.out_q.put({"type": "error", "error": str(e)})
                if self._is_fatal_dist_err(e):
                    self._stop = True
                    return
                rest_staged.extend(ced_elig)
                ced_elig = []
                break
        if ced_elig:
            rest_staged.extend(ced_elig)

        # 2) Chunk-packed batched prefill for remaining >= 2 prefix-cached short requests (<= 128 rem tokens)
        can_pack = hasattr(self.adapter, "prefill_slots_batch") and len(rest_staged) >= 2
        pack_elig = []
        single_list = []
        for req, sid, ml in rest_staged:
            rem_len = len(req.prompt_ids) - ml
            if can_pack and 2 <= rem_len <= 128 and req.presence_penalty == 0.0:
                pack_elig.append([req, sid, ml, ml, len(req.prompt_ids), time.perf_counter()])
            else:
                single_list.append((req, sid, ml))
        if len(pack_elig) < 2:
            single_list.extend((e[0], e[1], e[2]) for e in pack_elig)
            pack_elig = []

        # Stream pack_elig in full 64-token micro-batches (<= 32 tok/prompt when >=2 remain -> every pass packs 2+ prompts!)
        while pack_elig:
            chunk_idx = []
            items = []
            tok_sum = 0
            cap_per = 32 if len(pack_elig) >= 2 else 64
            for ei, ent in enumerate(pack_elig):
                if tok_sum >= 64:
                    break
                r, s, ml, cur_p, end_p, _t0 = ent
                rem = end_p - cur_p
                take = min(rem, 64 - tok_sum, cap_per)
                if take <= 0:
                    continue
                is_fin = (cur_p + take == end_p)
                items.append((s, r.prompt_ids[cur_p:cur_p + take], cur_p, is_fin, r))
                chunk_idx.append((ei, take, is_fin))
                tok_sum += take
            if tok_sum < 2:
                # 1-token tail left over -> finish via single_list
                for ent in pack_elig:
                    single_list.append((ent[0], ent[1], ent[3]))
                break
            try:
                fin_map = self.adapter.prefill_slots_batch(items)
                now_t = time.perf_counter()
                done_e = set()
                for ci, (ei, take, is_fin) in enumerate(chunk_idx):
                    ent = pack_elig[ei]
                    ent[3] += take
                    if is_fin:
                        done_e.add(ei)
                        pf_ms = (now_t - ent[5]) * 1e3
                        _finish_admit(ent[0], fin_map[ci], ent[2], pf_ms, turn_snap=None)
                if done_e:
                    pack_elig = [ent for ei, ent in enumerate(pack_elig) if ei not in done_e]
            except Exception as e:
                for ent in pack_elig:
                    cleanup = getattr(self.adapter, "cleanup_request", None)
                    if cleanup is not None:
                        cleanup(ent[0].req_id)
                    self._free_slots.append(ent[1])
                    ent[0].out_q.put({"type": "error", "error": str(e)})
                if self._is_fatal_dist_err(e):
                    self._stop = True
                    return
                break

        for req, sid, matched_len in single_list:
            try:
                t0 = time.perf_counter()
                first_tok, turn_snap = self.adapter.prefill_slot(sid, req.prompt_ids, matched_len, req)
                pf_ms = (time.perf_counter() - t0) * 1e3
                _finish_admit(req, first_tok, matched_len, pf_ms, turn_snap=turn_snap)
            except Exception as e:
                import traceback; traceback.print_exc()
                cleanup = getattr(self.adapter, "cleanup_request", None)
                if cleanup is not None:
                    cleanup(req.req_id)
                self._free_slots.append(sid)
                req.out_q.put({"type": "error", "error": str(e)})
                if self._is_fatal_dist_err(e):
                    self._stop = True
                    break

    def _engine_loop(self):
        try:
            while not self._stop:
                with self._reset_cond:
                    need_reset = self._reset_req_gen > self._reset_done_gen
                    target_gen = self._reset_req_gen
                    if need_reset:
                        self.prefix_cache.clear()
                if need_reset:
                    for sid in list(self._free_slots):
                        try:
                            self.adapter.clear_slot(sid)
                        except Exception as e:
                            print(f"[scheduler] clear_slot warn: {e}", file=sys.stderr, flush=True)
                    with self._reset_cond:
                        self._reset_done_gen = target_gen
                        self._reset_cond.notify_all()

                self._admit_waiting()
                # Retire any cancelled active requests before spending GPU compute
                if any(r.cancelled for r in self._active):
                    kept = []
                    for r in self._active:
                        if r.cancelled:
                            self._retire(r)
                        else:
                            kept.append(r)
                    with self._lock:
                        self._active = kept
                if not self._active:
                    self._wake.wait(timeout=0.05)
                    self._wake.clear()
                    continue

                max_seq = int(getattr(self.adapter, "max_seq", 1048576))
                max_step_toks = int(getattr(self.adapter, "max_spec_tokens", 7))

                # ---- B == 1: single active conversation -> speculative decoding (DSpark/MTP) if eligible! ----
                if len(self._active) == 1:
                    req = self._active[0]
                    can_spec = (
                        self.use_speculative
                        and hasattr(self.adapter, "step_speculative")
                        and not req.stop_strs
                        and (len(req.prompt_ids) + len(req.gen_ids)) < max_seq - max_step_toks - 2
                    )
                    errored = False
                    try:
                        if can_spec:
                            req._spec_used = True
                            emitted, nxt = self.adapter.step_speculative(req.slot_id, req)
                            for tk in emitted:
                                if self._emit_token(req, tk):
                                    break
                            req.next_tok = nxt
                        else:
                            tok = req.next_tok
                            stopped = self._emit_token(req, tok)
                            nxts = self.adapter.step_batch([req.slot_id], [tok], [req])
                            req.next_tok = nxts[0]
                            if stopped:
                                req.done = True
                    except Exception as e:
                        req.out_q.put({"type": "error", "error": str(e)})
                        req.done = True
                        errored = True
                        if self._is_fatal_dist_err(e):
                            self._stop = True

                    if req.done or req.cancelled:
                        with self._lock:
                            self._active.pop(0)
                        self._retire(req, errored=errored)
                    continue

                # ---- B >= 2: TRUE CONTINUOUS BATCHING (+ 1-Pass Batched DSpark for B = 2..32 greedy & T>0!) ----
                cur_batch = list(self._active)
                slot_ids = [r.slot_id for r in cur_batch]
                in_toks = [r.next_tok for r in cur_batch]
                all_greedy = all(r.temperature <= 0.0 for r in cur_batch)
                max_b_samp = int(os.environ.get("ATHENA_BATCH_SPEC_MAX_SAMP", "16"))
                max_b_spec = 64 if all_greedy else max_b_samp
                min_rem = min(r.max_tokens - len(r.gen_ids) for r in cur_batch)
                can_batch_spec = (
                    self.use_speculative
                    and 2 <= len(cur_batch) <= max_b_spec
                    and min_rem >= 2
                    and hasattr(self.adapter, "step_decode_dspark_batch")
                    and all(
                        r.presence_penalty == 0.0
                        and not r.stop_strs
                        and (len(r.prompt_ids) + len(r.gen_ids)) < max_seq - max_step_toks - 2
                        for r in cur_batch
                    )
                )
                req_errored = {}
                try:
                    acc_lists = None
                    if can_batch_spec:
                        nb = len(cur_batch)
                        if all_greedy:
                            dk_cur = 5 if nb <= 32 else (3 if nb <= 48 else 2)
                        else:
                            dk_cur = 3 if nb <= 8 else 2
                        dk_cur = min(dk_cur, min_rem - 1)
                        acc_lists = self.adapter.step_decode_dspark_batch(
                            slot_ids, in_toks, draft_k=dk_cur, reqs=(None if all_greedy else cur_batch)
                        )
                    if acc_lists is not None:
                        for r, t0_in, acc in zip(cur_batch, in_toks, acc_lists):
                            try:
                                for tk in [t0_in] + acc[:-1]:
                                    if self._emit_token(r, tk):
                                        break
                                r.next_tok = acc[-1]
                            except Exception as e:
                                req_errored[r.req_id] = True
                                r.out_q.put({"type": "error", "error": str(e)})
                                r.done = True
                    else:
                        for r, tk in zip(cur_batch, in_toks):
                            try:
                                self._emit_token(r, tk)
                            except Exception as e:
                                req_errored[r.req_id] = True
                                r.out_q.put({"type": "error", "error": str(e)})
                                r.done = True
                        next_toks = self.adapter.step_batch(slot_ids, in_toks, cur_batch)
                        for r, nt in zip(cur_batch, next_toks):
                            r.next_tok = nt
                except Exception as e:
                    for r in cur_batch:
                        if r.req_id not in req_errored:
                            req_errored[r.req_id] = True
                            r.out_q.put({"type": "error", "error": str(e)})
                            r.done = True
                    if self._is_fatal_dist_err(e):
                        self._stop = True

                # Immediately retire finished conversations on THIS step!
                still = []
                for r in cur_batch:
                    if r.done or r.cancelled:
                        self._retire(r, errored=req_errored.get(r.req_id, False))
                    else:
                        still.append(r)
                with self._lock:
                    self._active = still
        except Exception as e:
            print(f"[scheduler] fatal loop error: {e}", file=sys.stderr, flush=True)
        finally:
            with self._reset_cond:
                self._loop_alive = False
                pending = list(self._waiting) + list(self._active)
                self._waiting.clear()
                self._active.clear()
                self._reset_cond.notify_all()
            for r in pending:
                try:
                    r.out_q.put({"type": "error", "error": "server shutting down"})
                except Exception:
                    pass
