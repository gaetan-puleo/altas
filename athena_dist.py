#!/usr/bin/env python3
"""athena_dist — shared pure-Python distributed base for Athena (1- or 2-cable Thunderbolt / USB4STREAM).

Ports and improves all low-latency / high-throughput tricks for Strix Halo clusters:
  - SO_BUSY_POLL (50 us) + TCP_NODELAY + TCP_QUICKACK + 8 MiB socket buffers
  - Dual-cable Thunderbolt striping (thunderbolt0 + thunderbolt1): splits >= 16 KiB transfers across 2 cables
  - Dedicated control socket + parallel data sockets (no head-of-line blocking)
  - Selectable bulk-data transport (`transport="tcp"` default, or `transport="usb4"`):
      * tcp  : the historical thunderbolt_net path (1 or 2 cables, SO_BUSY_POLL + striping)
      * usb4 : raw USB4STREAM via the local `tbrelay` Unix relays (/tmp/tbrelay*.sock),
               one rail per physical Thunderbolt cable, while control stays on the TCP socket
  - Optional BF16 wire compression for allreduce_sum (2x fewer bytes on the wire)
  - Deterministic allreduce order (rank0 + rank1 identical on both machines)
  - Dynamic per-token expert load balancing + custom ownership tables
  - Safe SSH PeerProcess launcher with automatic repo sync, port readiness wait, and guaranteed cleanup
"""
import concurrent.futures, ctypes, os, shlex, socket, struct, subprocess, sys, threading, time
import numpy as np

_FAST_EXCHANGE = None
_FAST_TBSTREAM = None
try:
    _fast_so = os.path.join(os.path.dirname(os.path.realpath(__file__)), "build", "libathena_fast.so")
    if os.path.isfile(_fast_so) and os.environ.get("ATHENA_C_FAST", "1") != "0":
        _flib = ctypes.CDLL(_fast_so)
        _fx = _flib.c_exchange_raw
        _fx.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_double]
        _fx.restype = ctypes.c_int
        _FAST_EXCHANGE = _fx
        _ft = _flib.c_tbstream_exchange
        _ft.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_size_t, ctypes.c_size_t]
        _ft.restype = ctypes.c_int
        _FAST_TBSTREAM = _ft
except Exception:
    _FAST_EXCHANGE = None
    _FAST_TBSTREAM = None

DEFAULT_PORT = int(os.environ.get("ATHENA_DIST_PORT", "7741"))
DEFAULT_PEER = os.environ.get("ATHENA_PEER", "<ip>")
DEFAULT_PEER2 = os.environ.get("ATHENA_PEER2", "<ip>")

# ---- bulk-data transport selection -------------------------------------------------------
# "tcp"  : historical thunderbolt_net path (default, always available)
# "usb4" : raw USB4STREAM rails through the local tbrelay Unix relays (one per cable).
#          Control messages still use the TCP socket, so PeerProcess / readiness is unchanged.
DEFAULT_TRANSPORT = os.environ.get("ATHENA_TRANSPORT", "tcp")
USB4_SOCK0 = os.environ.get("ATHENA_USB4_SOCK0", "/tmp/tbrelay.sock")    # rail 0 (tbrelay channel 0)
USB4_SOCK1 = os.environ.get("ATHENA_USB4_SOCK1", "/tmp/tbrelay1.sock")   # rail 1 (optional 2nd cable)
USB4_RAILS = os.environ.get("ATHENA_USB4_RAILS")                        # "1" or "2"; auto when unset
TBSTREAM_DEV0 = os.environ.get("ATHENA_TBSTREAM0", "/dev/tbstream1")    # direct USB4STREAM rail 0 (cable 1)
TBSTREAM_DEV1 = os.environ.get("ATHENA_TBSTREAM1", "/dev/tbstream0")    # direct USB4STREAM rail 1 (cable 0)
TBSTREAM_STRIPE_MIN = int(os.environ.get("ATHENA_TBSTREAM_STRIPE_MIN", "256"))

SO_BUSY_POLL = 46          # Linux SOL_SOCKET option (cuts direct Thunderbolt RTT from ~240 us to ~40 us)
TCP_QUICKACK = 12          # Linux IPPROTO_TCP option
SPLIT_MIN_BYTES = 131072    # use threaded full-duplex above 128 KiB (safe under default Linux 208 KiB wmem_max)
STRIPE_MIN_BYTES = int(os.environ.get("ATHENA_STRIPE_MIN", "8192"))  # min payload to stripe across 2 cables

_HDR = struct.Struct("<III")  # (magic, tag, nbytes)
_MAGIC = 0x31345441           # "AT41"

CMD_PING  = 1
CMD_RESET = 2
CMD_STEP  = 3
CMD_READY = 98    # follower -> leader: USB4 data rails are connected (transport="usb4")
CMD_QUIT  = 99


def usb4_rails():
    """Number of USB4STREAM data rails to use (1 or 2), or 0 if the relays are not present."""
    forced = USB4_RAILS
    if forced in ("1", "2"):
        return int(forced)
    if not os.path.exists(USB4_SOCK0):
        return 0
    return 2 if os.path.exists(USB4_SOCK1) else 1


def usb4_available():
    return usb4_rails() > 0


def tbstream_rails():
    """Number of direct /dev/tbstream* character devices available (1 or 2, or 0)."""
    forced = USB4_RAILS
    if forced in ("1", "2"):
        return int(forced)
    if not os.path.exists(TBSTREAM_DEV0):
        return 0
    return 2 if os.path.exists(TBSTREAM_DEV1) else 1


class _RawCharFD:
    """Minimal socket-like adapter over a direct /dev/tbstream* character device FD."""
    family = -1

    def __init__(self, path):
        self._fd = os.open(path, os.O_RDWR)
        self._to = None

    def fileno(self):
        return self._fd

    def settimeout(self, t):
        self._to = t

    def gettimeout(self):
        return self._to

    def setsockopt(self, *args):
        pass

    def sendall(self, data):
        mv = memoryview(data).cast("B")
        n = len(mv); sent = 0
        while sent < n:
            r = os.write(self._fd, mv[sent:])
            if r <= 0:
                raise ConnectionError("athena_dist: tbstream write closed")
            sent += r

    def recv_into(self, mv, nbytes=0, flags=0):
        want = len(mv) if nbytes == 0 else min(len(mv), nbytes)
        b = os.read(self._fd, want)
        if not b:
            return 0
        mv[:len(b)] = b
        return len(b)

    def close(self):
        if self._fd >= 0:
            try: os.close(self._fd)
            except OSError: pass
            self._fd = -1


def _connect_unix(path, timeout):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(path)
    except OSError as e:
        s.close()
        raise ConnectionError(
            f"athena_dist: cannot connect to USB4 relay {path} ({e}); "
            f"start it with: sudo systemctl start ds41-relays"
        )
    return s


def _tune_sock(s, busy_poll_us=50):
    if s.family == socket.AF_INET:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            s.setsockopt(socket.IPPROTO_TCP, TCP_QUICKACK, 1)
        except OSError:
            pass
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            s.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
        except OSError:
            pass
    if busy_poll_us > 0:
        try:
            s.setsockopt(socket.SOL_SOCKET, SO_BUSY_POLL, busy_poll_us)
        except OSError:
            pass


def _recv_exact(sock, mv, spin=False, max_spin_sec=None):
    n = len(mv)
    got = 0
    if spin:
        to = sock.gettimeout()
        now0 = time.monotonic()
        deadline = (now0 + to) if (to is not None and to > 0) else None
        spin_until = (now0 + max_spin_sec) if (max_spin_sec is not None and max_spin_sec > 0) else None
        spins = 0
        while got < n:
            try:
                r = sock.recv_into(mv[got:], 0, socket.MSG_DONTWAIT)
            except BlockingIOError:
                spins += 1
                if (spins & 1023) == 0:
                    now = time.monotonic()
                    if deadline is not None and now >= deadline:
                        raise socket.timeout("athena_dist: timed out waiting for peer")
                    if spin_until is not None and now >= spin_until:
                        break
                continue
            if r == 0:
                raise ConnectionError("athena_dist: peer closed connection")
            got += r
            spins = 0
        if got == n:
            return
    while got < n:
        r = sock.recv_into(mv[got:])
        if r == 0:
            raise ConnectionError("athena_dist: peer closed connection")
        got += r


def _send_frame(sock, tag, mv):
    sock.sendall(_HDR.pack(_MAGIC, tag, len(mv)))
    if len(mv):
        sock.sendall(mv)


def _recv_frame(sock, expected_tag=None, out_mv=None, spin=False, exact=False, max_spin_sec=None):
    hdr = bytearray(_HDR.size)
    _recv_exact(sock, memoryview(hdr), spin=spin, max_spin_sec=max_spin_sec)
    magic, tag, n = _HDR.unpack(hdr)
    if magic != _MAGIC:
        raise RuntimeError(f"athena_dist: bad frame magic {magic:#x}")
    if expected_tag is not None and tag != expected_tag:
        raise RuntimeError(f"athena_dist: expected tag {expected_tag}, got {tag}")
    if out_mv is None:
        buf = bytearray(n)
        if n:
            _recv_exact(sock, memoryview(buf), spin=spin, max_spin_sec=max_spin_sec)
        return tag, buf
    if exact and len(out_mv) != n:
        raise ValueError(f"athena_dist: frame size mismatch (expected {len(out_mv)}, got {n})")
    if len(out_mv) < n:
        raise ValueError(f"athena_dist: buffer too small ({len(out_mv)} < {n})")
    if n:
        _recv_exact(sock, out_mv[:n], spin=spin, max_spin_sec=max_spin_sec)
    return tag, n


def detect_second_cable(peer2=DEFAULT_PEER2):
    """Return peer2 IP if a second Thunderbolt link (thunderbolt1) is up and reachable."""
    try:
        r = subprocess.run(["ping", "-c", "1", "-W", "1", "-q", peer2], capture_output=True, timeout=3)
        return peer2 if r.returncode == 0 else None
    except Exception:
        return None


_ROLE_MAGIC = b"ATHR"
_USB4_PING = b"ATHU"


class Link:
    """Model-agnostic 2-machine link (1 or 2 Thunderbolt cables, or Unix socket relays)."""

    def __init__(self, ctrl, data_socks, rank, world_size=2, timeout=30.0, spin=False, ctrl_timeout="same"):
        self.ctrl = ctrl
        self.data = list(data_socks)  # 1 socket (1 cable) or 2 sockets (2 cables)
        self.rank = rank
        self.world_size = world_size
        self.spin = spin
        self._scratch = bytearray()
        self._bf16_tx = bytearray()
        self._bf16_rx = bytearray()
        self._owners = None  # optional per-item ownership table
        self._pool = None    # lazy persistent 3-thread pool for large (>=256 KiB) full-duplex transfers
        if ctrl is not None:
            _tune_sock(ctrl)
            ctrl.settimeout(timeout if ctrl_timeout == "same" else ctrl_timeout)
        for s in self.data:
            if s is not ctrl:
                _tune_sock(s)
                s.settimeout(timeout)
        self._fd0 = self.data[0].fileno() if len(self.data) >= 1 else -1
        self._fd1 = self.data[1].fileno() if len(self.data) >= 2 else -1
        self._is_tbstream = bool(self.data and isinstance(self.data[0], _RawCharFD))
        self._data_timeout = float(timeout) if timeout is not None else 0.0

    @property
    def n_cables(self):
        return len(self.data)

    @classmethod
    def single(cls):
        return cls(None, [], rank=0, world_size=1)

    @classmethod
    def _usb4_data(cls, rails, timeout):
        """Attach to the local tbrelay relays: rail 0 (+ rail 1 when present)."""
        if rails <= 0:
            raise ConnectionError(
                f"athena_dist: USB4 transport requested but {USB4_SOCK0} is missing; "
                f"start the relays with: sudo systemctl start ds41-relays"
            )
        data = [_connect_unix(USB4_SOCK0, timeout)]
        if rails >= 2:
            try:
                data.append(_connect_unix(USB4_SOCK1, timeout))
            except Exception:
                data[0].close()
                raise
        return data

    @classmethod
    def _tbstream_data(cls, rails):
        """Open direct /dev/tbstream* character devices (zero tbrelay hops, ~5-27 us RTT!)."""
        if rails <= 0:
            raise ConnectionError(f"athena_dist: tbstream transport requested but {TBSTREAM_DEV0} is missing")
        data = [_RawCharFD(TBSTREAM_DEV0)]
        if rails >= 2:
            try:
                data.append(_RawCharFD(TBSTREAM_DEV1))
            except Exception:
                data[0].close()
                raise
        return data

    @classmethod
    def _usb4_rail_barrier(cls, data):
        """End-to-end 4-byte ping on every USB4 data rail after CMD_READY so relays are guaranteed bridged."""
        for idx, s in enumerate(data):
            s.sendall(_USB4_PING)
            rx = bytearray(len(_USB4_PING))
            _recv_exact(s, memoryview(rx), spin=False)
            if bytes(rx) != _USB4_PING:
                raise ConnectionError(f"athena_dist: USB4 rail {idx} handshake failed (got {bytes(rx)!r})")

    @classmethod
    def listen(cls, host="0.0.0.0", port=DEFAULT_PORT, dual=False, timeout=60.0, spin=False,
               transport=DEFAULT_TRANSPORT, ctrl_timeout=None):
        """Follower (rank 1): accept control (+ data over TCP, or attach USB4 rails)."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        ctrl = None
        data = []
        roles = {}
        try:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.settimeout(timeout)
            srv.bind((host, port))
            srv.listen(8)
            need = {0} if transport in ("usb4", "tbstream") else ({0, 1, 2} if dual else {0, 1})
            deadline = time.monotonic() + timeout
            while len(roles) < len(need):
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise socket.timeout("athena_dist: timed out waiting for peer connections")
                srv.settimeout(rem)
                conn, _ = srv.accept()
                conn.settimeout(min(5.0, rem))
                hdr = bytearray(5)
                try:
                    _recv_exact(conn, memoryview(hdr), spin=False)
                except Exception:
                    try: conn.close()
                    except OSError: pass
                    continue
                if bytes(hdr[:4]) != _ROLE_MAGIC or hdr[4] not in need or hdr[4] in roles:
                    try: conn.close()
                    except OSError: pass
                    continue
                roles[hdr[4]] = conn
            ctrl = roles[0]
            if transport in ("usb4", "tbstream"):
                data = cls._tbstream_data(tbstream_rails()) if transport == "tbstream" else cls._usb4_data(usb4_rails(), timeout)
                # 2-way CMD_READY handshake + end-to-end rail ping before any tensor traffic.
                ctrl.settimeout(timeout)
                _send_frame(ctrl, CMD_READY, memoryview(struct.pack("<B", len(data))))
                _, rbuf = _recv_frame(ctrl, expected_tag=CMD_READY, spin=False)
                peer_rails = rbuf[0] if len(rbuf) >= 1 else len(data)
                if peer_rails != len(data):
                    raise ConnectionError(
                        f"athena_dist: {transport} rail count mismatch (follower={len(data)}, leader={peer_rails})"
                    )
                cls._usb4_rail_barrier(data)
            else:
                data = [roles[1]] + ([roles[2]] if dual else [])
        except Exception:
            for s in list(roles.values()) + data:
                try: s.close()
                except OSError: pass
            raise
        finally:
            srv.close()
        return cls(ctrl, data, rank=1, world_size=2, timeout=timeout, spin=spin, ctrl_timeout=ctrl_timeout)

    @classmethod
    def connect(cls, peer=DEFAULT_PEER, port=DEFAULT_PORT, peer2=None, timeout=30.0, spin=False,
                transport=DEFAULT_TRANSPORT, ctrl_timeout="same"):
        """Leader (rank 0): connect control + data (TCP, or local USB4 rails)."""
        def _dial(ip, role):
            t0 = time.monotonic()
            last = None
            while time.monotonic() - t0 < timeout:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(3.0)
                try:
                    s.connect((ip, port))
                    s.sendall(_ROLE_MAGIC + bytes([role]))
                    return s
                except OSError as e:
                    s.close()
                    last = e
                    time.sleep(0.05)
            raise ConnectionError(f"athena_dist: cannot connect to {ip}:{port} ({last})")

        ctrl = _dial(peer, 0)
        data = []
        try:
            if transport in ("usb4", "tbstream"):
                data = cls._tbstream_data(tbstream_rails()) if transport == "tbstream" else cls._usb4_data(usb4_rails(), timeout)
                # 2-way CMD_READY handshake + end-to-end rail ping before any tensor traffic.
                ctrl.settimeout(timeout)
                _, rbuf = _recv_frame(ctrl, expected_tag=CMD_READY, spin=False)
                peer_rails = rbuf[0] if len(rbuf) >= 1 else len(data)
                _send_frame(ctrl, CMD_READY, memoryview(struct.pack("<B", len(data))))
                if peer_rails != len(data):
                    raise ConnectionError(
                        f"athena_dist: {transport} rail count mismatch (leader={len(data)}, follower={peer_rails})"
                    )
                cls._usb4_rail_barrier(data)
            else:
                d0 = _dial(peer, 1)
                data = [d0]
                if peer2:
                    data.append(_dial(peer2, 2))
        except Exception:
            for s in [ctrl] + data:
                try: s.close()
                except OSError: pass
            raise
        return cls(ctrl, data, rank=0, world_size=2, timeout=timeout, spin=spin, ctrl_timeout=ctrl_timeout)

    @classmethod
    def connect_unix(cls, path1, path2=None, rank=0, timeout=30.0, spin=False):
        """Connect through local USB4STREAM Unix relays (e.g. /tmp/tbrelay.sock + /tmp/tbrelay1.sock)."""
        def _u(p):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(timeout)
            s.connect(p)
            return s
        s1 = _u(path1)
        data = [s1]
        if path2:
            try:
                data.append(_u(path2))
            except Exception:
                s1.close()
                raise
        return cls(s1, data, rank=rank, world_size=2, timeout=timeout, spin=spin)

    def close(self):
        seen = set()
        for s in ([self.ctrl] if self.ctrl else []) + self.data:
            if id(s) not in seen:
                seen.add(id(s))
                try:
                    s.close()
                except OSError:
                    pass
        self.ctrl = None
        self.data.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    # ---- ownership & dynamic per-token load balancing ------------------------------------
    def set_owners(self, owners_table):
        """Optional array/dict mapping (layer, expert_id) or item_id -> rank."""
        self._owners = owners_table

    def owner(self, item_id, layer=None):
        if self.world_size == 1:
            return 0
        if self._owners is not None:
            return int(self._owners[layer, item_id] if layer is not None else self._owners[item_id])
        return item_id % self.world_size

    def assign_balanced(self, item_ids, layer=None):
        """Assign active items (e.g. top-6 experts) across ranks, balancing overflow evenly."""
        if self.world_size == 1:
            return [0] * len(item_ids)
        who = [self.owner(i, layer) for i in item_ids]
        cnt = [who.count(0), who.count(1)]
        cap = (len(item_ids) + 1) // 2
        for r in (0, 1):
            for idx in range(len(item_ids) - 1, -1, -1):
                if cnt[r] <= cap:
                    break
                if who[idx] == r:
                    who[idx] = 1 - r
                    cnt[r] -= 1
                    cnt[1 - r] += 1
        return who

    # ---- control channel -----------------------------------------------------------------
    def send_cmd(self, op, fmt="", *vals):
        if self.world_size == 1:
            return
        payload = struct.pack(fmt, *vals) if fmt else b""
        _send_frame(self.ctrl, op, memoryview(payload))

    def recv_cmd(self, fmt=""):
        # Spin briefly (2 ms) for sub-25us RTT on active steps, then block cleanly so idle servers use 0% CPU.
        op, buf = _recv_frame(self.ctrl, spin=self.spin, max_spin_sec=0.002)
        return (op, struct.unpack(fmt, buf)) if fmt else (op, buf)

    def _get_pool(self):
        if self._pool is None:
            self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=3)
        return self._pool

    # ---- raw full-duplex exchange (auto-striped across 2 cables when >= 8 KiB) -----------
    def exchange_raw(self, tx_mv, rx_mv):
        """Zero-header fixed-size full-duplex exchange.
        Uses direct /dev/tbstream* C fastpath (~5-27 us RTT, 128 KiB chunked) when transport='tbstream',
        GIL-free C socket fastpath when libathena_fast.so is built, or pure-Python fallback."""
        n = len(tx_mv)
        if len(rx_mv) != n:
            raise ValueError(f"athena_dist: exchange_raw size mismatch ({n} != {len(rx_mv)})")
        if self._is_tbstream:
            if _FAST_TBSTREAM is None:
                raise RuntimeError("athena_dist: tbstream transport requires build/libathena_fast.so")
            use2 = (self._fd1 >= 0 and n >= TBSTREAM_STRIPE_MIN)
            mid = ((n // 2) & ~63) if use2 else 0
            tx_a = np.frombuffer(tx_mv, dtype=np.uint8)
            rx_a = np.frombuffer(rx_mv, dtype=np.uint8)
            rc = _FAST_TBSTREAM(self._fd0, self._fd1 if use2 else -1, tx_a.ctypes.data, rx_a.ctypes.data, n, mid)
            if rc != 0:
                raise ConnectionError(f"athena_dist: c_tbstream_exchange failed (rc={rc})")
            return
        if _FAST_EXCHANGE is not None and self._fd0 >= 0 and n < SPLIT_MIN_BYTES * 2:
            use2 = (self._fd1 >= 0 and n >= STRIPE_MIN_BYTES)
            mid = ((n // 2) & ~63) if use2 else 0
            tx_a = np.frombuffer(tx_mv, dtype=np.uint8)
            rx_a = np.frombuffer(rx_mv, dtype=np.uint8)
            rc = _FAST_EXCHANGE(self._fd0, self._fd1 if use2 else -1, tx_a.ctypes.data, rx_a.ctypes.data, n, mid,
                                1 if self.spin else 0, self._data_timeout)
            if rc == 0:
                return
            if rc == -110:  # ETIMEDOUT
                raise socket.timeout("athena_dist: timed out waiting for peer")
            raise ConnectionError(f"athena_dist: c_exchange_raw failed (rc={rc})")
        if len(self.data) >= 2 and n >= STRIPE_MIN_BYTES and n < SPLIT_MIN_BYTES * 2:
            mid = (n // 2) & ~63
            s0, s1 = self.data[0], self.data[1]
            s0.sendall(tx_mv[:mid])
            s1.sendall(tx_mv[mid:])
            _recv_exact(s0, rx_mv[:mid], spin=self.spin)
            _recv_exact(s1, rx_mv[mid:], spin=self.spin)
            return
        if n < SPLIT_MIN_BYTES:
            s0 = self.data[0]
            s0.sendall(tx_mv)
            _recv_exact(s0, rx_mv, spin=self.spin)
            return

        pool = self._get_pool()
        if len(self.data) >= 2:
            mid = (n // 2) & ~63
            s0, s1 = self.data[0], self.data[1]
            errs = []

            def _run_raw(sock, t_slice, r_slice):
                t_err = []
                f_tx = pool.submit(_safe_send_raw, sock, t_slice, t_err)
                try:
                    _recv_exact(sock, r_slice, spin=False)
                except Exception as e:
                    try: sock.shutdown(socket.SHUT_WR)
                    except OSError: pass
                    errs.append(e)
                finally:
                    f_tx.result()
                if t_err:
                    errs.append(t_err[0])

            f1 = pool.submit(_run_raw, s1, tx_mv[mid:], rx_mv[mid:])
            _run_raw(s0, tx_mv[:mid], rx_mv[:mid])
            f1.result()
            if errs:
                raise errs[0]
            return

        s0 = self.data[0]
        t_err = []
        f_tx = pool.submit(_safe_send_raw, s0, tx_mv, t_err)
        try:
            _recv_exact(s0, rx_mv, spin=False)
        except Exception:
            try: s0.shutdown(socket.SHUT_WR)
            except OSError: pass
            raise
        finally:
            f_tx.result()
        if t_err:
            raise t_err[0]

    def exchange_bytes(self, tx_mv, rx_mv, tag=101):
        n = len(tx_mv)
        if len(rx_mv) != n:
            raise ValueError(f"athena_dist: exchange_bytes size mismatch ({n} != {len(rx_mv)})")
        if self._is_tbstream:
            th = bytearray(_HDR.pack(_MAGIC, tag, n))
            rh = bytearray(12)
            self.exchange_raw(memoryview(th), memoryview(rh))
            magic, rtag, rn = _HDR.unpack(rh)
            if magic != _MAGIC or rtag != tag or rn != n:
                raise ValueError(f"athena_dist: tbstream bad frame (magic={magic:#x} tag={rtag}!={tag} len={rn}!={n})")
            if n > 0:
                self.exchange_raw(tx_mv, rx_mv)
            return
        # Zero-thread fast path: <= 128 KiB per socket fits in kernel buffers without blocking!
        if len(self.data) >= 2 and n >= STRIPE_MIN_BYTES and n < SPLIT_MIN_BYTES * 2:
            mid = (n // 2) & ~63
            s0, s1 = self.data[0], self.data[1]
            _send_frame(s0, tag, tx_mv[:mid])
            _send_frame(s1, tag + 1, tx_mv[mid:])
            _recv_frame(s0, tag, out_mv=rx_mv[:mid], spin=self.spin, exact=True)
            _recv_frame(s1, tag + 1, out_mv=rx_mv[mid:], spin=self.spin, exact=True)
            return
        if n < SPLIT_MIN_BYTES:
            s0 = self.data[0]
            _send_frame(s0, tag, tx_mv)
            _recv_frame(s0, tag, out_mv=rx_mv, spin=self.spin, exact=True)
            return

        # Large transfers: persistent thread pool full-duplex across cable(s)
        pool = self._get_pool()
        if len(self.data) >= 2:
            mid = (n // 2) & ~63
            s0, s1 = self.data[0], self.data[1]
            errs = []

            def _run_cable(sock, t_slice, r_slice, ctag):
                t_err = []
                f_tx = pool.submit(_safe_send, sock, ctag, t_slice, t_err)
                try:
                    _recv_frame(sock, ctag, out_mv=r_slice, spin=False, exact=True)
                except Exception as e:
                    try: sock.shutdown(socket.SHUT_WR)
                    except OSError: pass
                    errs.append(e)
                finally:
                    f_tx.result()
                if t_err:
                    errs.append(t_err[0])

            f1 = pool.submit(_run_cable, s1, tx_mv[mid:], rx_mv[mid:], tag + 1)
            _run_cable(s0, tx_mv[:mid], rx_mv[:mid], tag)
            f1.result()
            if errs:
                raise errs[0]
            return

        s0 = self.data[0]
        t_err = []
        f_tx = pool.submit(_safe_send, s0, tag, tx_mv, t_err)
        try:
            _recv_frame(s0, tag, out_mv=rx_mv, spin=False, exact=True)
        except Exception:
            try: s0.shutdown(socket.SHUT_WR)
            except OSError: pass
            raise
        finally:
            f_tx.result()
        if t_err:
            raise t_err[0]

    # ---- collectives (deterministic order + optional BF16 wire compression) --------------
    def broadcast(self, arr, tag=100):
        if self.world_size == 1:
            return arr
        contig = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        mv = memoryview(contig).cast("B")
        if self.rank == 0:
            _send_frame(self.data[0], tag, mv)
        else:
            _recv_frame(self.data[0], tag, out_mv=mv, spin=self.spin, exact=True)
            if contig is not arr:
                arr[:] = contig
        return arr

    def allreduce_sum(self, arr, tag=101, bf16=False):
        """Deterministic in-place sum across both ranks (rank0 + rank1 identical on both machines)."""
        if self.world_size == 1:
            return arr
        if bf16 and arr.dtype == np.float32:
            n = arr.size
            nbytes = n * 2
            if len(self._bf16_tx) < nbytes:
                self._bf16_tx = bytearray(nbytes)
                self._bf16_rx = bytearray(nbytes)
            tx_u16 = np.frombuffer(self._bf16_tx, dtype=np.uint16, count=n)
            flat_f32 = arr.reshape(-1) if arr.flags.c_contiguous else np.ascontiguousarray(arr).reshape(-1)
            tx_u16[:] = (flat_f32.view(np.uint32) >> 16).astype(np.uint16)
            self.exchange_bytes(memoryview(self._bf16_tx)[:nbytes], memoryview(self._bf16_rx)[:nbytes], tag=tag)
            peer_f32 = (np.frombuffer(self._bf16_rx, dtype=np.uint16, count=n).astype(np.uint32) << 16).view(np.float32).reshape(arr.shape)
            # Keep deterministic sum order: rank0 + rank1
            if self.rank == 0:
                arr[:] = (tx_u16.astype(np.uint32) << 16).view(np.float32).reshape(arr.shape) + peer_f32
            else:
                arr[:] = peer_f32 + (tx_u16.astype(np.uint32) << 16).view(np.float32).reshape(arr.shape)
            return arr

        contig = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        nbytes = contig.nbytes
        if len(self._scratch) < nbytes:
            self._scratch = bytearray(nbytes)
        rx_mv = memoryview(self._scratch)[:nbytes]
        self.exchange_bytes(memoryview(contig).cast("B"), rx_mv, tag=tag)
        peer = np.frombuffer(rx_mv, dtype=contig.dtype).reshape(contig.shape)
        if self.rank == 0:
            arr[:] = contig + peer
        else:
            arr[:] = peer + contig
        return arr


def _safe_send(sock, tag, mv, err_list):
    try:
        _send_frame(sock, tag, mv)
    except Exception as e:
        err_list.append(e)


def _safe_send_raw(sock, mv, err_list):
    try:
        sock.sendall(mv)
    except Exception as e:
        err_list.append(e)


# ---- SSH Peer launcher with auto-sync & guaranteed cleanup -------------------------------
def _sh(cmd, timeout=30):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)


def ssh_run(peer, cmd, timeout=30):
    return _sh(f"ssh -n -o BatchMode=yes -o ConnectTimeout=3 {shlex.quote(peer)} {shlex.quote(cmd)}", timeout=timeout)


def sync_repo(peer, root):
    ssh_run(peer, f"mkdir -p {shlex.quote(root)}")
    r = _sh(
        f"rsync -a --delete --exclude='.venv' --exclude='__pycache__' "
        f"{shlex.quote(root)}/ {shlex.quote(peer)}:{shlex.quote(root)}/",
        timeout=60,
    )
    if r.returncode != 0:
        raise RuntimeError(f"athena_dist: rsync to {peer} failed: {r.stderr.strip()}")


class PeerProcess:
    """Starts follower Python script on `peer`, waits until listening on `port`, always cleans up."""

    def __init__(self, peer, root, script_rel, args=(), port=DEFAULT_PORT, log="/tmp/athena-peer.log"):
        self.peer = peer
        self.root = root
        self.script_rel = script_rel
        self.args = list(args)
        self.port = port
        self.log = log
        self.pidfile = f"/tmp/athena-peer-{int(port)}.pid"

    def __enter__(self):
        sync_repo(self.peer, self.root)
        # Clean up any stale peer from a previous run on this port before checking/launching
        self.stop()
        py = os.path.join(self.root, ".venv", "bin", "python")
        py_cmd = f"{{ [ -x {shlex.quote(py)} ] && PY={shlex.quote(py)} || PY=python3; }}"
        script = os.path.join(self.root, self.script_rel)
        argv = " ".join(shlex.quote(str(a)) for a in self.args)
        env_fwd = " ".join(
            f"{k}={shlex.quote(v)}"
            for k, v in sorted(os.environ.items())
            if k.startswith("ATHENA_") and k not in ("ATHENA_PEER", "ATHENA_PEER2")
        )
        env_pfx = f"env {env_fwd} " if env_fwd else ""
        launch = (
            f"cd {shlex.quote(self.root)} && {py_cmd} && rm -f {shlex.quote(self.log)} {shlex.quote(self.pidfile)} && "
            f"if ss -tlnH 'sport = :{self.port}' 2>/dev/null | grep -q .; then echo 'port {self.port} already in use' >&2; exit 2; fi && "
            f"{{ setsid {env_pfx}$PY {shlex.quote(script)} {argv} > {shlex.quote(self.log)} 2>&1 < /dev/null & echo $! > {shlex.quote(self.pidfile)}; }}"
        )
        r = ssh_run(self.peer, launch)
        if r.returncode != 0:
            raise RuntimeError(f"athena_dist: failed to launch peer on {self.peer}: {r.stderr.strip()}")

        wait = (
            f"PID=$(cat {shlex.quote(self.pidfile)} 2>/dev/null); "
            f"for _ in $(seq 1 120); do "
            f"ss -tlnH 'sport = :{self.port}' 2>/dev/null | grep -q . && exit 0; "
            f"[ -n \"$PID\" ] && ! kill -0 \"$PID\" 2>/dev/null && exit 2; "
            f"sleep 0.1; done; exit 1"
        )
        try:
            w = ssh_run(self.peer, wait, timeout=20)
        except Exception:
            self.stop()
            raise
        if w.returncode != 0:
            tail = ssh_run(self.peer, f"tail -20 {shlex.quote(self.log)} 2>/dev/null || true").stdout.strip()
            self.stop()
            raise RuntimeError(f"athena_dist: peer {self.peer} did not open port {self.port}:\n{tail}")
        return self

    def stop(self):
        pf = shlex.quote(self.pidfile)
        ssh_run(
            self.peer,
            f"if [ -f {pf} ]; then PID=$(cat {pf} 2>/dev/null); "
            f"[ -n \"$PID\" ] && kill \"$PID\" 2>/dev/null || true; "
            f"sleep 0.05; [ -n \"$PID\" ] && kill -9 \"$PID\" 2>/dev/null || true; "
            f"rm -f {pf}; fi",
            timeout=10,
        )

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False
