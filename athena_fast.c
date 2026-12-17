/*
 * athena_fast.c — Zero-overhead C fastpaths for Athena on Strix Halo (gfx1151):
 *   1. c_exchange_raw      : GIL-free, zero-exception, interleaved 1- or 2-rail full-duplex send/recv.
 *   2. c_verify_moe_fast   : Full warm-hit MoE balanced assignment + pointer packing + direct KFD PM4 ring emission
 *                            (replaces ~300 Python g.launch() + 400 struct.pack_into() calls/step -> < 0.2 ms total!).
 *
 * Build: gcc -O3 -march=native -shared -fPIC athena_fast.c -o build/libathena_fast.so
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/socket.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPU_PAUSE() _mm_pause()
#else
#define CPU_PAUSE() ((void)0)
#endif

static inline double now_mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int send_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t r = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (r > 0) {
            sent += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return r < 0 ? -errno : -EPIPE;
        }
    }
    return 0;
}

/* Zero-exception, GIL-free 1-rail (fd1 < 0) or interleaved 2-rail (fd1 >= 0) full-duplex exchange. */
int c_exchange_raw(int fd0, int fd1, const uint8_t *tx, uint8_t *rx,
                   size_t n, size_t mid, int spin, double timeout_sec) {
    if (fd1 < 0 || mid == 0 || mid >= n) {
        int rc = send_all_fd(fd0, tx, n);
        if (rc != 0) return rc;
        size_t got = 0;
        if (spin) {
            double deadline = timeout_sec > 0.0 ? now_mono() + timeout_sec : 0.0;
            uint32_t spins = 0;
            while (got < n) {
                ssize_t r = recv(fd0, rx + got, n - got, MSG_DONTWAIT);
                if (r > 0) {
                    got += (size_t)r;
                    spins = 0;
                } else if (r == 0) {
                    return -ECONNRESET;
                } else if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                    CPU_PAUSE();
                    if ((++spins & 4095u) == 0 && deadline > 0.0 && now_mono() >= deadline)
                        return -ETIMEDOUT;
                } else {
                    return -errno;
                }
            }
            return 0;
        }
        while (got < n) {
            ssize_t r = recv(fd0, rx + got, n - got, 0);
            if (r > 0) got += (size_t)r;
            else if (r == 0) return -ECONNRESET;
            else if (errno != EINTR) return -errno;
        }
        return 0;
    }

    size_t n0 = mid, n1 = n - mid;
    int rc = send_all_fd(fd0, tx, n0);
    if (rc != 0) return rc;
    rc = send_all_fd(fd1, tx + mid, n1);
    if (rc != 0) return rc;

    size_t got0 = 0, got1 = 0;
    if (spin) {
        double deadline = timeout_sec > 0.0 ? now_mono() + timeout_sec : 0.0;
        uint32_t spins = 0;
        while (got0 < n0 || got1 < n1) {
            int prog = 0;
            if (got0 < n0) {
                ssize_t r = recv(fd0, rx + got0, n0 - got0, MSG_DONTWAIT);
                if (r > 0) { got0 += (size_t)r; prog = 1; }
                else if (r == 0) return -ECONNRESET;
                else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return -errno;
            }
            if (got1 < n1) {
                ssize_t r = recv(fd1, rx + mid + got1, n1 - got1, MSG_DONTWAIT);
                if (r > 0) { got1 += (size_t)r; prog = 1; }
                else if (r == 0) return -ECONNRESET;
                else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return -errno;
            }
            if (prog) {
                spins = 0;
            } else {
                CPU_PAUSE();
                if ((++spins & 4095u) == 0 && deadline > 0.0 && now_mono() >= deadline)
                    return -ETIMEDOUT;
            }
        }
        return 0;
    }
    while (got0 < n0) {
        ssize_t r = recv(fd0, rx + got0, n0 - got0, 0);
        if (r > 0) got0 += (size_t)r;
        else if (r == 0) return -ECONNRESET;
        else if (errno != EINTR) return -errno;
    }
    while (got1 < n1) {
        ssize_t r = recv(fd1, rx + mid + got1, n1 - got1, 0);
        if (r > 0) got1 += (size_t)r;
        else if (r == 0) return -ECONNRESET;
        else if (errno != EINTR) return -errno;
    }
    return 0;
}

static inline int write_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t r = write(fd, buf + sent, len - sent);
        if (r > 0) sent += (size_t)r;
        else if (r < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        else return r < 0 ? -errno : -EPIPE;
    }
    return 0;
}

static inline int read_all_fd(int fd, uint8_t *buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t r = read(fd, buf + got, len - got);
        if (r > 0) got += (size_t)r;
        else if (r == 0) return -ECONNRESET;
        else if (r < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        else return -errno;
    }
    return 0;
}

/*
 * Direct /dev/tbstream* full-duplex exchange (1 or 2 rails, kernel busy_poll=1).
 * Automatically chunks transfers > 128 KiB/rail in lockstep so the 1 MiB kernel RX ring
 * can never overrun even on 100 MiB prefill all-reduces.
 */
int c_tbstream_exchange(int fd0, int fd1, const uint8_t *tx, uint8_t *rx,
                        size_t n, size_t mid) {
    const size_t CHUNK = 131072u; /* 128 KiB/rail << 1 MiB ring_size*4096 */
    if (fd1 < 0 || mid == 0 || mid >= n) {
        size_t off = 0;
        while (off < n) {
            size_t cn = n - off;
            if (cn > CHUNK) cn = CHUNK;
            int rc = write_all_fd(fd0, tx + off, cn);
            if (rc != 0) return rc;
            rc = read_all_fd(fd0, rx + off, cn);
            if (rc != 0) return rc;
            off += cn;
        }
        return 0;
    }
    size_t n0 = mid, n1 = n - mid;
    size_t o0 = 0, o1 = 0;
    while (o0 < n0 || o1 < n1) {
        size_t c0 = n0 - o0; if (c0 > CHUNK) c0 = CHUNK;
        size_t c1 = n1 - o1; if (c1 > CHUNK) c1 = CHUNK;
        if (c0 > 0) { int rc = write_all_fd(fd0, tx + o0, c0); if (rc != 0) return rc; }
        if (c1 > 0) { int rc = write_all_fd(fd1, tx + mid + o1, c1); if (rc != 0) return rc; }
        if (c0 > 0) { int rc = read_all_fd(fd0, rx + o0, c0); if (rc != 0) return rc; o0 += c0; }
        if (c1 > 0) { int rc = read_all_fd(fd1, rx + mid + o1, c1); if (rc != 0) return rc; o1 += c1; }
    }
    return 0;
}

/* ---- Direct KFD gfx1151 PM4 ring emission & warm-hit MoE fastpath ---- */

#define PKT3_EVENT_WRITE          0x46u
#define PKT3_ACQUIRE_MEM          0x58u
#define PKT3_SET_SH_REG           0x76u
#define PKT3_DISPATCH_DIRECT      0x15u
#define SH_REG_BASE               0x2C00u
#define R_COMPUTE_START_X         0x2E04u
#define R_COMPUTE_PGM_LO          0x2E0Cu
#define R_COMPUTE_PGM_RSRC1       0x2E12u
#define R_COMPUTE_RESOURCE_LIMITS 0x2E15u
#define R_COMPUTE_RESTART_X       0x2E1Bu
#define R_COMPUTE_PGM_RSRC3       0x2E28u
#define R_COMPUTE_USER_DATA_0     0x2E40u
#define DISPATCH_INIT_W32         ((1u << 0) | (1u << 2) | (1u << 15))
#define EV_CS_PARTIAL_FLUSH       7u
#define EV_INDEX_PARTIAL_FLUSH    4u
#define AM_READ_INV               ((1u << 7) | (1u << 8) | (1u << 9) | (1u << 5) | (1u << 4))
#define AM_BARRIER_INV            ((1u << 7) | (1u << 8) | (1u << 9))
#define AM_CODE_INV               ((1u << 0) | (1u << 14) | (1u << 15))
#define KCP_DISPATCH_PTR          (1u << 1)
#define KCP_KERNARG_PTR           (1u << 3)

static inline uint32_t pkt3(uint32_t op, uint32_t n) {
    return (3u << 30) | ((op & 0xFFu) << 8) | ((n & 0x3FFFu) << 16);
}

typedef struct {
    uint32_t *ring;
    volatile uint64_t *rptr;
    volatile uint64_t *wptr;
    volatile uint64_t *doorbell;
    uint8_t  *karg_base;
    uint64_t  karg_va;
    uint64_t  put;
    uint64_t  committed;
    uint32_t  rmask;
    uint32_t  koff;
    uint32_t  karg_sz;
    int32_t   open;
    int32_t   code_dirty;
    uint64_t  st_pgm;
    uint32_t  st_rsrc1;
    uint32_t  st_rsrc2;
    uint32_t  st_rsrc3;
    uint32_t  st_bx;
    uint32_t  st_by;
    uint32_t  st_bz;
    int32_t   st_valid;
} KfdQueue;

typedef struct {
    uint64_t pgm;
    uint32_t pgm_lo;
    uint32_t pgm_hi;
    uint32_t rsrc1;
    uint32_t rsrc2_eff;
    uint32_t rsrc3;
    uint32_t lds;
    uint32_t karg_sz;
    uint32_t kcp;
    uint32_t _pad;
} KfdKernel;

/* Kernel table indices for c_verify_moe_fast:
 * 0: k_mxfp4_w1w3_me
 * 1: k_mxfp4_w2_me
 * 2: k_p8_5120_t2_me
 * 3: k_p8_5120_t3_me
 * 4: k_p8_5120_t4_me
 * 5: k_p8_2304_t2_me
 * 6: k_p8_2304_t3_me
 * 7: k_p8_2304_t4_me
 * 8: k_swiglu_me
 * 9: k_reduce_tok_bf16
 */

typedef struct {
    uint64_t *me_w, *me_s, *me_x, *me_y;
    uint64_t *me_w2, *me_s2, *me_x2, *me_y2;
    uint64_t *p8_w, *p8_s, *p8_x, *p8_y;
    uint32_t *p8_t;
    uint64_t *p8_w2, *p8_s2, *p8_x2, *p8_y2;
    uint32_t *p8_t2;
    float    *me_rw;
    uint32_t *tok_map;   /* [K, 8] */
    uint32_t *tok_cnt;   /* [K] */
    /* GPU virtual addresses of the scratch arrays above + activation/output buffers */
    uint64_t  va_me_w, va_me_s, va_me_x, va_me_y;
    uint64_t  va_me_w2, va_me_s2, va_me_x2, va_me_y2;
    uint64_t  va_p8_w, va_p8_s, va_p8_x, va_p8_y, va_p8_t;
    uint64_t  va_p8_w2, va_p8_s2, va_p8_x2, va_p8_y2, va_p8_t2;
    uint64_t  va_me_rw, va_tok_map, va_tok_cnt;
    uint64_t  va_xn, va_eh1, va_eh3, va_eha, va_eo, va_sub, va_tx_bf16;
} MoeScratch;

static inline int kfd_emit(KfdQueue *q, const uint32_t *words, uint32_t n) {
    uint32_t cap = q->rmask + 1u;
    if (((q->put - *q->rptr) & q->rmask) + n > cap - 64u) {
        if (q->committed != q->put) {
            *q->wptr = q->put;
            *q->doorbell = q->put;
            q->committed = q->put;
        }
        double t0 = now_mono();
        while (((q->put - *q->rptr) & q->rmask) + n > cap - 64u) {
            CPU_PAUSE();
            if (now_mono() - t0 > 5.0) return -1;
        }
    }
    uint32_t idx = (uint32_t)(q->put & q->rmask);
    if (idx + n <= cap) {
        memcpy(q->ring + idx, words, n * 4u);
    } else {
        uint32_t first = cap - idx;
        memcpy(q->ring + idx, words, first * 4u);
        memcpy(q->ring, words + first, (n - first) * 4u);
    }
    q->put += n;
    return 0;
}

static inline int kfd_stream_open(KfdQueue *q) {
    if (q->open) {
        if (q->code_dirty) {
            q->code_dirty = 0;
            uint32_t w[8] = { pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xFFFFFFFFu, 0xFFFFFFu, 0, 0, 0, AM_CODE_INV };
            return kfd_emit(q, w, 8);
        }
        return 0;
    }
    q->open = 1;
    uint32_t gcr = AM_READ_INV | (q->code_dirty ? AM_CODE_INV : 0u);
    q->code_dirty = 0;
    uint32_t w[8] = { pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xFFFFFFFFu, 0xFFFFFFu, 0, 0, 0, gcr };
    return kfd_emit(q, w, 8);
}

static inline int kfd_barrier(KfdQueue *q) {
    if (kfd_stream_open(q) != 0) return -1;
    const uint32_t bar[10] = {
        pkt3(PKT3_EVENT_WRITE, 0), EV_CS_PARTIAL_FLUSH | (EV_INDEX_PARTIAL_FLUSH << 8),
        pkt3(PKT3_ACQUIRE_MEM, 6), 0u, 0xFFFFFFFFu, 0xFFFFFFu, 0u, 0u, 0u, AM_BARRIER_INV
    };
    return kfd_emit(q, bar, 10);
}

static inline int kfd_launch_raw(KfdQueue *q, const KfdKernel *k,
                                 uint32_t gx, uint32_t gy, uint32_t gz,
                                 uint32_t bx, uint32_t by, uint32_t bz,
                                 const void *karg_src, uint32_t karg_bytes) {
    if (k->kcp & KCP_DISPATCH_PTR) return -2; /* fallback to Python if dispatch ptr needed */
    uint32_t kas = k->karg_sz > karg_bytes ? k->karg_sz : karg_bytes;
    uint32_t alloc_n = (kas + 63u) & ~63u;
    if (q->koff + alloc_n > q->karg_sz) return -2; /* let Python finish & reset karg */
    if (kfd_stream_open(q) != 0) return -1;

    uint32_t off = q->koff;
    q->koff += alloc_n;
    memcpy(q->karg_base + off, karg_src, karg_bytes);
    if (kas > karg_bytes) memset(q->karg_base + off + karg_bytes, 0, kas - karg_bytes);
    uint64_t ka = q->karg_va + off;

    uint32_t w[36];
    uint32_t n = 0;
    if (!q->st_valid || q->st_pgm != k->pgm) {
        w[n++] = pkt3(PKT3_SET_SH_REG, 2);
        w[n++] = R_COMPUTE_PGM_LO - SH_REG_BASE;
        w[n++] = k->pgm_lo;
        w[n++] = k->pgm_hi;
    }
    if (!q->st_valid || q->st_rsrc1 != k->rsrc1 || q->st_rsrc2 != k->rsrc2_eff) {
        w[n++] = pkt3(PKT3_SET_SH_REG, 2);
        w[n++] = R_COMPUTE_PGM_RSRC1 - SH_REG_BASE;
        w[n++] = k->rsrc1;
        w[n++] = k->rsrc2_eff;
    }
    if (!q->st_valid || q->st_rsrc3 != k->rsrc3) {
        w[n++] = pkt3(PKT3_SET_SH_REG, 1);
        w[n++] = R_COMPUTE_PGM_RSRC3 - SH_REG_BASE;
        w[n++] = k->rsrc3;
    }
    if (!q->st_valid) {
        w[n++] = pkt3(PKT3_SET_SH_REG, 1);
        w[n++] = R_COMPUTE_RESOURCE_LIMITS - SH_REG_BASE;
        w[n++] = 0u;
        w[n++] = pkt3(PKT3_SET_SH_REG, 3);
        w[n++] = R_COMPUTE_RESTART_X - SH_REG_BASE;
        w[n++] = 0u; w[n++] = 0u; w[n++] = 0u;
    }
    if (k->kcp & KCP_KERNARG_PTR) {
        w[n++] = pkt3(PKT3_SET_SH_REG, 2);
        w[n++] = R_COMPUTE_USER_DATA_0 - SH_REG_BASE;
        w[n++] = (uint32_t)(ka & 0xFFFFFFFFu);
        w[n++] = (uint32_t)(ka >> 32);
    }
    if (!q->st_valid || q->st_bx != bx || q->st_by != by || q->st_bz != bz) {
        w[n++] = pkt3(PKT3_SET_SH_REG, 6);
        w[n++] = R_COMPUTE_START_X - SH_REG_BASE;
        w[n++] = 0u; w[n++] = 0u; w[n++] = 0u;
        w[n++] = bx; w[n++] = by; w[n++] = bz;
    }
    w[n++] = pkt3(PKT3_DISPATCH_DIRECT, 3);
    w[n++] = gx; w[n++] = gy; w[n++] = gz; w[n++] = DISPATCH_INIT_W32;

    if (kfd_emit(q, w, n) != 0) return -1;
    q->st_pgm = k->pgm;
    q->st_rsrc1 = k->rsrc1;
    q->st_rsrc2 = k->rsrc2_eff;
    q->st_rsrc3 = k->rsrc3;
    q->st_bx = bx; q->st_by = by; q->st_bz = bz;
    q->st_valid = 1;
    return 0;
}

/*
 * Fastpath for VerifyRunner warm-hit MoE (world == 2, K <= 6, n_act == 6).
 * Returns:
 *   >= 0 : number of own-rank experts launched (all warm hits, PM4 fully emitted into q->ring!)
 *   -1   : at least one own-rank expert is not in slot_ptrs (miss or untouched preloaded -> Python handles!)
 *   -2   : karg buffer near full or unsupported kcp -> Python handles!
 */
int c_verify_moe_fast(
    KfdQueue *q,
    const KfdKernel *ks,          /* 10 kernels */
    const MoeScratch *ms,
    const int32_t *top_e,         /* [K * n_act] */
    const float   *top_w,         /* [K * n_act] */
    const int8_t  *hot_owner_L,   /* [n_routed] (-1, 0, or 1) */
    const uint64_t *slot_ptrs_L,  /* [n_routed * 6]: w1, s1, w3, s3, w2, s2 (0 if miss/unhit) */
    int32_t K, int32_t n_act, int32_t rank,
    uint32_t dim, uint32_t inter, uint32_t lim_bits,
    int32_t *out_hit_eids         /* [36] filled with own-rank eids */
) {
    /* 1. Deduplicate and sort all_e (<= 36 elements) */
    int32_t all_e[48];
    int32_t n_tot = 0;
    int32_t total_pairs = K * n_act;
    for (int32_t i = 0; i < total_pairs; i++) {
        int32_t e = top_e[i];
        int32_t j = 0;
        while (j < n_tot && all_e[j] < e) j++;
        if (j < n_tot && all_e[j] == e) continue;
        for (int32_t m = n_tot; m > j; m--) all_e[m] = all_e[m - 1];
        all_e[j] = e;
        n_tot++;
    }

    /* 2. Exact deterministic _assign_distinct_balanced */
    int32_t r0[48], r1[48], f0[48], f1[48];
    int32_t nr0 = 0, nr1 = 0, nf0 = 0, nf1 = 0;
    for (int32_t i = 0; i < n_tot; i++) {
        int32_t e = all_e[i];
        int8_t p = hot_owner_L[e];
        if (p == 0) r0[nr0++] = e;
        else if (p == 1) r1[nr1++] = e;
        else if ((e & 1) == 0) f0[nf0++] = e;
        else f1[nf1++] = e;
    }
    int32_t target_r0 = n_tot / 2;
    while (nr0 + nf0 > target_r0 + 1 && nf0 > 0) f1[nf1++] = f0[--nf0];
    while (nr0 + nf0 < target_r0 && nf1 > 0) f0[nf0++] = f1[--nf1];

    /* Build own-rank sorted eids + check all warm-hit in slot_ptrs_L */
    int32_t own_e[48];
    int32_t n_own = 0;
    uint8_t is_own[512];
    /* Clear only touched entries */
    for (int32_t i = 0; i < n_tot; i++) is_own[all_e[i]] = 0;
    if (rank == 0) {
        for (int32_t i = 0; i < nr0; i++) is_own[r0[i]] = 1;
        for (int32_t i = 0; i < nf0; i++) is_own[f0[i]] = 1;
    } else {
        for (int32_t i = 0; i < nr1; i++) is_own[r1[i]] = 1;
        for (int32_t i = 0; i < nf1; i++) is_own[f1[i]] = 1;
    }
    for (int32_t i = 0; i < n_tot; i++) {
        int32_t e = all_e[i];
        if (is_own[e]) {
            if (slot_ptrs_L[(size_t)e * 6u] == 0u) return -1; /* miss or unhit -> Python! */
            own_e[n_own] = e;
            out_hit_eids[n_own] = e;
            n_own++;
        }
    }

    /* Check karg headroom (up to 10 launches * 128 B = 1280 B) */
    if (q->koff + 2048u > q->karg_sz) return -2;

    /* 3. Collect (tok, weight) per own-rank expert in exact (ti=0..K-1, ki=0..n_act-1) order */
    uint32_t tok_cnt[8] = {0};
    uint32_t tok_map[8][8];
    uint32_t cur = 0;
    uint32_t n1 = 0;
    typedef struct { const uint64_t *sl; uint32_t s0; uint32_t tc[4]; } P8Job;
    P8Job p8_by[5][48];
    uint32_t p8_cnt[5] = {0};

    uint64_t inter4 = (uint64_t)inter * 4u;
    uint64_t dim4   = (uint64_t)dim * 4u;

    for (int32_t oi = 0; oi < n_own; oi++) {
        int32_t eid = own_e[oi];
        const uint64_t *sl = slot_ptrs_L + (size_t)eid * 6u;
        int32_t pt[8];
        float   pw[8];
        int32_t np = 0;
        for (int32_t ti = 0; ti < K; ti++) {
            int32_t base = ti * n_act;
            for (int32_t ki = 0; ki < n_act; ki++) {
                if (top_e[base + ki] == eid) {
                    pt[np] = ti;
                    pw[np] = top_w[base + ki];
                    np++;
                }
            }
        }
        for (int32_t off = 0; off < np; off += 4) {
            int32_t nt = np - off;
            if (nt > 4) nt = 4;
            if (nt == 1) {
                int32_t tok0 = pt[off];
                ms->me_rw[cur] = pw[off];
                tok_map[tok0][tok_cnt[tok0]++] = cur;
                uint32_t j2 = 2u * n1;
                ms->me_w[j2]     = sl[0]; ms->me_w[j2 + 1u] = sl[2];
                ms->me_s[j2]     = sl[1]; ms->me_s[j2 + 1u] = sl[3];
                uint64_t xt = ms->va_xn + (uint64_t)tok0 * dim4;
                ms->me_x[j2]     = xt;    ms->me_x[j2 + 1u] = xt;
                ms->me_y[j2]     = ms->va_eh1 + (uint64_t)cur * inter4;
                ms->me_y[j2 + 1u]= ms->va_eh3 + (uint64_t)cur * inter4;
                ms->me_w2[n1]    = sl[4]; ms->me_s2[n1]     = sl[5];
                ms->me_x2[n1]    = ms->va_eha + (uint64_t)cur * inter4;
                ms->me_y2[n1]    = ms->va_eo  + (uint64_t)cur * dim4;
                n1++;
            } else {
                P8Job *jb = &p8_by[nt][p8_cnt[nt]++];
                jb->sl = sl;
                jb->s0 = cur;
                for (int32_t bi = 0; bi < nt; bi++) {
                    int32_t tok = pt[off + bi];
                    jb->tc[bi] = (uint32_t)tok;
                    ms->me_rw[cur + (uint32_t)bi] = pw[off + bi];
                    tok_map[tok][tok_cnt[tok]++] = cur + (uint32_t)bi;
                }
            }
            cur += (uint32_t)nt;
        }
    }

    /* 4. Pack p8_me pointer arrays */
    typedef struct { uint32_t cnt, o1, n1c, ot1, o2, n2c, ot2; } P8Range;
    P8Range ranges[3];
    uint32_t n_ranges = 0;
    uint32_t o1 = 0, ot1 = 0, o2 = 0, ot2 = 0;
    for (uint32_t cnt = 2; cnt <= 4; cnt++) {
        uint32_t nj = p8_cnt[cnt];
        if (!nj) continue;
        ranges[n_ranges++] = (P8Range){ cnt, o1, 2u * nj, ot1, o2, nj, ot2 };
        for (uint32_t ji = 0; ji < nj; ji++) {
            const P8Job *jb = &p8_by[cnt][ji];
            const uint64_t *sl = jb->sl;
            uint32_t s0 = jb->s0;
            ms->p8_w[o1]      = sl[0]; ms->p8_w[o1 + 1u] = sl[2];
            ms->p8_s[o1]      = sl[1]; ms->p8_s[o1 + 1u] = sl[3];
            ms->p8_x[o1]      = ms->va_xn; ms->p8_x[o1 + 1u] = ms->va_xn;
            ms->p8_y[o1]      = ms->va_eh1 + (uint64_t)s0 * inter4;
            ms->p8_y[o1 + 1u] = ms->va_eh3 + (uint64_t)s0 * inter4;
            for (uint32_t bi = 0; bi < cnt; bi++) ms->p8_t[ot1 + bi] = jb->tc[bi];
            for (uint32_t bi = 0; bi < cnt; bi++) ms->p8_t[ot1 + cnt + bi] = jb->tc[bi];
            ms->p8_w2[o2] = sl[4]; ms->p8_s2[o2] = sl[5];
            ms->p8_x2[o2] = ms->va_eha + (uint64_t)s0 * inter4;
            ms->p8_y2[o2] = ms->va_eo  + (uint64_t)s0 * dim4;
            for (uint32_t bi = 0; bi < cnt; bi++) ms->p8_t2[ot2 + bi] = bi;
            o1 += 2u; ot1 += 2u * cnt; o2 += 1u; ot2 += cnt;
        }
    }

    /* 5. Emit Wave 1, Wave 2 (swiglu), Wave 3, Wave 4 (k_reduce_tok_bf16) directly into KFD ring! */
    if (cur > 0) {
        if (n1 > 0) {
            struct { uint64_t w, s, x, y; uint32_t rows, k; } a = {
                ms->va_me_w, ms->va_me_s, ms->va_me_x, ms->va_me_y, inter, dim
            };
            if (kfd_launch_raw(q, &ks[0], (inter + 3u) / 4u, 2u * n1, 1u, 128u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
        }
        for (uint32_t ri = 0; ri < n_ranges; ri++) {
            const P8Range *rg = &ranges[ri];
            struct { uint64_t w, s, x, y, t; uint32_t xs, ys, rows; } a = {
                ms->va_p8_w + (uint64_t)rg->o1 * 8u,
                ms->va_p8_s + (uint64_t)rg->o1 * 8u,
                ms->va_p8_x + (uint64_t)rg->o1 * 8u,
                ms->va_p8_y + (uint64_t)rg->o1 * 8u,
                ms->va_p8_t + (uint64_t)rg->ot1 * 4u,
                dim, inter, inter
            };
            if (kfd_launch_raw(q, &ks[2u + (rg->cnt - 2u)], (inter + 31u) / 32u, rg->n1c, 1u, 128u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
        }
        if (kfd_barrier(q) != 0) return -2;

        {
            struct { uint64_t e1, e3, ea, rw; uint32_t inter, lim; } a = {
                ms->va_eh1, ms->va_eh3, ms->va_eha, ms->va_me_rw, inter, lim_bits
            };
            if (kfd_launch_raw(q, &ks[8], (inter + 255u) / 256u, cur, 1u, 256u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
        }
        if (kfd_barrier(q) != 0) return -2;

        if (n1 > 0) {
            struct { uint64_t w, s, x, y; uint32_t rows, k; } a = {
                ms->va_me_w2, ms->va_me_s2, ms->va_me_x2, ms->va_me_y2, dim, inter
            };
            if (kfd_launch_raw(q, &ks[1], (dim + 7u) / 8u, n1, 1u, 128u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
        }
        for (uint32_t ri = 0; ri < n_ranges; ri++) {
            const P8Range *rg = &ranges[ri];
            struct { uint64_t w, s, x, y, t; uint32_t xs, ys, rows; } a = {
                ms->va_p8_w2 + (uint64_t)rg->o2 * 8u,
                ms->va_p8_s2 + (uint64_t)rg->o2 * 8u,
                ms->va_p8_x2 + (uint64_t)rg->o2 * 8u,
                ms->va_p8_y2 + (uint64_t)rg->o2 * 8u,
                ms->va_p8_t2 + (uint64_t)rg->ot2 * 4u,
                inter, dim, dim
            };
            if (kfd_launch_raw(q, &ks[5u + (rg->cnt - 2u)], (dim + 31u) / 32u, rg->n2c, 1u, 128u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
        }
        if (kfd_barrier(q) != 0) return -2;
    }

    for (int32_t ti = 0; ti < K; ti++) {
        ms->tok_cnt[ti] = tok_cnt[ti];
        for (uint32_t j = 0; j < tok_cnt[ti]; j++)
            ms->tok_map[(size_t)ti * 8u + j] = tok_map[ti][j];
    }
    {
        struct { uint64_t sub, eo, tmap, tcnt, tx; uint32_t dim; } a = {
            ms->va_sub, ms->va_eo, ms->va_tok_map, ms->va_tok_cnt, ms->va_tx_bf16, dim
        };
        if (kfd_launch_raw(q, &ks[9], (dim + 511u) / 512u, (uint32_t)K, 1u, 256u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
    }
    return n_own;
}

/*
 * Fastpath for DSpark 3-layer drafter routing + MoE PM4 emission (world == 2, B <= 5, n_exp == 128, top_k == 3).
 * Replaces NumPy sqrt(softplus)+argpartition + Python MoE packing + 6-8 g.launch() calls per layer (~2 us total!).
 */
int c_dspark_route_and_moe(
    KfdQueue *q,
    const KfdKernel *ks,          /* same 10 kernels as c_verify_moe_fast */
    const MoeScratch *ms,
    const float *gate,            /* [B, 128] */
    const float *gate_b,          /* [128] */
    const uint64_t *slot_ptrs,    /* [128 * 6]: w1, s1, w3, s3, w2, s2 (0 if not owned by this rank) */
    int32_t B, int32_t n_exp, int32_t top_k,
    float route_scale,
    uint32_t dim, uint32_t inter, uint32_t lim_bits
) {
    if (q->koff + 2048u > q->karg_sz) return -2;

    int32_t top_e[8][4];
    float   top_w[8][4];
    int32_t own_e[32];
    int32_t n_own = 0;

    for (int32_t bi = 0; bi < B; bi++) {
        const float *gr = gate + (size_t)bi * (size_t)n_exp;
        float best_k[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
        float best_s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int32_t best_e[4] = { 0, 0, 0, 0 };
        for (int32_t e = 0; e < n_exp; e++) {
            float g = gr[e];
            float ag = g < 0.0f ? -g : g;
            float sp = (g > 0.0f ? g : 0.0f) + log1pf(expf(-ag));
            float sc = sqrtf(sp);
            float kv = sc + gate_b[e];
            if (kv > best_k[top_k - 1]) {
                int32_t pos = top_k - 1;
                while (pos > 0 && kv > best_k[pos - 1]) {
                    best_k[pos] = best_k[pos - 1];
                    best_s[pos] = best_s[pos - 1];
                    best_e[pos] = best_e[pos - 1];
                    pos--;
                }
                best_k[pos] = kv;
                best_s[pos] = sc;
                best_e[pos] = e;
            }
        }
        /* Sort chosen top_k by expert id ascending (exact match to np.sort(argpartition)) */
        for (int32_t i = 1; i < top_k; i++) {
            int32_t ke = best_e[i]; float ks_v = best_s[i];
            int32_t j = i - 1;
            while (j >= 0 && best_e[j] > ke) {
                best_e[j + 1] = best_e[j]; best_s[j + 1] = best_s[j];
                j--;
            }
            best_e[j + 1] = ke; best_s[j + 1] = ks_v;
        }
        float sum_s = 0.0f;
        for (int32_t ki = 0; ki < top_k; ki++) sum_s += best_s[ki];
        float inv = route_scale / (sum_s + 1e-20f);
        for (int32_t ki = 0; ki < top_k; ki++) {
            int32_t e = best_e[ki];
            top_e[bi][ki] = e;
            top_w[bi][ki] = best_s[ki] * inv;
            if (slot_ptrs[(size_t)e * 6u] != 0u) {
                int32_t j = 0;
                while (j < n_own && own_e[j] < e) j++;
                if (j == n_own || own_e[j] != e) {
                    for (int32_t m = n_own; m > j; m--) own_e[m] = own_e[m - 1];
                    own_e[j] = e;
                    n_own++;
                }
            }
        }
    }

    uint32_t tok_cnt[8] = {0};
    uint32_t tok_map[8][8];
    uint32_t cur = 0, n1 = 0;
    typedef struct { const uint64_t *sl; uint32_t s0; uint32_t tc[4]; } P8Job;
    P8Job p8_by[5][32];
    uint32_t p8_cnt[5] = {0};
    uint64_t inter4 = (uint64_t)inter * 4u;
    uint64_t dim4   = (uint64_t)dim * 4u;

    for (int32_t oi = 0; oi < n_own; oi++) {
        int32_t eid = own_e[oi];
        const uint64_t *sl = slot_ptrs + (size_t)eid * 6u;
        int32_t pt[8]; float pw[8]; int32_t np = 0;
        for (int32_t bi = 0; bi < B; bi++) {
            for (int32_t ki = 0; ki < top_k; ki++) {
                if (top_e[bi][ki] == eid) {
                    pt[np] = bi; pw[np] = top_w[bi][ki]; np++;
                }
            }
        }
        for (int32_t off = 0; off < np; off += 4) {
            int32_t nt = np - off;
            if (nt > 4) nt = 4;
            if (nt == 1) {
                int32_t tok0 = pt[off];
                ms->me_rw[cur] = pw[off];
                tok_map[tok0][tok_cnt[tok0]++] = cur;
                uint32_t j2 = 2u * n1;
                ms->me_w[j2] = sl[0]; ms->me_w[j2 + 1u] = sl[2];
                ms->me_s[j2] = sl[1]; ms->me_s[j2 + 1u] = sl[3];
                uint64_t xt = ms->va_xn + (uint64_t)tok0 * dim4;
                ms->me_x[j2] = xt; ms->me_x[j2 + 1u] = xt;
                ms->me_y[j2] = ms->va_eh1 + (uint64_t)cur * inter4;
                ms->me_y[j2 + 1u] = ms->va_eh3 + (uint64_t)cur * inter4;
                ms->me_w2[n1] = sl[4]; ms->me_s2[n1] = sl[5];
                ms->me_x2[n1] = ms->va_eha + (uint64_t)cur * inter4;
                ms->me_y2[n1] = ms->va_eo  + (uint64_t)cur * dim4;
                n1++;
            } else {
                P8Job *jb = &p8_by[nt][p8_cnt[nt]++];
                jb->sl = sl; jb->s0 = cur;
                for (int32_t j = 0; j < nt; j++) {
                    int32_t tok = pt[off + j];
                    jb->tc[j] = (uint32_t)tok;
                    ms->me_rw[cur + (uint32_t)j] = pw[off + j];
                    tok_map[tok][tok_cnt[tok]++] = cur + (uint32_t)j;
                }
            }
            cur += (uint32_t)nt;
        }
    }

    typedef struct { uint32_t cnt, o1, n1c, ot1, o2, n2c, ot2; } P8Range;
    P8Range ranges[3];
    uint32_t n_ranges = 0, o1 = 0, ot1 = 0, o2 = 0, ot2 = 0;
    for (uint32_t cnt = 2; cnt <= 4; cnt++) {
        uint32_t nj = p8_cnt[cnt];
        if (!nj) continue;
        ranges[n_ranges++] = (P8Range){ cnt, o1, 2u * nj, ot1, o2, nj, ot2 };
        for (uint32_t ji = 0; ji < nj; ji++) {
            const P8Job *jb = &p8_by[cnt][ji];
            const uint64_t *sl = jb->sl; uint32_t s0 = jb->s0;
            ms->p8_w[o1] = sl[0]; ms->p8_w[o1 + 1u] = sl[2];
            ms->p8_s[o1] = sl[1]; ms->p8_s[o1 + 1u] = sl[3];
            ms->p8_x[o1] = ms->va_xn; ms->p8_x[o1 + 1u] = ms->va_xn;
            ms->p8_y[o1] = ms->va_eh1 + (uint64_t)s0 * inter4;
            ms->p8_y[o1 + 1u] = ms->va_eh3 + (uint64_t)s0 * inter4;
            for (uint32_t j = 0; j < cnt; j++) ms->p8_t[ot1 + j] = jb->tc[j];
            for (uint32_t j = 0; j < cnt; j++) ms->p8_t[ot1 + cnt + j] = jb->tc[j];
            ms->p8_w2[o2] = sl[4]; ms->p8_s2[o2] = sl[5];
            ms->p8_x2[o2] = ms->va_eha + (uint64_t)s0 * inter4;
            ms->p8_y2[o2] = ms->va_eo  + (uint64_t)s0 * dim4;
            for (uint32_t j = 0; j < cnt; j++) ms->p8_t2[ot2 + j] = j;
            o1 += 2u; ot1 += 2u * cnt; o2 += 1u; ot2 += cnt;
        }
    }

    if (cur > 0) {
        if (n1 > 0) {
            struct { uint64_t w, s, x, y; uint32_t rows, k; } a = {
                ms->va_me_w, ms->va_me_s, ms->va_me_x, ms->va_me_y, inter, dim
            };
            if (kfd_launch_raw(q, &ks[0], (inter + 3u) / 4u, 2u * n1, 1u, 128u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
        }
        for (uint32_t ri = 0; ri < n_ranges; ri++) {
            const P8Range *rg = &ranges[ri];
            struct { uint64_t w, s, x, y, t; uint32_t xs, ys, rows; } a = {
                ms->va_p8_w + (uint64_t)rg->o1 * 8u, ms->va_p8_s + (uint64_t)rg->o1 * 8u,
                ms->va_p8_x + (uint64_t)rg->o1 * 8u, ms->va_p8_y + (uint64_t)rg->o1 * 8u,
                ms->va_p8_t + (uint64_t)rg->ot1 * 4u, dim, inter, inter
            };
            if (kfd_launch_raw(q, &ks[2u + (rg->cnt - 2u)], (inter + 31u) / 32u, rg->n1c, 1u, 128u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
        }
        if (kfd_barrier(q) != 0) return -2;
        {
            struct { uint64_t e1, e3, ea, rw; uint32_t inter, lim; } a = {
                ms->va_eh1, ms->va_eh3, ms->va_eha, ms->va_me_rw, inter, lim_bits
            };
            if (kfd_launch_raw(q, &ks[8], (inter + 255u) / 256u, cur, 1u, 256u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
        }
        if (kfd_barrier(q) != 0) return -2;
        if (n1 > 0) {
            struct { uint64_t w, s, x, y; uint32_t rows, k; } a = {
                ms->va_me_w2, ms->va_me_s2, ms->va_me_x2, ms->va_me_y2, dim, inter
            };
            if (kfd_launch_raw(q, &ks[1], (dim + 7u) / 8u, n1, 1u, 128u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
        }
        for (uint32_t ri = 0; ri < n_ranges; ri++) {
            const P8Range *rg = &ranges[ri];
            struct { uint64_t w, s, x, y, t; uint32_t xs, ys, rows; } a = {
                ms->va_p8_w2 + (uint64_t)rg->o2 * 8u, ms->va_p8_s2 + (uint64_t)rg->o2 * 8u,
                ms->va_p8_x2 + (uint64_t)rg->o2 * 8u, ms->va_p8_y2 + (uint64_t)rg->o2 * 8u,
                ms->va_p8_t2 + (uint64_t)rg->ot2 * 4u, inter, dim, dim
            };
            if (kfd_launch_raw(q, &ks[5u + (rg->cnt - 2u)], (dim + 31u) / 32u, rg->n2c, 1u, 128u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
        }
        if (kfd_barrier(q) != 0) return -2;
    }

    for (int32_t bi = 0; bi < B; bi++) {
        ms->tok_cnt[bi] = tok_cnt[bi];
        for (uint32_t j = 0; j < tok_cnt[bi]; j++)
            ms->tok_map[(size_t)bi * 8u + j] = tok_map[bi][j];
    }
    {
        struct { uint64_t sub, eo, tmap, tcnt, tx; uint32_t dim; } a = {
            ms->va_sub, ms->va_eo, ms->va_tok_map, ms->va_tok_cnt, ms->va_tx_bf16, dim
        };
        if (kfd_launch_raw(q, &ks[9], (dim + 511u) / 512u, (uint32_t)B, 1u, 256u, 1u, 1u, &a, sizeof(a)) != 0) return -2;
    }
    return n_own;
}

/* AVX2-vectorizable Engram E4M3*E8M0 dequantization (replaces K Python NumPy reshapes & allocs) */
void c_engram_deq_f32(const uint8_t *rows, const uint8_t *es,
                      const float *e4m3_lut, const float *exp2_lut,
                      float *out, int32_t K) {
    for (int32_t ti = 0; ti < K; ti++) {
        const uint8_t *r = rows + (size_t)ti * 6144u;
        const uint8_t *s = es   + (size_t)ti * 192u;
        float *o         = out  + (size_t)ti * 6144u;
        for (int32_t h = 0; h < 192; h++) {
            float sc = exp2_lut[s[h]];
            const uint8_t *rh = r + (size_t)h * 32u;
            float *oh         = o + (size_t)h * 32u;
            for (int32_t j = 0; j < 32; j++)
                oh[j] = e4m3_lut[rh[j]] * sc;
        }
    }
}

/* AVX2-vectorizable Engram BF16 pair -> F32 unpack directly into GPU eng_kv (0 temp arrays!) */
void c_engram_unpack_bf16_pair(const uint16_t *lo, const uint16_t *hi,
                               uint32_t *out_u32, int32_t K,
                               int32_t stride_bf, int32_t en, int32_t en1) {
    int32_t tot = en + en1;
    for (int32_t ti = 0; ti < K; ti++) {
        const uint16_t *lp = lo + (size_t)ti * (size_t)stride_bf;
        const uint16_t *hp = hi + (size_t)ti * (size_t)stride_bf;
        uint32_t *op = out_u32 + (size_t)ti * (size_t)tot;
        for (int32_t j = 0; j < en; j++)  op[j] = ((uint32_t)lp[j]) << 16;
        for (int32_t j = 0; j < en1; j++) op[en + j] = ((uint32_t)hp[j]) << 16;
    }
}
