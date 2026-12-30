#include "Fuse.h"
// Kernel widths in sensor pixels (flat areas, edges), stretch along lines and noise tolerance, chosen on simulated bursts.
static const float KW = 0.85f, KS = 0.36f, KA = 1.8f, KN = 0.5f;
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline int clampi(int v, int a, int b) { return v < a ? a : (v > b ? b : v); }
static inline float clampf(float v, float a, float b) { return v < a ? a : (v > b ? b : v); }
static inline float sample(const FuseFrame *f, int x, int y) {
    int c = (x & 1) + 2 * (y & 1);
    return ((float)f->raw[y * f->stride + x] - f->black[c]) * f->gain[c];
}
/// 0 red, 1 green, 2 blue
static inline int colour(const FuseFrame *f, int x, int y) {
    int c = ((x & 1) + 2 * (y & 1)) ^ f->red;
    return c == 0 ? 0 : (c == 3 ? 2 : 1);
}

void FuseCells(const FuseFrame *f, FuseWindow win, float *rgb) {
    for (int y = 0; y < win.h; y++) for (int x = 0; x < win.w; x++) {
        int sx = clampi(win.x + x, 0, f->width / 2 - 1) * 2, sy = clampi(win.y + y, 0, f->height / 2 - 1) * 2;
        float v[3] = { 0, 0, 0 };
        for (int k = 0; k < 4; k++) v[colour(f, k & 1, k >> 1)] += sample(f, sx + (k & 1), sy + (k >> 1));
        float *o = rgb + (y * win.w + x) * 3;
        o[0] = v[0]; o[1] = v[1] * 0.5f; o[2] = v[2];
    }
}

static int byValue(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
void FuseNoise(const FuseFrame *f, FuseWindow win, float *slope, float *floor_) {
    enum { bins = 24 };
    int most = win.w * win.h, count[bins] = { 0 };
    float *all = malloc(sizeof(float) * (size_t)most * bins / 4), sum[bins] = { 0 };
    int room = most / 4;
    for (int y = 0; y < win.h; y++) for (int x = 0; x < win.w; x++) {
        int sx = clampi(win.x + x, 1, f->width / 2 - 2) * 2, sy = clampi(win.y + y, 1, f->height / 2 - 2) * 2;
        // The two greens of a cell see almost the same; second differences leave the gradients out.
        int gx = (f->red == 0 || f->red == 3) ? 1 : 0;
        float g1 = sample(f, sx + gx, sy), g2 = sample(f, sx + 1 - gx, sy + 1);
        float g3 = sample(f, sx + gx, sy + 2), g4 = sample(f, sx + 1 - gx, sy - 1);
        float mean = (g1 + g2 + g3 + g4) * 0.25f, d = fabsf(g1 + g3 - g2 - g4) * 0.5f;      // variance equals that of one sample
        if (mean > 0.9f) continue;
        int b = clampi((int)(sqrtf(fmaxf(mean, 0)) * bins), 0, bins - 1);
        if (count[b] < room) { all[b * room + count[b]++] = d; sum[b] += mean; }
    }
    double s = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int b = 0; b < bins; b++) if (count[b] > 60) {
        qsort(all + b * room, count[b], sizeof(float), byValue);
        double sd = all[b * room + count[b] / 8] / 0.1573, x = sum[b] / count[b], v = sd * sd;     // the quietest eighth: texture is not noise
        if (v < 1e-9) continue;                 // clipped or drawn, not measured
        double w = count[b] / ((x + 0.02) * (x + 0.02));
        s += w; sx += w * x; sy += w * v; sxx += w * x * x; sxy += w * x * v;
    }
    free(all);
    double det = s * sxx - sx * sx, a = det > 1e-12 * s * s ? (s * sxy - sx * sy) / det : 0, b = s > 0 ? (sy - a * sx) / s : 1e-5;
    if (a < 0) { a = 0; b = s > 0 ? sy / s : 1e-5; }
    *slope = (float)a; *floor_ = (float)fmax(b, 1e-7);
}

/// 3x3 mean and variance per colour.
static void local(const float *p, int w, int h, float *mean, float *var) {
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) for (int c = 0; c < 3; c++) {
        float s = 0, q = 0;
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            float v = p[(clampi(y + j, 0, h - 1) * w + clampi(x + i, 0, w - 1)) * 3 + c];
            s += v; q += v * v;
        }
        s /= 9; mean[(y * w + x) * 3 + c] = s;
        if (var) var[(y * w + x) * 3 + c] = fmaxf(0, q / 9 - s * s);
    }
}
void FuseTrust(const float *base, const float *frame, FuseMap m, int w, int h, float slope, float floor_, float *trust) {
    size_t n = (size_t)w * h;
    float *a = malloc(n * 12), *av = malloc(n * 12), *b = malloc(n * 12), *raw = malloc(n * 4);
    local(base, w, h, a, av); local(frame, w, h, b, 0);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        float px = (x + 0.5f) * 2 - w, py = (y + 0.5f) * 2 - h;
        float u = (m.a * px + m.b * py + m.c + w) * 0.5f - 0.5f, v = (m.d * px + m.e * py + m.f + h) * 0.5f - 0.5f;
        float r = 0;
        if (u >= 0 && v >= 0 && u < w - 1 && v < h - 1) {
            int iu = (int)u, iv = (int)v;
            float fu = u - iu, fv = v - iv, d = 0;
            for (int c = 0; c < 3; c++) {
                const float *q = b + (iv * w + iu) * 3 + c;
                float s = (q[0] * (1 - fu) + q[3] * fu) * (1 - fv) + (q[w * 3] * (1 - fu) + q[w * 3 + 3] * fu) * fv;
                float mean = a[(y * w + x) * 3 + c], e = s - mean;
                float noise = (slope * fmaxf(mean, 0) + floor_) * (c == 1 ? 0.5f : 1.0f);
                // Texture shifts by a fraction of a cell between frames, that is not a difference.
                d += e * e / (noise * 0.25f + av[(y * w + x) * 3 + c] * 0.35f + 1e-9f);
            }
            r = clampf(1.6f * expf(-d / 9) - 0.15f, 0, 1);
        }
        raw[y * w + x] = r;
    }
    // One bad cell spoils its neighbours: smallest of 3x3.
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        float r = 1;
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) r = fminf(r, raw[clampi(y + j, 0, h - 1) * w + clampi(x + i, 0, w - 1)]);
        trust[y * w + x] = r;
    }
    free(a); free(av); free(b); free(raw);
}

void FuseKernels(const float *base, int w, int h, float slope, float floor_, int frames, float *k) {
    size_t n = (size_t)w * h;
    float *t = malloc(n * 12);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        #define L(i, j) ({ const float *q = base + (clampi(y + (j), 0, h - 1) * w + clampi(x + (i), 0, w - 1)) * 3; (q[0] + 2 * q[1] + q[2]) * 0.25f; })
        float gx = (L(1, 0) - L(-1, 0)) * 0.5f, gy = (L(0, 1) - L(0, -1)) * 0.5f;
        #undef L
        float *o = t + (y * w + x) * 3;
        o[0] = gx * gx; o[1] = gx * gy; o[2] = gy * gy;
    }
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        float xx = 0, xy = 0, yy = 0, s = 0;
        for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) {
            const float *q = t + (clampi(y + j, 0, h - 1) * w + clampi(x + i, 0, w - 1)) * 3;
            float g = (3 - abs(i)) * (3 - abs(j));
            s += g; xx += g * q[0]; xy += g * q[1]; yy += g * q[2];
        }
        xx /= s; xy /= s; yy /= s;
        const float *q = base + (y * w + x) * 3;
        float light = fmaxf(0, (q[0] + 2 * q[1] + q[2]) * 0.25f), noise = (slope * light + floor_) * 0.25f * 0.5f;    // of one gradient
        float mid = (xx + yy) * 0.5f, off = sqrtf((xx - yy) * (xx - yy) * 0.25f + xy * xy);
        float l1 = fmaxf(0, mid + off - noise), l2 = fmaxf(0, mid - off - noise);
        float vx = xy, vy = mid + off - xx;                        // direction of the strongest change
        if (fabsf(vx) + fabsf(vy) < 1e-12f) { vx = xx >= yy ? 1 : 0; vy = 1 - vx; }
        float len = sqrtf(vx * vx + vy * vy); vx /= len; vy /= len;
        float seen = l1 / (l1 + KN * noise), line = (l1 - l2) / (l1 + l2 + noise);
        // Widths in sensor pixels: flat areas gather wide, across an edge narrow, along it longer.
        float few = clampf(sqrtf(8.0f / frames), 0.8f, 1.8f);
        float wide = KW * few, sharp = KS * clampf(few, 0.95f, 1.5f);
        float across = wide + (sharp - wide) * seen, along = across + (fminf(1.5f, KA * across) - across) * clampf(line, 0, 1) * seen;
        if (along < across) along = across;
        float ia = 1 / (across * across), il = 1 / (along * along);
        float *o = k + (y * w + x) * 3;
        o[0] = ia * vx * vx + il * vy * vy; o[1] = (ia - il) * vx * vy; o[2] = ia * vy * vy + il * vx * vx;
    }
    free(t);
}

static inline void bilinear3(const float *p, int w, int h, float x, float y, float *o) {
    x = clampf(x, 0, w - 1.001f); y = clampf(y, 0, h - 1.001f);
    int ix = (int)x, iy = (int)y; float fx = x - ix, fy = y - iy;
    const float *q = p + (iy * w + ix) * 3, *r = q + w * 3;
    for (int c = 0; c < 3; c++) o[c] = (q[c] * (1 - fx) + q[c + 3] * fx) * (1 - fy) + (r[c] * (1 - fx) + r[c + 3] * fx) * fy;
}
void FuseRows(const FuseFrame *frames, const FuseMap *maps, const float * const *trust, const float *weight, int count,
              FuseWindow win, const float *kernels, const float *cells, float scale, int width, int height, int from, int to, float *out) {
    enum { steps = 512 };
    float table[steps + 1];
    for (int i = 0; i <= steps; i++) table[i] = expf(-0.5f * i * 10.0f / steps);
    float cx = win.x * 2 + win.w, cy = win.y * 2 + win.h;           // window centre on the sensor, pixel edges at integers
    for (int oy = from; oy < to; oy++) for (int ox = 0; ox < width; ox++) {
        float px = (ox + 0.5f - width * 0.5f) / scale, py = (oy + 0.5f - height * 0.5f) / scale;
        float gx = (px + win.w) * 0.5f - 0.5f, gy = (py + win.h) * 0.5f - 0.5f;
        float k[3], sum[3] = { 0, 0, 0 }, total[3] = { 0, 0, 0 };
        bilinear3(kernels, win.w, win.h, gx, gy, k);
        for (int n = 0; n < count; n++) {
            float t = weight[n];
            if (trust[n]) {
                float x = clampf(gx, 0, win.w - 1.001f), y = clampf(gy, 0, win.h - 1.001f);
                int ix = (int)x, iy = (int)y; float fx = x - ix, fy = y - iy;
                const float *q = trust[n] + iy * win.w + ix;
                t *= (q[0] * (1 - fx) + q[1] * fx) * (1 - fy) + (q[win.w] * (1 - fx) + q[win.w + 1] * fx) * fy;
            }
            if (t < 0.01f) continue;
            const FuseFrame *f = frames + n; const FuseMap *m = maps + n;
            float sx = m->a * px + m->b * py + m->c + cx - 0.5f, sy = m->d * px + m->e * py + m->f + cy - 0.5f;
            int ix = (int)floorf(sx + 0.5f), iy = (int)floorf(sy + 0.5f);
            if (ix < 2 || iy < 2 || ix >= f->width - 2 || iy >= f->height - 2) continue;
            for (int y = iy - 2; y <= iy + 2; y++) for (int x = ix - 2; x <= ix + 2; x++) {
                float dx = x - sx, dy = y - sy, q = (k[0] * dx * dx + 2 * k[1] * dx * dy + k[2] * dy * dy) * (steps / 10.0f);
                if (q >= steps) continue;
                float g = table[(int)q] * t;
                int c = colour(f, x, y);
                sum[c] += g * sample(f, x, y); total[c] += g;
            }
        }
        float low[3], *o = out + ((size_t)oy * width + ox) * 3;
        bilinear3(cells, win.w, win.h, gx, gy, low);
        for (int c = 0; c < 3; c++) o[c] = (sum[c] + 0.02f * low[c]) / (total[c] + 0.02f);
    }
}

static void box(float *p, float *t, int w, int h, int r) {
    float n = 1.0f / (2 * r + 1);
    for (int y = 0; y < h; y++) {
        float *s = p + (size_t)y * w, *d = t + (size_t)y * w; double a = 0;
        for (int i = -r; i <= r; i++) a += s[clampi(i, 0, w - 1)];
        for (int x = 0; x < w; x++) { d[x] = (float)a * n; a += s[clampi(x + r + 1, 0, w - 1)] - s[clampi(x - r, 0, w - 1)]; }
    }
    double *a = calloc(w, sizeof(double));
    for (int i = -r; i <= r; i++) { float *s = t + (size_t)clampi(i, 0, h - 1) * w; for (int x = 0; x < w; x++) a[x] += s[x]; }
    for (int y = 0; y < h; y++) {
        float *u = t + (size_t)clampi(y + r + 1, 0, h - 1) * w, *v = t + (size_t)clampi(y - r, 0, h - 1) * w, *d = p + (size_t)y * w;
        for (int x = 0; x < w; x++) { d[x] = (float)a[x] * n; a[x] += u[x] - v[x]; }
    }
    free(a);
}
void FuseColour(float *rgb, int w, int h, int r, float slope, float floor_) {
    // Guided filter: colour differences follow the brightness and nothing else.
    size_t n = (size_t)w * h;
    float *g = malloc(n * 4), *mg = malloc(n * 4), *gg = malloc(n * 4), *c = malloc(n * 4), *mc = malloc(n * 4), *gc = malloc(n * 4), *t = malloc(n * 4);
    for (size_t i = 0; i < n; i++) { g[i] = (rgb[i * 3] + 2 * rgb[i * 3 + 1] + rgb[i * 3 + 2]) * 0.25f; mg[i] = g[i]; gg[i] = g[i] * g[i]; }
    box(mg, t, w, h, r); box(gg, t, w, h, r);
    for (int k = 0; k < 3; k += 2) {
        for (size_t i = 0; i < n; i++) { c[i] = rgb[i * 3 + k] - rgb[i * 3 + 1]; mc[i] = c[i]; gc[i] = c[i] * g[i]; }
        box(mc, t, w, h, r); box(gc, t, w, h, r);
        for (size_t i = 0; i < n; i++) {
            float v = gg[i] - mg[i] * mg[i], e = slope * fmaxf(mg[i], 0) + floor_;
            float a = (gc[i] - mg[i] * mc[i]) / (fmaxf(v, 0) + e);
            gc[i] = a; mc[i] -= a * mg[i];
        }
        box(mc, t, w, h, r); box(gc, t, w, h, r);
        for (size_t i = 0; i < n; i++) c[i] = gc[i] * g[i] + mc[i];
        if (k == 0) for (size_t i = 0; i < n; i++) { float y = g[i]; rgb[i * 3] = c[i]; gg[i] = gg[i]; (void)y; }
        else for (size_t i = 0; i < n; i++) {
            // y = (r + 2g + b) / 4 with r = g + cr, b = g + cb
            float cr = rgb[i * 3], cb = c[i], green = g[i] - (cr + cb) * 0.25f;
            rgb[i * 3] = green + cr; rgb[i * 3 + 1] = green; rgb[i * 3 + 2] = green + cb;
        }
    }
    free(g); free(mg); free(gg); free(c); free(mc); free(gc); free(t);
}

void FuseSharpen(float *rgb, int w, int h, float amount, float slope, float floor_) {
    size_t n = (size_t)w * h;
    float *g = malloc(n * 4), *l = malloc(n * 4), *d = malloc(n * 4), *t = malloc(n * 4);
    for (size_t i = 0; i < n; i++) g[i] = (rgb[i * 3] + 2 * rgb[i * 3 + 1] + rgb[i * 3 + 2]) * 0.25f;
    static const float k[4] = { 0.4990f, 0.2284f, 0.0219f, 0.0002f };        // gaussian, sigma 0.8
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        const float *q = g + (size_t)y * w; float v = k[0] * q[x];
        for (int i = 1; i < 4; i++) v += k[i] * (q[clampi(x - i, 0, w - 1)] + q[clampi(x + i, 0, w - 1)]);
        t[(size_t)y * w + x] = v;
    }
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        float v = k[0] * t[(size_t)y * w + x];
        for (int i = 1; i < 4; i++) v += k[i] * (t[(size_t)clampi(y - i, 0, h - 1) * w + x] + t[(size_t)clampi(y + i, 0, h - 1) * w + x]);
        l[(size_t)y * w + x] = v;
    }
    for (size_t i = 0; i < n; i++) { g[i] -= l[i]; d[i] = g[i] * g[i]; }
    box(d, t, w, h, 2);
    for (size_t i = 0; i < n; i++) {
        // What the noise alone would leave here is not detail.
        float noise = (slope * fmaxf(l[i], 0) + floor_) * 0.06f, seen = fmaxf(0, d[i] - noise) / (d[i] + 1e-12f), a = amount * seen * g[i];
        for (int c = 0; c < 3; c++) {
            float v = rgb[i * 3 + c];
            rgb[i * 3 + c] = v + a * (l[i] > 1e-4f ? clampf(v / (l[i] + g[i] + 1e-4f), 0.3f, 1.6f) : 1);
        }
    }
    free(g); free(l); free(d); free(t);
}

// MARK: matching and merging for the viewfinder

void MatchShift(const float *r, int rw, int rh, const float *f, int fw, int fh, int reach, int *bx, int *by, float *score) {
    *bx = *by = 0; *score = -1;
    for (int dy = -reach; dy <= reach; dy++) for (int dx = -reach; dx <= reach; dx++) {
        int x0 = dx < 0 ? -dx : 0, x1 = rw < fw - dx ? rw : fw - dx, y0 = dy < 0 ? -dy : 0, y1 = rh < fh - dy ? rh : fh - dy;
        float rf = 0, rr = 0, ff = 0;
        for (int y = y0; y < y1; y++) {
            const float *p = r + y * rw, *q = f + (y + dy) * fw + dx;
            for (int x = x0; x < x1; x++) { rf += p[x] * q[x]; rr += p[x] * p[x]; ff += q[x] * q[x]; }
        }
        float s = rf / sqrtf(fmaxf(rr * ff, 1e-12f));
        if (s > *score) { *score = s; *bx = dx; *by = dy; }
    }
}
void MatchCosts(const float *r, int rw, const float *f, int fw, int half, float *cost) {
    for (int k = 0; k < 49; k++) {
        float s = 0;
        for (int y = -half; y < half; y++) {
            const float *p = r + y * rw - half, *q = f + (y + k / 7 - 3) * fw + k % 7 - 3 - half;
            for (int x = 0; x < 2 * half; x++) { float d = p[x] - q[x]; s += d * d; }
        }
        cost[k] = s;
    }
}
float MatchScore(const float *r, const float *f, int w, int h, FuseMap m) {
    float cx = w * 0.5f, cy = h * 0.5f, rf = 0, rr = 0, ff = 0;
    int n = 0;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        float u = m.a * (x - cx) + m.b * (y - cy) + m.c + cx, v = m.d * (x - cx) + m.e * (y - cy) + m.f + cy;
        if (!(u >= 0 && v >= 0 && u < w - 1.001f && v < h - 1.001f)) continue;
        int ix = (int)u, iy = (int)v; float a = u - ix, b = v - iy; const float *q = f + iy * w + ix;
        float s = (q[0] * (1 - a) + q[1] * a) * (1 - b) + (q[w] * (1 - a) + q[w + 1] * a) * b, p = r[y * w + x];
        rf += p * s; rr += p * p; ff += s * s; n++;
    }
    return n < w * h / 4 ? 0 : rf / sqrtf(fmaxf(rr * ff, 1e-12f));
}
static inline void cubic4(float t, float *w) {
    float t2 = t * t, t3 = t2 * t;
    w[0] = -0.5f * t3 + t2 - 0.5f * t; w[1] = 1.5f * t3 - 2.5f * t2 + 1; w[2] = -1.5f * t3 + 2 * t2 + 0.5f * t; w[3] = 0.5f * t3 - 0.5f * t2;
}
float StackPart(const uint8_t *now, const uint8_t *old, int w, int h, FuseMap m, float *out) {
    size_t n = (size_t)w * h;
    float *diff = malloc(sizeof(float) * n), *tmp = malloc(sizeof(float) * n), cx = w * 0.5f, cy = h * 0.5f;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        size_t i = (size_t)y * w + x;
        float u = m.a * (x - cx) + m.b * (y - cy) + m.c + cx, v = m.d * (x - cx) + m.e * (y - cy) + m.f + cy, *o = out + i * 4;
        if (!(u >= 1 && v >= 1 && u < w - 2 && v < h - 2)) { o[0] = o[1] = o[2] = o[3] = 0; diff[i] = 0; continue; }
        int ix = (int)u, iy = (int)v; float wx[4], wy[4], c[4] = { 0 };
        cubic4(u - ix, wx); cubic4(v - iy, wy);
        const uint8_t *s = old + ((size_t)(iy - 1) * w + ix - 1) * 4;
        for (int j = 0; j < 4; j++) {
            float row[4] = { 0 };
            for (int k = 0; k < 4; k++) for (int q = 0; q < 4; q++) row[q] += wx[k] * s[((size_t)j * w + k) * 4 + q];
            for (int q = 0; q < 4; q++) c[q] += wy[j] * row[q];
        }
        o[0] = c[0]; o[1] = c[1]; o[2] = c[2]; o[3] = 1;
        diff[i] = 0.3f * (c[0] - now[i * 4]) + 0.59f * (c[1] - now[i * 4 + 1]) + 0.11f * (c[2] - now[i * 4 + 2]);
    }
    // 5x5 mean: noise shrinks, a displaced edge does not.
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        float s = 0; const float *p = diff + (size_t)y * w;
        if (x >= 2 && x < w - 2) s = p[x - 2] + p[x - 1] + p[x] + p[x + 1] + p[x + 2]; else for (int k = -2; k <= 2; k++) s += p[clampi(x + k, 0, w - 1)];
        tmp[(size_t)y * w + x] = s * 0.2f;
    }
    for (int y = 0; y < h; y++) {
        const float *a = tmp + (size_t)clampi(y - 2, 0, h - 1) * w, *b = tmp + (size_t)clampi(y - 1, 0, h - 1) * w, *c = tmp + (size_t)y * w,
                    *d = tmp + (size_t)clampi(y + 1, 0, h - 1) * w, *e = tmp + (size_t)clampi(y + 2, 0, h - 1) * w;
        for (int x = 0; x < w; x++) diff[(size_t)y * w + x] = fabsf(a[x] + b[x] + c[x] + d[x] + e[x]) * 0.2f;
    }
    // Noise is read off the quiet third. The median grows with a bad match and would let its ghosts through.
    size_t some = 0;
    for (size_t i = 0; i < n; i += 31) if (out[i * 4 + 3] > 0) tmp[some++] = diff[i];
    float mean = 0;
    if (some > 50) {
        qsort(tmp, some, sizeof(float), byValue);
        float usual = clampf(tmp[some * 3 / 10] * 1.75f, 0.8f, 3);
        for (size_t i = 0; i < n; i++) {
            float *o = out + i * 4, t = o[3] * clampf((4.5f - diff[i] / usual) * 0.5f, 0, 1);
            o[0] *= t; o[1] *= t; o[2] *= t; o[3] = t; mean += t;
        }
    } else memset(out, 0, sizeof(float) * n * 4);
    free(diff); free(tmp);
    return mean / n;
}
void PlainRows(const float *base, const float *trust, int w, int h, int from, int to, uint8_t *big) {
    int W = w * 4;
    for (int y = from; y < to; y++) {
        float v = (y + 0.5f) * 0.25f - 0.5f, wy[4]; int iy = (int)floorf(v); cubic4(v - iy, wy); float b = v - iy;
        const float *rows[4]; for (int j = 0; j < 4; j++) rows[j] = base + (size_t)clampi(iy + j - 1, 0, h - 1) * w * 3;
        const float *t0 = trust + (size_t)clampi(iy, 0, h - 1) * w, *t1 = trust + (size_t)clampi(iy + 1, 0, h - 1) * w;
        for (int x = 0; x < W; x++) {
            float u = (x + 0.5f) * 0.25f - 0.5f; int ix = (int)floorf(u), l = clampi(ix, 0, w - 1), r = clampi(ix + 1, 0, w - 1); float a = u - ix;
            float t = (t0[l] * (1 - a) + t0[r] * a) * (1 - b) + (t1[l] * (1 - a) + t1[r] * a) * b;
            if (t > 0.98f) continue;
            float wx[4], c[3] = { 0 }; cubic4(a, wx);
            for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++) { const float *p = rows[j] + clampi(ix + k - 1, 0, w - 1) * 3; float g = wy[j] * wx[k]; c[0] += g * p[0]; c[1] += g * p[1]; c[2] += g * p[2]; }
            uint8_t *o = big + ((size_t)y * W + x) * 4;
            for (int q = 0; q < 3; q++) o[q] = (uint8_t)(clampf(c[q] + t * (o[q] - c[q]), 0, 255) + 0.5f);
        }
    }
}
void LightReduce(const uint8_t *s, int sw, int sh, int stride, float *out, int w, int h) {
    int x4[4096], n = w * 4 > 4096 ? 4096 : w * 4;
    for (int i = 0; i < n; i++) x4[i] = clampi((int)((i + 0.5f) * sw / (w * 4)), 0, sw - 1);
    for (int y = 0; y < h; y++) {
        float *o = out + (size_t)y * w;
        for (int x = 0; x < w; x++) o[x] = 0;
        for (int j = 0; j < 4; j++) {
            const uint8_t *p = s + (size_t)clampi((int)((y * 4 + j + 0.5f) * sh / (h * 4)), 0, sh - 1) * stride;
            for (int x = 0; x < w && x * 4 + 3 < n; x++) o[x] += (p[x4[x * 4]] + p[x4[x * 4 + 1]] + p[x4[x * 4 + 2]] + p[x4[x * 4 + 3]]) * 0.0625f;
        }
    }
}
