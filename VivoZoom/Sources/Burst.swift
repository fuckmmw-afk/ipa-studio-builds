import Foundation

/// Merges a handheld burst onto the photo: every frame is aligned with an affine warp, what moved is left out,
/// the rest is averaged. Noise falls with the square root of the count and real texture comes out of it.
enum Burst {
    struct Report { var used = 0; var weight = 0.0; var shift = 0.0 }

    struct Gray {
        let w: Int, h: Int
        var p: [Float]
        init(_ w: Int, _ h: Int) { self.w = w; self.h = h; p = [Float](repeating: 0, count: w * h) }
        init(rgba s: UnsafePointer<UInt8>, _ w: Int, _ h: Int) {
            self.init(w, h)
            p.withUnsafeMutableBufferPointer { d in
                for i in 0..<w * h { d[i] = 0.3 * Float(s[i * 4]) + 0.59 * Float(s[i * 4 + 1]) + 0.11 * Float(s[i * 4 + 2]) }
            }
        }
        func half() -> Gray {
            var o = Gray(w / 2, h / 2)
            let ow = o.w, oh = o.h
            p.withUnsafeBufferPointer { s in o.p.withUnsafeMutableBufferPointer { d in
                for y in 0..<oh { for x in 0..<ow {
                    let i = y * 2 * w + x * 2
                    d[y * ow + x] = (s[i] + s[i + 1] + s[i + w] + s[i + w + 1]) * 0.25
                } }
            } }
            return o
        }
        /// Box blur, edges clamped.
        func box(_ r: Int) -> Gray {
            var t = Gray(w, h), o = Gray(w, h)
            let n = 1 / Float(2 * r + 1)
            p.withUnsafeBufferPointer { s in t.p.withUnsafeMutableBufferPointer { d in
                for y in 0..<h {
                    let row = y * w
                    var sum: Float = 0
                    for k in -r...r { sum += s[row + min(w - 1, max(0, k))] }
                    for x in 0..<w {
                        d[row + x] = sum * n
                        sum += s[row + min(w - 1, x + r + 1)] - s[row + max(0, x - r)]
                    }
                }
            } }
            var sums = [Float](repeating: 0, count: w)
            t.p.withUnsafeBufferPointer { s in o.p.withUnsafeMutableBufferPointer { d in sums.withUnsafeMutableBufferPointer { a in
                for k in -r...r { let q = min(h - 1, max(0, k)) * w; for x in 0..<w { a[x] += s[q + x] } }
                for y in 0..<h {
                    let add = min(h - 1, y + r + 1) * w, sub = max(0, y - r) * w, row = y * w
                    for x in 0..<w { d[row + x] = a[x] * n; a[x] += s[add + x] - s[sub + x] }
                }
            } } }
            return o
        }
        /// Structure without the brightness: the photo and the frames are toned differently.
        func band() -> Gray {
            var a = box(1)
            let b = box(8)
            for i in 0..<a.p.count { a.p[i] -= b.p[i] }
            return a
        }
    }

    /// Maps photo coordinates, relative to the centre, to frame coordinates.
    struct Affine {
        var a = 1.0, b = 0.0, c = 0.0, d = 0.0, e = 1.0, f = 0.0
        func at(_ x: Double, _ y: Double) -> (Double, Double) { (a * x + b * y + c, d * x + e * y + f) }
        var inverse: Affine {
            let k = 1 / (a * e - b * d)
            return Affine(a: e * k, b: -b * k, c: (b * f - e * c) * k, d: -d * k, e: a * k, f: (d * c - a * f) * k)
        }
        /// First `m`, then this one.
        func after(_ m: Affine) -> Affine {
            Affine(a: a * m.a + b * m.d, b: a * m.b + b * m.e, c: a * m.c + b * m.f + c,
                   d: d * m.a + e * m.d, e: d * m.b + e * m.e, f: d * m.c + e * m.f + f)
        }
    }

    static func pyramid(_ g: Gray) -> [Gray] {
        var all = [g]
        while max(all.last!.w, all.last!.h) > 180 { all.append(all.last!.half()) }
        return all.map { $0.band() }
    }

    /// Whole-image shift at the coarsest level by normalised correlation.
    private static func coarse(_ r: Gray, _ f: Gray, _ limit: Int) -> (Int, Int, Double) {
        let reach = min(limit, max(r.w, r.h) / 5)
        var best = (0, 0, -1.0)
        for dy in -reach...reach { for dx in -reach...reach {
            var rf: Float = 0, rr: Float = 0, ff: Float = 0
            for y in max(0, -dy)..<min(r.h, f.h - dy) {
                for x in max(0, -dx)..<min(r.w, f.w - dx) {
                    let p = r.p[y * r.w + x], q = f.p[(y + dy) * f.w + x + dx]
                    rf += p * q; rr += p * p; ff += q * q
                }
            }
            let s = Double(rf / (rr * ff).squareRoot().clamped(1e-6))
            if s > best.2 { best = (dx, dy, s) }
        } }
        return best
    }

    static func align(_ r: [Gray], _ f: [Gray], reach limit: Int = .max) -> Affine? {
        let top = r.count - 1
        let start = coarse(r[top], f[top], limit)
        guard start.2 > 0.2 else { return nil }
        var m = Affine()
        m.c = Double(start.0); m.f = Double(start.1)
        for level in stride(from: top, through: 0, by: -1) {
            if level < top { m.c *= 2; m.f *= 2 }
            let R = r[level], F = f[level]
            let cx = Double(R.w) / 2, cy = Double(R.h) / 2
            let half = level == top ? 8 : 16, reach = 3
            let nx = min(20, (R.w - 2 * half) / half), ny = min(15, (R.h - 2 * half) / half)
            guard nx > 2, ny > 2 else { continue }
            var pts: [(x: Double, y: Double, u: Double, v: Double, w: Double)] = []
            R.p.withUnsafeBufferPointer { rp in F.p.withUnsafeBufferPointer { fp in
                var cost = [Float](repeating: 0, count: 49)
                for j in 0..<ny { for i in 0..<nx {
                    let x0 = half + i * (R.w - 2 * half) / (nx - 1), y0 = half + j * (R.h - 2 * half) / (ny - 1)
                    let guess = m.at(Double(x0) - cx, Double(y0) - cy)
                    let gx = Int((guess.0 + cx).rounded()), gy = Int((guess.1 + cy).rounded())
                    guard gx - half - reach >= 0, gy - half - reach >= 0, gx + half + reach < F.w, gy + half + reach < F.h else { continue }
                    var energy: Float = 0
                    for y in -half..<half { for x in -half..<half { let p = rp[(y0 + y) * R.w + x0 + x]; energy += p * p } }
                    var low = Float.infinity, at = 0
                    for k in 0..<49 {
                        let dx = k % 7 - 3, dy = k / 7 - 3
                        var s: Float = 0
                        for y in -half..<half {
                            let a = (y0 + y) * R.w + x0, b = (gy + dy + y) * F.w + gx + dx
                            for x in -half..<half { let q = rp[a + x] - fp[b + x]; s += q * q }
                        }
                        cost[k] = s
                        if s < low { low = s; at = k }
                    }
                    let kx = at % 7, ky = at / 7
                    // A match on the border of the search is not a match.
                    guard kx > 0, kx < 6, ky > 0, ky < 6 else { continue }
                    let l = cost[at - 1], rr = cost[at + 1], u = cost[at - 7], d = cost[at + 7]
                    let hx = l + rr - 2 * low, hy = u + d - 2 * low
                    guard hx > 0, hy > 0 else { continue }
                    let sx = Double((l - rr) / (2 * hx)), sy = Double((u - d) / (2 * hy))
                    // Curvature in the flatter direction: flat areas and lone edges say little.
                    let trust = Double(min(hx, hy) / (low + 1)) * Double(energy.squareRoot())
                    pts.append((Double(x0) - cx, Double(y0) - cy, Double(gx + kx - 3) + sx - cx, Double(gy + ky - 3) + sy - cy, trust))
                } }
            } }
            if let better = fit(pts, from: m, full: pts.count >= 24) { m = better }
        }
        // A handheld burst cannot zoom or turn much; such a warp means a false match.
        guard abs(m.a - 1) < 0.03, abs(m.e - 1) < 0.03, abs(m.b) < 0.05, abs(m.d) < 0.05 else { return nil }
        return m
    }

    /// Gauss-Newton over the whole picture: block matching leaves a few tenths of a pixel, merging RAW needs less.
    static func refine(_ r: Gray, _ f: Gray, _ start: Affine) -> Affine {
        var m = start
        let cx = Double(r.w) / 2, cy = Double(r.h) / 2
        for _ in 0..<4 {
            var s = [[Double]](repeating: [Double](repeating: 0, count: 7), count: 6), limit = 0.0
            r.p.withUnsafeBufferPointer { rp in f.p.withUnsafeBufferPointer { fp in
                func at(_ x: Double, _ y: Double) -> (v: Double, dx: Double, dy: Double)? {
                    guard x >= 1, y >= 1, x < Double(f.w - 3), y < Double(f.h - 3) else { return nil }
                    let ix = Int(x), iy = Int(y), i = iy * f.w + ix
                    let wx = cubic(Float(x - Double(ix))), wy = cubic(Float(y - Double(iy)))
                    func row(_ j: Int) -> Float { let q = i + j * f.w; return wx[0] * fp[q - 1] + wx[1] * fp[q] + wx[2] * fp[q + 1] + wx[3] * fp[q + 2] }
                    let a = Float(x - Double(ix)), b = Float(y - Double(iy)), w = f.w
                    let v = wy[0] * row(-1) + wy[1] * row(0) + wy[2] * row(1) + wy[3] * row(2)
                    func gx(_ q: Int) -> Float { (fp[q + 1] - fp[q - 1]) * 0.5 }
                    func gy(_ q: Int) -> Float { (fp[q + w] - fp[q - w]) * 0.5 }
                    let dx = (gx(i) * (1 - a) + gx(i + 1) * a) * (1 - b) + (gx(i + w) * (1 - a) + gx(i + w + 1) * a) * b
                    let dy = (gy(i) * (1 - a) + gy(i + 1) * a) * (1 - b) + (gy(i + w) * (1 - a) + gy(i + w + 1) * a) * b
                    return (Double(v), Double(dx), Double(dy))
                }
                var gaps = [Double]()
                for y in stride(from: 8, to: r.h - 8, by: 11) { for x in stride(from: 8, to: r.w - 8, by: 11) {
                    let q = m.at(Double(x) - cx, Double(y) - cy)
                    if let p = at(q.0 + cx, q.1 + cy) { gaps.append(abs(p.v - Double(rp[y * r.w + x]))) }
                } }
                guard gaps.count > 50 else { return }
                gaps.sort()
                limit = max(0.5, 4 * gaps[gaps.count / 2])
                for y in stride(from: 4, to: r.h - 4, by: 2) { for x in stride(from: 4 + y / 2 % 2, to: r.w - 4, by: 2) {
                    let X = Double(x) - cx, Y = Double(y) - cy, q = m.at(X, Y)
                    guard let p = at(q.0 + cx, q.1 + cy) else { continue }
                    let e = Double(rp[y * r.w + x]) - p.v, t = e / limit
                    guard abs(t) < 1 else { continue }
                    let k = (1 - t * t) * (1 - t * t), u = X / cx, v = Y / cx
                    let j = (p.dx * u, p.dx * v, p.dx, p.dy * u, p.dy * v, p.dy)
                    withUnsafeBytes(of: j) { b in
                        let j = b.bindMemory(to: Double.self)
                        for a in 0..<6 { let g = k * j[a]; for c in a..<6 { s[a][c] += g * j[c] }; s[a][6] += g * e }
                    }
                } }
            } }
            guard limit > 0 else { return start }
            for a in 0..<6 { for c in 0..<a { s[a][c] = s[c][a] } }
            let size = (0..<6).reduce(0) { $0 + s[$1][$1] } / 6
            guard size > 0 else { return start }
            for a in 0..<6 { s[a][a] += 1e-5 * size }
            for i in 0..<6 {
                guard abs(s[i][i]) > 1e-9 * size else { return start }
                for q in 0..<6 where q != i { let k = s[q][i] / s[i][i]; for c in i..<7 { s[q][c] -= k * s[i][c] } }
            }
            let d = (0..<6).map { s[$0][6] / s[$0][$0] }
            m.a += d[0] / cx; m.b += d[1] / cx; m.c += d[2]; m.d += d[3] / cx; m.e += d[4] / cx; m.f += d[5]
            if d.allSatisfy({ abs($0) < 0.005 }) { break }
        }
        // It only polishes; a jump means it lost the way.
        guard abs(m.c - start.c) < 1, abs(m.f - start.f) < 1, abs(m.a - start.a) < 0.01, abs(m.e - start.e) < 0.01 else { return start }
        return m
    }

    private static func fit(_ pts: [(x: Double, y: Double, u: Double, v: Double, w: Double)], from m: Affine, full: Bool) -> Affine? {
        guard pts.count >= 6 else { return nil }
        var now = m
        for round in 0..<12 {
            var weight = pts.map { $0.w }
            if round > 0 {
                let res = pts.map { p -> Double in let q = now.at(p.x, p.y); return hypot(q.0 - p.u, q.1 - p.v) }
                let mid = max(0.15, res.sorted()[res.count / 2])
                for i in weight.indices { let t = res[i] / (3 * mid); weight[i] *= t < 1 ? (1 - t * t) * (1 - t * t) : 0 }
            }
            var s = 0.0, sx = 0.0, sy = 0.0, su = 0.0, sv = 0.0
            for (p, w) in zip(pts, weight) { s += w; sx += w * p.x; sy += w * p.y; su += w * p.u; sv += w * p.v }
            guard s > 0 else { return nil }
            sx /= s; sy /= s; su /= s; sv /= s
            var xx = 0.0, xy = 0.0, yy = 0.0, xu = 0.0, yu = 0.0, xv = 0.0, yv = 0.0
            for (p, w) in zip(pts, weight) {
                let x = p.x - sx, y = p.y - sy, u = p.u - p.x - su + sx, v = p.v - p.y - sv + sy
                xx += w * x * x; xy += w * x * y; yy += w * y * y; xu += w * x * u; yu += w * y * u; xv += w * x * v; yv += w * y * v
            }
            if full {
                // Pull towards a plain shift, so weak texture cannot bend the frame.
                let k = 0.02 * (xx + yy); xx += k; yy += k
                let det = xx * yy - xy * xy
                guard det > 0 else { return nil }
                now.a = 1 + (xu * yy - yu * xy) / det; now.b = (yu * xx - xu * xy) / det
                now.d = (xv * yy - yv * xy) / det; now.e = 1 + (yv * xx - xv * xy) / det
            }
            now.c = su - now.a * sx - now.b * sy
            now.f = sv - now.d * sx - now.e * sy
        }
        return now
    }

    static func warp(_ source: UnsafePointer<UInt8>, _ w: Int, _ h: Int, _ m: Affine, _ warped: inout [Float], _ inside: inout [Bool]) {
        let cx = Double(w) / 2, cy = Double(h) / 2
        warped.withUnsafeMutableBufferPointer { d in inside.withUnsafeMutableBufferPointer { ok in
            let d = d, ok = ok
            DispatchQueue.concurrentPerform(iterations: h) { y in
                for x in 0..<w {
                    let q = m.at(Double(x) - cx, Double(y) - cy)
                    let fx = q.0 + cx, fy = q.1 + cy
                    guard fx >= 1, fy >= 1, fx < Double(w - 2), fy < Double(h - 2) else { continue }
                    let ix = Int(fx), iy = Int(fy)
                    let wx = cubic(Float(fx - Double(ix))), wy = cubic(Float(fy - Double(iy)))
                    var v = SIMD3<Float>.zero
                    for j in 0..<4 {
                        let s = source + ((iy + j - 1) * w + ix - 1) * 4
                        var row = SIMD3<Float>.zero
                        for i in 0..<4 { row += wx[i] * SIMD3(Float(s[i * 4]), Float(s[i * 4 + 1]), Float(s[i * 4 + 2])) }
                        v += wy[j] * row
                    }
                    let o = y * w + x
                    d[o * 3] = v.x; d[o * 3 + 1] = v.y; d[o * 3 + 2] = v.z
                    ok[o] = true
                }
            }
        } }
    }

    /// `photo` and every frame are RGBA8 of the same size. Writes the merged picture to `out`.
    static func merge(photo: UnsafePointer<UInt8>, count: Int, frame: (Int, (UnsafePointer<UInt8>) -> Void) throws -> Void, width w: Int, height h: Int, out: UnsafeMutablePointer<UInt8>) rethrows -> Report {
        let gray = Gray(rgba: photo, w, h)
        let ref = pyramid(gray)
        let n = w * h
        var report = Report()
        var sum = [Float](repeating: 0, count: n * 3), total = [Float](repeating: 0, count: n)

        for index in 0..<count { try frame(index) { source in
            guard let m = align(ref, pyramid(Gray(rgba: source, w, h))) else { return }
            var warped = [Float](repeating: 0, count: n * 3), inside = [Bool](repeating: false, count: n)
            warp(source, w, h, m, &warped, &inside)
            // Bring the frame to the photo's tone, then see where the scene itself differs.
            for c in 0..<3 {
                var s = 0.0, p = 0.0, q = 0.0, pq = 0.0, pp = 0.0
                for i in stride(from: 0, to: n, by: 7) where inside[i] {
                    let a = Double(warped[i * 3 + c]), b = Double(photo[i * 4 + c])
                    s += 1; p += a; q += b; pq += a * b; pp += a * a
                }
                guard s > 100 else { continue }
                let v = pp / s - p / s * p / s
                let gain = Float(min(2, max(0.5, v > 1 ? (pq / s - p / s * q / s) / v : 1))), shift = Float(q / s) - gain * Float(p / s)
                for i in 0..<n { warped[i * 3 + c] = warped[i * 3 + c] * gain + shift }
            }
            var diff = Gray(w, h)
            for i in 0..<n where inside[i] { diff.p[i] = 0.3 * warped[i * 3] + 0.59 * warped[i * 3 + 1] + 0.11 * warped[i * 3 + 2] - gray.p[i] }
            diff = diff.box(2)
            // Slow differences are tone, only the structure counts.
            let slow = diff.box(24)
            for i in 0..<n { diff.p[i] = abs(diff.p[i] - slow.p[i]) }
            diff = diff.box(3)
            let level = stride(from: 0, to: n, by: 31).filter { inside[$0] }.map { diff.p[$0] }.sorted()
            guard !level.isEmpty else { return }
            let usual = max(0.6, level[level.count / 2])
            var kept = 0.0
            for i in 0..<n where inside[i] {
                let t = min(1, max(0, (3.6 - diff.p[i] / usual) / 1.6))
                guard t > 0 else { continue }
                kept += Double(t); total[i] += t
                sum[i * 3] += t * warped[i * 3]; sum[i * 3 + 1] += t * warped[i * 3 + 1]; sum[i * 3 + 2] += t * warped[i * 3 + 2]
            }
            report.used += 1; report.weight += kept / Double(n); report.shift = max(report.shift, hypot(m.c, m.f))
        } }

        // Average, then take the slow part (light and colour) from the photo.
        var plane = (0..<3).map { _ in Gray(w, h) }
        for c in 0..<3 {
            for i in 0..<n { plane[c].p[i] = (sum[i * 3 + c] + Float(photo[i * 4 + c])) / (total[i] + 1) - Float(photo[i * 4 + c]) }
            let slow = plane[c].box(12).box(12)
            for i in 0..<n { out[i * 4 + c] = UInt8(min(255, max(0, Float(photo[i * 4 + c]) + plane[c].p[i] - slow.p[i])) + 0.5) }
        }
        for i in 0..<n { out[i * 4 + 3] = 255 }
        return report
    }

    @inline(__always) private static func cubic(_ t: Float) -> SIMD4<Float> {
        let t2 = t * t, t3 = t2 * t
        return SIMD4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2)
    }
}

private extension Float {
    func clamped(_ low: Float) -> Float { self > low ? self : low }
}
