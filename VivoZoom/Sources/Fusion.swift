import Foundation

/// The part of one Bayer frame around the picture, copied out of the sensor buffer.
struct Mosaic {
    let width: Int, height: Int     // even
    let red: Int                    // place of red in the 2x2 cell: x + 2 * y
    let pixels: [UInt16]
}

/// Turns a burst of mosaics into one picture. No camera here, so the tests can run it.
enum Fusion {
    struct Levels {
        var black: [Float] = [528, 528, 528, 528]       // by place in the cell
        var white: Float = 4095
        var neutral: [Float] = [0.5, 1, 0.6]            // what grey looks like to the sensor
        var noise: (slope: Float, floor: Float)?        // from the camera, for 0...1 before white balance
        /// The phone describes 12 bits but hands over 14: black 528 of 4095 arrives as 2112 of 16380.
        /// `dark` and `light` are the darkest and brightest samples. Returns what the levels were multiplied by.
        mutating func fit(dark: Float, light: Float) -> Float {
            let b = black.max() ?? 0
            guard white <= 4096, light > white * 1.02 || (b > 16 && dark > 0.8 * 4 * b) else { return 1 }
            black = black.map { $0 * 4 }; white *= 4
            return 4
        }
    }
    struct Report { var used = 0; var weight = 0.0; var shift = 0.0; var base = 0; var slope: Float = 0; var floor: Float = 0; var fit = 0.0 }
    /// Alignment and choice of the sharpest frame, done once per burst.
    struct Plan {
        var order: [Int]            // the base comes first
        var maps: [FuseMap]
        var weights: [Float]
        var shift: Double
    }

    static func gains(_ l: Levels, red: Int) -> [Float] {
        let top = l.neutral.max() ?? 1
        return (0..<4).map { k in
            let c = k ^ red
            return top / max(0.05, l.neutral[c == 0 ? 0 : (c == 3 ? 2 : 1)]) / max(1, l.white - l.black[k])
        }
    }
    private static func frame(_ m: Mosaic, _ p: UnsafePointer<UInt16>, _ l: Levels) -> FuseFrame {
        let g = gains(l, red: m.red), b = l.black
        return FuseFrame(raw: p, width: Int32(m.width), height: Int32(m.height), stride: Int32(m.width), red: Int32(m.red),
                         black: (b[0], b[1], b[2], b[3]), gain: (g[0], g[1], g[2], g[3]))
    }
    private static func window(_ m: Mosaic) -> FuseWindow { FuseWindow(x: 0, y: 0, w: Int32(m.width / 2), h: Int32(m.height / 2)) }
    private static func cells(_ m: Mosaic, _ l: Levels) -> [Float] {
        var out = [Float](repeating: 0, count: m.width / 2 * (m.height / 2) * 3)
        m.pixels.withUnsafeBufferPointer { var f = frame(m, $0.baseAddress!, l); FuseCells(&f, window(m), &out) }
        return out
    }
    private static func gray(_ c: [Float], _ w: Int, _ h: Int) -> Burst.Gray {
        var g = Burst.Gray(w, h)
        for i in 0..<w * h { g.p[i] = 255 * max(0, min(1, (c[i * 3] + 2 * c[i * 3 + 1] + c[i * 3 + 2]) * 0.25)).squareRoot() }
        return g
    }
    /// Half-size cells, positions by index, to sensor pixels measured from edge to edge.
    static func map(_ m: Burst.Affine) -> FuseMap {
        FuseMap(a: Float(m.a), b: Float(m.b), c: Float(2 * (m.c - 0.5 * m.a - 0.5 * m.b + 0.5)), d: Float(m.d), e: Float(m.e), f: Float(2 * (m.f - 0.5 * m.d - 0.5 * m.e + 0.5)))
    }

    static func plan(_ all: [Mosaic], _ l: Levels) -> Plan {
        let w = all[0].width / 2, h = all[0].height / 2
        var pyramids = [[Burst.Gray]?](repeating: nil, count: all.count), crisp = [Double](repeating: 0, count: all.count)
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: all.count) { i in
            let p = Burst.pyramid(gray(cells(all[i], l), w, h))
            // Sharpness is judged in the middle: that is where the picture is.
            var s: Float = 0
            for y in h / 4..<h * 3 / 4 { for x in w / 4..<w * 3 / 4 { let v = p[0].p[y * w + x]; s += v * v } }
            lock.lock(); pyramids[i] = p; crisp[i] = Double(s); lock.unlock()
        }
        let base = crisp.indices.max { crisp[$0] < crisp[$1] } ?? 0
        var found = [Burst.Affine?](repeating: nil, count: all.count)
        DispatchQueue.concurrentPerform(iterations: all.count) { i in
            guard i != base, let r = pyramids[base], let f = pyramids[i], let m = Burst.align(r, f) else { return }
            let fine = Burst.refine(r[0], f[0], m)
            lock.lock(); found[i] = fine; lock.unlock()
        }
        var plan = Plan(order: [base], maps: [map(Burst.Affine(c: 0, f: 0))], weights: [1], shift: 0)
        for i in all.indices where i != base {
            guard let m = found[i] else { continue }
            // A frame smeared by the hand brings brightness but no detail.
            let r = (crisp[i] / max(1, crisp[base])).squareRoot()
            plan.order.append(i); plan.maps.append(map(m)); plan.weights.append(Float(min(1, max(0.05, (r - 0.55) / 0.3))))
            plan.shift = max(plan.shift, 2 * hypot(m.c, m.f))
        }
        return plan
    }

    /// Linear RGB of the sensor, white balanced, `width` x `height` pixels at `scale` per sensor pixel around the centre.
    static func merge(_ all: [Mosaic], _ l: Levels, _ plan: Plan, scale: Double, width: Int, height: Int, sharpen: Double = 1) -> ([Float], Report) {
        let n = plan.order.count, first = all[plan.order[0]], win = window(first), w = Int(win.w), h = Int(win.h)
        var report = Report(used: n, weight: 0, shift: plan.shift, base: plan.order[0])
        let pointers = plan.order.map { i -> UnsafeMutablePointer<UInt16> in
            let p = UnsafeMutablePointer<UInt16>.allocate(capacity: all[i].pixels.count)
            p.initialize(from: all[i].pixels, count: all[i].pixels.count)
            return p
        }
        defer { pointers.forEach { $0.deallocate() } }
        let frames = zip(plan.order, pointers).map { frame(all[$0], $1, l) }
        var slope: Float = 0, floor: Float = 0
        withUnsafePointer(to: frames[0]) { FuseNoise($0, win, &slope, &floor) }
        if let told = l.noise, told.slope > slope * 0.15, told.slope < slope * 4 { slope = told.slope; floor = max(1e-7, told.floor) }
        report.slope = slope; report.floor = floor

        let base = cells(first, l)
        let trust = UnsafeMutablePointer<Float>.allocate(capacity: n * w * h)
        defer { trust.deallocate() }
        DispatchQueue.concurrentPerform(iterations: n - 1) { k in
            let c = cells(all[plan.order[k + 1]], l)
            FuseTrust(base, c, plan.maps[k + 1], win.w, win.h, slope, floor, trust + (k + 1) * w * h)
        }
        report.weight = 1
        for k in 1..<max(1, n) {
            var s: Float = 0
            for y in h / 4..<h * 3 / 4 { for x in w / 4..<w * 3 / 4 { s += trust[(k * h + y) * w + x] } }
            report.weight += Double(plan.weights[k] * s) / Double((h * 3 / 4 - h / 4) * (w * 3 / 4 - w / 4))
        }
        var kernels = [Float](repeating: 0, count: w * h * 3)
        FuseKernels(base, win.w, win.h, slope, floor, Int32(max(1, report.weight.rounded())), &kernels)
        var out = [Float](repeating: 0, count: width * height * 3)
        let table = (0..<n).map { $0 == 0 ? nil : UnsafePointer(trust + $0 * w * h) }
        out.withUnsafeMutableBufferPointer { o in
            let o = o.baseAddress!, part = 16
            DispatchQueue.concurrentPerform(iterations: (height + part - 1) / part) { k in
                FuseRows(frames, plan.maps, table, plan.weights, Int32(n), win, kernels, base, Float(scale), Int32(width), Int32(height), Int32(k * part), Int32(min(height, (k + 1) * part)), o)
            }
        }
        let share = Float(1 / report.weight)
        FuseColour(&out, Int32(width), Int32(height), 4, slope * share * 2, floor * share * 2)
        if sharpen > 0 { FuseSharpen(&out, Int32(width), Int32(height), Float(sharpen), slope * share, floor * share) }
        return (out, report)
    }

    /// Gives the merged picture the colours and tones of Apple's own development of one frame.
    /// `linear` and `toned` are RGBA of the same size: without the tone curve, and as shown. Returns RGBA8 and the remaining error in 1/255.
    static func grade(_ merged: [Float], linear: [Float], toned: [Float], width w: Int, height h: Int) -> ([UInt8], Double) {
        let cell = 6, cw = w / cell, ch = h / cell
        func blocks(_ p: [Float], _ step: Int) -> [SIMD3<Float>] {
            var o = [SIMD3<Float>](repeating: .zero, count: cw * ch)
            for y in 0..<ch * cell { for x in 0..<cw * cell { let i = (y * w + x) * step; o[y / cell * cw + x / cell] += SIMD3(p[i], p[i + 1], p[i + 2]) } }
            return o.map { $0 / Float(cell * cell) }
        }
        let a = blocks(merged, 3), b = blocks(linear, 4), t = blocks(toned, 4)
        // Sensor colours to display colours: least squares, blown out places left out.
        var m = [[Double]](repeating: [0, 0, 0, 0], count: 3)
        for c in 0..<3 {
            var s = [[Double]](repeating: [0, 0, 0, 0, 0], count: 4)
            for i in a.indices where a[i].max() < 0.85 && a[i].min() > -0.05 {
                let v = [Double(a[i].x), Double(a[i].y), Double(a[i].z), 1], q = Double(b[i][c]), k = 1 / (v[1] * v[1] + 0.001)
                for r in 0..<4 { for j in 0..<4 { s[r][j] += k * v[r] * v[j] }; s[r][4] += k * v[r] * q }
            }
            // Leans towards "no mixing" when the scene has too few colours to tell.
            let trace = (s[0][0] + s[1][1] + s[2][2]) / 3, own = s[c][c] > 0 ? s[c][4] / s[c][c] : 1
            for r in 0..<3 { s[r][r] += 1e-4 * trace; s[r][4] += 1e-4 * trace * (r == c ? own : 0) }
            s[3][3] += 1e-3 * trace + 1e-9
            m[c] = solve(s) ?? (0..<4).map { $0 == c ? own : 0 }
        }
        let rows = m.map { SIMD4<Float>($0.map { Float($0) }) }
        func mix(_ v: SIMD3<Float>) -> SIMD3<Float> {
            let q = SIMD4<Float>(min(1, v.x), min(1, v.y), min(1, v.z), 1)
            return SIMD3((rows[0] * q).sum(), (rows[1] * q).sum(), (rows[2] * q).sum())
        }
        // Tone curve, shared by the three colours.
        let bins = 64, reach: Float = 1.3
        func place(_ x: Float) -> Float { min(reach, powf(max(0, x), 1 / 2.2)) / reach * Float(bins) }
        var sum = [Double](repeating: 0, count: bins + 1), count = sum
        for i in a.indices { let v = mix(a[i]); for c in 0..<3 { let k = Int(place(v[c]).rounded()); sum[k] += Double(t[i][c]); count[k] += 1 } }
        var curve = [Float](repeating: 0, count: bins + 2)
        let known = (0...bins).filter { count[$0] >= 8 }
        guard let low = known.first, let high = known.last else { return (plain(toned, w, h), 255) }
        for k in known { curve[k] = Float(sum[k] / count[k]) }
        for (p, q) in zip(known, known.dropFirst()) where q > p + 1 { for k in p + 1..<q { curve[k] = curve[p] + (curve[q] - curve[p]) * Float(k - p) / Float(q - p) } }
        for k in 0..<low { curve[k] = curve[low] * Float(k) / Float(low) }
        if high < bins { for k in high + 1...bins { curve[k] = curve[high] + Float(k - high) * reach / Float(bins) } }
        for k in 1...bins { curve[k] = max(curve[k], curve[k - 1]) }
        curve[bins + 1] = curve[bins]
        func tone(_ x: Float) -> Float { let p = place(x), k = Int(p); return curve[k] + (curve[k + 1] - curve[k]) * (p - Float(k)) }

        var plane = (0..<3).map { _ in Burst.Gray(w, h) }
        for i in 0..<w * h {
            let v = mix(SIMD3(merged[i * 3], merged[i * 3 + 1], merged[i * 3 + 2]))
            for c in 0..<3 { plane[c].p[i] = tone(v[c]) }
        }
        // Whatever is still off over large areas is taken over from the reference.
        var out = [UInt8](repeating: 255, count: w * h * 4), off = 0.0
        for c in 0..<3 {
            var gap = Burst.Gray(w, h)
            for i in 0..<w * h { gap.p[i] = min(1, max(0, toned[i * 4 + c])) - min(1, plane[c].p[i]) }
            let r = max(4, w / 40), slow = gap.box(r).box(r)
            for i in 0..<w * h {
                off += Double(abs(slow.p[i]))
                out[i * 4 + c] = UInt8(min(1, max(0, plane[c].p[i] + min(0.2, max(-0.2, slow.p[i])))) * 255 + 0.5)
            }
        }
        return (out, off / Double(w * h * 3) * 255)
    }
    static func plain(_ p: [Float], _ w: Int, _ h: Int) -> [UInt8] {
        (0..<w * h * 4).map { $0 % 4 == 3 ? 255 : UInt8(min(1, max(0, p[$0])) * 255 + 0.5) }
    }
    private static func solve(_ s: [[Double]]) -> [Double]? {
        var s = s
        for i in 0..<4 {
            guard let p = (i..<4).max(by: { abs(s[$0][i]) < abs(s[$1][i]) }), abs(s[p][i]) > 1e-12 else { return nil }
            s.swapAt(i, p)
            for r in 0..<4 where r != i { let k = s[r][i] / s[i][i]; for j in i..<5 { s[r][j] -= k * s[i][j] } }
        }
        return (0..<4).map { s[$0][4] / s[$0][$0] }
    }
}
