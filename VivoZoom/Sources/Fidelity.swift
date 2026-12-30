import Foundation

/// Keeps the diffusion model honest: whatever the camera resolved stays, the model only adds what is finer,
/// and where it argues with the camera (letters, regular patterns) it is switched off.
enum Fidelity {
    struct Level {
        /// Structure larger than this many canvas pixels comes from the camera.
        let sigma: Double
        /// How much disagreement, in 1/255, the model is forgiven.
        let tolerance: Double
    }
    static func level(_ strength: Int, frames: Int) -> Level? {
        // A lone noisy photo has less to hold on to, so its hold is weaker.
        switch (strength, frames >= 4) {
        case (2, true): return Level(sigma: 0.8, tolerance: 14)
        case (2, false), (1, true): return Level(sigma: 1.2, tolerance: 20)
        case (1, false): return Level(sigma: 2, tolerance: 28)
        default: return nil
        }
    }

    static func gauss(_ a: Burst.Gray, _ sigma: Double) -> Burst.Gray {
        let r = Int(3 * sigma + 1), w = a.w, h = a.h
        var k = (-r...r).map { Float(exp(-Double($0 * $0) / (2 * sigma * sigma))) }
        let s = k.reduce(0, +)
        for i in k.indices { k[i] /= s }
        var t = Burst.Gray(w, h), o = Burst.Gray(w, h)
        a.p.withUnsafeBufferPointer { s in t.p.withUnsafeMutableBufferPointer { d in
            let d = d
            DispatchQueue.concurrentPerform(iterations: h) { y in
                let row = y * w
                for x in 0..<w {
                    var v: Float = 0
                    for i in -r...r { v += k[i + r] * s[row + min(w - 1, max(0, x + i))] }
                    d[row + x] = v
                }
            }
        } }
        t.p.withUnsafeBufferPointer { s in o.p.withUnsafeMutableBufferPointer { d in
            let d = d
            DispatchQueue.concurrentPerform(iterations: h) { y in
                for i in -r...r {
                    let q = min(h - 1, max(0, y + i)) * w, g = k[i + r]
                    for x in 0..<w { d[y * w + x] += g * s[q + x] }
                }
            }
        } }
        return o
    }

    /// Rewrites `drawn` in place. Returns how much of the model's work was kept, 0...1.
    @discardableResult
    static func tie(_ base: UnsafePointer<UInt8>, _ drawn: UnsafeMutablePointer<UInt8>, width w: Int, height h: Int, _ level: Level) -> Double {
        let n = w * h
        var gap = Burst.Gray(w, h)
        for i in 0..<n { gap.p[i] = (Float(drawn[i * 4]) + Float(drawn[i * 4 + 1]) + Float(drawn[i * 4 + 2]) - Float(base[i * 4]) - Float(base[i * 4 + 1]) - Float(base[i * 4 + 2])) / 3 }
        gap = gauss(gap, 0.8)
        for i in 0..<n { gap.p[i] *= gap.p[i] }
        gap = gauss(gap, 2.5)
        let k = Float(-1 / (level.tolerance * level.tolerance))
        var kept = 0.0
        for i in 0..<n { gap.p[i] = exp(gap.p[i] * k); kept += Double(gap.p[i]) }
        for c in 0..<3 {
            var d = Burst.Gray(w, h)
            for i in 0..<n { d.p[i] = Float(drawn[i * 4 + c]) - Float(base[i * 4 + c]) }
            let low = gauss(d, level.sigma)
            for i in 0..<n { drawn[i * 4 + c] = UInt8(min(255, max(0, Float(base[i * 4 + c]) + gap.p[i] * (d.p[i] - low.p[i]))) + 0.5) }
        }
        return kept / Double(n)
    }
}
