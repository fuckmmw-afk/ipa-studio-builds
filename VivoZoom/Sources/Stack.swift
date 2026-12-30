import Foundation

/// Rolling merge for the viewfinder: the newest frame plus the previous few, aligned to it.
/// Only neighbours are matched against each other, older frames follow by chaining the warps.
final class Stack {
    let w: Int, h: Int, depth: Int
    private var items: [(data: [UInt8], map: Burst.Affine)] = []
    private var last: [Burst.Gray]?

    init(width: Int, height: Int, depth: Int) { w = width; h = height; self.depth = max(1, depth) }
    func reset() { items = []; last = nil }

    /// `data` is RGBA8, `hint` leads from this frame to the previous one if that is known. Returns the merged frame and how many frames went into it.
    func add(_ data: [UInt8], hint: Burst.Affine? = nil) -> ([UInt8], Int) {
        guard depth > 1 else { return (data, 1) }
        let n = w * h, w = w, h = h
        let now = Burst.pyramid(data.withUnsafeBufferPointer { Burst.Gray(rgba: $0.baseAddress!, w, h) })
        var step: Burst.Affine?
        if let last {
            func check(_ m: Burst.Affine?) -> Burst.Affine? { m.flatMap { Burst.score(now, last, $0) > 0.75 ? $0 : nil } }
            if let hint { step = check(Burst.align(now, last, near: hint)) }
            if step == nil { step = check(Burst.align(now, last, reach: 24)) }
        }
        // Without a sure match one clean frame is better than two pictures on top of each other.
        if let m = step {
            items = items.map { ($0.data, $0.map.after(m)) }.filter { abs($0.map.c) < Double(w) / 3 && abs($0.map.f) < Double(h) / 3 }
        } else { items = [] }
        last = now
        let old = items
        items.append((data, Burst.Affine()))
        if items.count >= depth { items.removeFirst(items.count - depth + 1) }
        guard !old.isEmpty else { return (data, 1) }

        var parts = [[Float]?](repeating: nil, count: old.count)     // RGB times trust, then trust
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: old.count) { k in
            var o = [Float](repeating: 0, count: n * 4)
            let m = old[k].map
            let trust = StackPart(data, old[k].data, Int32(w), Int32(h), FuseMap(a: Float(m.a), b: Float(m.b), c: Float(m.c), d: Float(m.d), e: Float(m.e), f: Float(m.f)), &o)
            guard trust > 0.05 else { return }
            lock.lock(); parts[k] = o; lock.unlock()
        }
        var out = [UInt8](repeating: 255, count: n * 4)
        let good = parts.compactMap { $0 }
        out.withUnsafeMutableBufferPointer { p in
            let p = p
            DispatchQueue.concurrentPerform(iterations: h) { y in
                for i in y * w..<(y + 1) * w {
                    var v = SIMD4<Float>(Float(data[i * 4]), Float(data[i * 4 + 1]), Float(data[i * 4 + 2]), 1)
                    for g in good { v += SIMD4(g[i * 4], g[i * 4 + 1], g[i * 4 + 2], g[i * 4 + 3]) }
                    for c in 0..<3 { p[i * 4 + c] = UInt8(min(255, max(0, v[c] / v[3])) + 0.5) }
                }
            }
        }
        return (out, good.count + 1)
    }
}
