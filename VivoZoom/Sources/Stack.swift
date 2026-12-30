import Foundation

/// Rolling merge for the viewfinder: the newest frame plus the previous few, aligned to it.
/// Only neighbours are matched against each other, older frames follow by chaining the warps.
final class Stack {
    let w: Int, h: Int, depth: Int
    private var items: [(data: [UInt8], map: Burst.Affine)] = []
    private var last: [Burst.Gray]?

    init(width: Int, height: Int, depth: Int) { w = width; h = height; self.depth = max(1, depth) }
    func reset() { items = []; last = nil }

    /// `data` is RGBA8. Returns the merged frame and how many frames went into it.
    func add(_ data: [UInt8]) -> ([UInt8], Int) {
        guard depth > 1 else { return (data, 1) }
        let n = w * h, w = w, h = h
        let now = Burst.pyramid(data.withUnsafeBufferPointer { Burst.Gray(rgba: $0.baseAddress!, w, h) })
        if let last, let m = Burst.align(now, last, reach: 12) {
            items = items.map { ($0.data, $0.map.after(m)) }.filter { abs($0.map.c) < Double(w) / 3 && abs($0.map.f) < Double(h) / 3 }
        } else { items = [] }
        last = now
        let old = items
        items.append((data, Burst.Affine()))
        if items.count >= depth { items.removeFirst(items.count - depth + 1) }
        guard !old.isEmpty else { return (data, 1) }

        var parts = [[Float]?](repeating: nil, count: old.count)     // RGB times weight, then weight
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: old.count) { k in
            var warped = [Float](repeating: 0, count: n * 3), inside = [Bool](repeating: false, count: n)
            old[k].data.withUnsafeBufferPointer { Burst.warp($0.baseAddress!, w, h, old[k].map, &warped, &inside) }
            var diff = Burst.Gray(w, h)
            for i in 0..<n where inside[i] {
                diff.p[i] = 0.3 * (warped[i * 3] - Float(data[i * 4])) + 0.59 * (warped[i * 3 + 1] - Float(data[i * 4 + 1])) + 0.11 * (warped[i * 3 + 2] - Float(data[i * 4 + 2]))
            }
            diff = diff.box(2)
            for i in 0..<n { diff.p[i] = abs(diff.p[i]) }
            let level = stride(from: 0, to: n, by: 31).filter { inside[$0] }.map { diff.p[$0] }.sorted()
            guard !level.isEmpty else { return }
            let usual = min(6, max(1, level[level.count / 2]))
            var o = [Float](repeating: 0, count: n * 4)
            for i in 0..<n where inside[i] {
                // What moved since then would leave a ghost.
                let t = min(1, max(0, (4.5 - diff.p[i] / usual) / 2))
                o[i * 4] = t * warped[i * 3]; o[i * 4 + 1] = t * warped[i * 3 + 1]; o[i * 4 + 2] = t * warped[i * 3 + 2]; o[i * 4 + 3] = t
            }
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
