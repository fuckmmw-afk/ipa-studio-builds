import CoreML
import CoreVideo
import Foundation

/// Runs the small x4 networks: over one viewfinder frame or, in tiles, over a whole photo.
enum Quick {
    static let scale = 4
    static let margin = 8       // mirrored border, hides zero padding
    static let overlap = 32
    static let skip = 8, ramp = 16

    static func origins(_ n: Int, _ tile: Int) -> [Int] {
        let first = -margin, last = max(first, n + margin - tile)
        var out = [Int](), p = first
        while p < last { out.append(p); p += tile - overlap }
        out.append(last)
        return out
    }
    static func buffer(_ w: Int, _ h: Int) throws -> CVPixelBuffer {
        var b: CVPixelBuffer?
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &b)
        guard let b else { throw Restore.Failure.badOutput }
        return b
    }
    /// Fills `buffer` from RGBA8, starting at (left, top), mirrored outside.
    static func fill(_ buffer: CVPixelBuffer, _ src: UnsafePointer<UInt8>, _ w: Int, _ h: Int, left: Int = 0, top: Int = 0) {
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let p = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self), row = CVPixelBufferGetBytesPerRow(buffer)
        let tw = CVPixelBufferGetWidth(buffer), th = CVPixelBufferGetHeight(buffer)
        let map = (0..<tw).map { Restore.mirror(left + $0, w) * 4 }
        for j in 0..<th {
            let s = src + Restore.mirror(top + j, h) * w * 4, d = p + j * row
            for i in 0..<tw {
                let q = s + map[i]
                d[i * 4] = q[2]; d[i * 4 + 1] = q[1]; d[i * 4 + 2] = q[0]; d[i * 4 + 3] = 255
            }
        }
    }
    struct Unknown: LocalizedError { let format: OSType; var errorDescription: String? { "Неизвестный формат картинки \(format)" } }
    /// Byte offsets of red, green and blue: Core ML picks the layout itself.
    static func order(_ b: CVPixelBuffer) throws -> [Int] {
        switch CVPixelBufferGetPixelFormatType(b) {
        case kCVPixelFormatType_32BGRA: return [2, 1, 0]
        case kCVPixelFormatType_32ARGB: return [1, 2, 3]
        case kCVPixelFormatType_32RGBA: return [0, 1, 2]
        case let f: throw Unknown(format: f)
        }
    }
    static func infer(_ model: MLModel, _ x: CVPixelBuffer) throws -> CVPixelBuffer {
        let y = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: x)]))
        guard let b = y.featureValue(for: "large")?.imageBufferValue, CVPixelBufferGetWidth(b) == scale * CVPixelBufferGetWidth(x) else { throw Restore.Failure.badOutput }
        _ = try order(b)
        return b
    }

    static func tiles(_ w: Int, _ h: Int, _ tw: Int, _ th: Int) -> Int { origins(w, tw).count * origins(h, th).count }

    /// `dst` is RGBA8, four times larger on both sides. The image with its margin must hold one tile.
    static func run(_ src: UnsafePointer<UInt8>, _ dst: UnsafeMutablePointer<UInt8>, width w: Int, height h: Int, tile tw: Int, _ th: Int,
                    infer: (CVPixelBuffer) throws -> CVPixelBuffer, progress: (Double) -> Void = { _ in }) throws {
        guard w + 2 * margin >= tw, h + 2 * margin >= th else { throw Restore.Failure.tooSmall }
        let xs = origins(w, tw), ys = origins(h, th), k = scale, W = w * k
        let input = try buffer(tw, th)
        func weight(_ n: Int) -> [Float] { (0..<n * k).map { min(1, max(0, (Float($0) + 0.5) / Float(k) - Float(skip)) / Float(ramp)) } }
        let rx = weight(tw), ry = weight(th)
        var done = 0
        for (r, top) in ys.enumerated() { for (c, left) in xs.enumerated() { try autoreleasepool {
            fill(input, src, w, h, left: left, top: top)
            let out = try infer(input), at = try order(out)
            CVPixelBufferLockBaseAddress(out, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(out, .readOnly) }
            let p = CVPixelBufferGetBaseAddress(out)!.assumingMemoryBound(to: UInt8.self), row = CVPixelBufferGetBytesPerRow(out)
            let from = max(0, -left) * k, to = min(tw, w - left) * k
            for j in max(0, -top) * k..<min(th, h - top) * k {
                let s = p + j * row, d = dst + ((top * k + j) * W + left * k) * 4
                let wy = r == 0 ? 1 : ry[j]
                for i in from..<to {
                    // Later tiles fade in over the earlier ones.
                    let a = wy * (c == 0 ? 1 : rx[i])
                    for q in 0..<3 {
                        let v = Float(s[i * 4 + at[q]]), old = Float(d[i * 4 + q])
                        d[i * 4 + q] = a >= 1 ? s[i * 4 + at[q]] : UInt8(old + a * (v - old) + 0.5)
                    }
                    d[i * 4 + 3] = 255
                }
            }
            done += 1
            progress(Double(done) / Double(xs.count * ys.count))
        } } }
    }

    /// Reduced back to the camera's size the result must equal what the camera saw: corrects everything larger
    /// than `sigma` source pixels, so colours and letters stay in place. Returns the mean correction, 0...255.
    @discardableResult
    static func anchor(_ base: UnsafePointer<UInt8>, _ big: UnsafeMutablePointer<UInt8>, width w: Int, height h: Int, sigma: Double) -> Double {
        let k = scale, W = w * k
        var total = 0.0
        for c in 0..<3 {
            var gap = Burst.Gray(w, h)
            gap.p.withUnsafeMutableBufferPointer { g in
                let g = g
                DispatchQueue.concurrentPerform(iterations: h) { y in
                    for x in 0..<w {
                        var s = 0
                        for j in 0..<k { for i in 0..<k { s += Int(big[((y * k + j) * W + x * k + i) * 4 + c]) } }
                        g[y * w + x] = Float(base[(y * w + x) * 4 + c]) - Float(s) / Float(k * k)
                    }
                }
            }
            let f = Fidelity.gauss(gap, sigma)
            total += f.p.reduce(0) { $0 + Double(abs($1)) } / Double(w * h * 3)
            f.p.withUnsafeBufferPointer { f in
                DispatchQueue.concurrentPerform(iterations: h * k) { y in
                    let v = min(Float(h - 1), max(0, (Float(y) + 0.5) / Float(k) - 0.5)), y0 = Int(v), y1 = min(h - 1, y0 + 1), wy = v - Float(y0)
                    for x in 0..<W {
                        let u = min(Float(w - 1), max(0, (Float(x) + 0.5) / Float(k) - 0.5)), x0 = Int(u), x1 = min(w - 1, x0 + 1), wx = u - Float(x0)
                        let a = f[y0 * w + x0] * (1 - wx) + f[y0 * w + x1] * wx, b = f[y1 * w + x0] * (1 - wx) + f[y1 * w + x1] * wx
                        let o = (y * W + x) * 4 + c
                        big[o] = UInt8(min(255, max(0, Float(big[o]) + a * (1 - wy) + b * wy)) + 0.5)
                    }
                }
            }
        }
        return total
    }

    /// Small letters are where the network invents strokes: reduced back, its picture disagrees with the camera's.
    /// Returns trust per source pixel, 0...1. Call before `anchor`, which hides the disagreement.
    static func trust(_ base: UnsafePointer<UInt8>, _ big: UnsafePointer<UInt8>, width w: Int, height h: Int, tolerance: Float) -> Burst.Gray {
        let k = scale, W = w * k
        var gap = Burst.Gray(w, h)
        gap.p.withUnsafeMutableBufferPointer { g in
            let g = g
            DispatchQueue.concurrentPerform(iterations: h) { y in
                for x in 0..<w {
                    var s = 0
                    for j in 0..<k { let p = big + ((y * k + j) * W + x * k) * 4; for i in 0..<k { s += Int(p[i * 4]) + Int(p[i * 4 + 1]) + Int(p[i * 4 + 2]) } }
                    let b = base + (y * w + x) * 4
                    g[y * w + x] = (Float(s) / Float(k * k) - Float(Int(b[0]) + Int(b[1]) + Int(b[2]))) / 3
                }
            }
        }
        gap = Fidelity.gauss(gap, 0.5)
        for i in gap.p.indices { gap.p[i] *= gap.p[i] }
        gap = Fidelity.gauss(gap, 2)
        // Noise the network took out is no disagreement.
        let calm = stride(from: 0, to: gap.p.count, by: 17).map { gap.p[$0] }.sorted(), noise = min(tolerance * tolerance, calm.isEmpty ? 0 : 1.5 * calm[calm.count / 5])
        for i in gap.p.indices { gap.p[i] = exp(-max(0, gap.p[i] - noise) / (tolerance * tolerance)) }
        return gap
    }
    /// Where `trust` is low, the camera's own pixels come back, enlarged and slightly sharpened. Returns the share given back.
    @discardableResult
    static func restore(_ base: UnsafePointer<UInt8>, _ big: UnsafeMutablePointer<UInt8>, width w: Int, height h: Int, trust: Burst.Gray) -> Double {
        var plain = [Float](repeating: 0, count: w * h * 3)
        for c in 0..<3 {
            var g = Burst.Gray(w, h)
            for i in 0..<w * h { g.p[i] = Float(base[i * 4 + c]) }
            let soft = Fidelity.gauss(g, 1)
            for i in 0..<w * h { plain[i * 3 + c] = g.p[i] + 0.8 * (g.p[i] - soft.p[i]) }
        }
        plain.withUnsafeBufferPointer { p in trust.p.withUnsafeBufferPointer { t in
            let p = p.baseAddress!, t = t.baseAddress!
            DispatchQueue.concurrentPerform(iterations: h) { y in PlainRows(p, t, Int32(w), Int32(h), Int32(y * scale), Int32((y + 1) * scale), big) }
        } }
        return 1 - trust.p.reduce(0) { $0 + Double($1) } / Double(w * h)
    }
}
