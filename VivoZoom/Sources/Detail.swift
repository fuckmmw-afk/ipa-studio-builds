import CoreML
import Foundation

/// One-step diffusion restoration: invents plausible fine texture. Runs in overlapping 640x480 tiles.
/// Broad tone and colour always come from the source, only fine detail comes from the network.
final class Detail {
    static let tw = 640, th = 480, overlap = 64
    struct Plan: Decodable {
        struct Chunk: Decodable { let ins: [String]; let outs: [String] }
        let chunks: [Chunk]
        let out: String
    }
    enum Failure: LocalizedError {
        case tooSmall, badOutput
        var errorDescription: String? { self == .tooSmall ? "Кадр слишком маленький для дорисовки" : "Модель дорисовки вернула некорректный результат" }
    }
    let plan: Plan
    let models: [MLModel]

    init(plan url: URL, models: [MLModel]) throws {
        plan = try JSONDecoder().decode(Plan.self, from: Data(contentsOf: url))
        guard plan.chunks.count == models.count else { throw Failure.badOutput }
        self.models = models
    }

    /// Planar RGB 0...1 in, planar RGB out.
    func predict(_ input: MLMultiArray) throws -> MLMultiArray {
        var live = ["rgb": MLFeatureValue(multiArray: input)]
        for (k, chunk) in plan.chunks.enumerated() {
            try autoreleasepool {
                let result = try models[k].prediction(from: try MLDictionaryFeatureProvider(dictionary: Dictionary(uniqueKeysWithValues: chunk.ins.map { ($0, live[$0]!) })))
                for name in chunk.outs {
                    guard let v = result.featureValue(for: "o_" + name) else { throw Failure.badOutput }
                    live[name] = v
                }
            }
            let later = Set(plan.chunks[(k + 1)...].flatMap { $0.ins } + [plan.out])
            live = live.filter { later.contains($0.key) }
        }
        guard let y = live[plan.out]?.multiArrayValue, y.dataType == .float16,
              y.shape.map({ $0.intValue }) == [1, 3, Self.th, Self.tw] else { throw Failure.badOutput }
        return y
    }

    static func origins(_ n: Int, _ tile: Int) throws -> [Int] {
        guard n >= tile else { throw Failure.tooSmall }
        // Spread evenly, so there is no thin extra tile at the end.
        let count = n == tile ? 1 : Int((Double(n - overlap) / Double(tile - overlap)).rounded(.up))
        return (0..<count).map { count == 1 ? 0 : $0 * (n - tile) / (count - 1) }
    }
    static func tiles(_ width: Int, _ height: Int) throws -> Int { try origins(width, tw).count * origins(height, th).count }

    static func ramp(_ i: Int, _ n: Int) -> Float { min(1, Float(min(i, n - 1 - i) + 1) / Float(overlap)) }

    /// Removes everything broader than about 32 px from one plane set. Input and output are planar, three channels.
    static func highpass(_ d: inout [Float], _ w: Int, _ h: Int) {
        var a = d, b = d
        for r in [1, 2, 4, 8, 16] {
            for c in 0..<3 {
                a.withUnsafeBufferPointer { a in
                    b.withUnsafeMutableBufferPointer { b in
                        let base = c * w * h
                        for y in 0..<h {
                            let up = base + (y < r ? r - y : y - r) * w, mid = base + y * w
                            let down = base + (y + r >= h ? 2 * (h - 1) - y - r : y + r) * w
                            for x in 0..<w {
                                let l = x < r ? r - x : x - r, q = x + r >= w ? 2 * (w - 1) - x - r : x + r
                                let s0 = a[up + l] + 2 * a[up + x] + a[up + q]
                                let s1 = a[mid + l] + 2 * a[mid + x] + a[mid + q]
                                let s2 = a[down + l] + 2 * a[down + x] + a[down + q]
                                b[mid + x] = (s0 + 2 * s1 + s2) / 16
                            }
                        }
                    }
                }
            }
            swap(&a, &b)
        }
        for i in d.indices { d[i] -= a[i] }
    }

    typealias Infer = (MLMultiArray) throws -> MLMultiArray

    /// RGBX buffers, `width * 4` bytes per row. Returns mean absolute change, 0...255 units.
    static func run(_ src: UnsafePointer<UInt8>, _ dst: UnsafeMutablePointer<UInt8>, width: Int, height: Int, amount: Float,
                    infer: Infer, progress: (Double) -> Void = { _ in }) throws -> Double {
        let xs = try origins(width, tw), ys = try origins(height, th), plane = tw * th
        var acc = [Float](repeating: 0, count: width * height * 3)
        var cx = [Float](repeating: 0, count: width), cy = [Float](repeating: 0, count: height)
        for x in xs { for i in 0..<tw { cx[x + i] += ramp(i, tw) } }
        for y in ys { for j in 0..<th { cy[y + j] += ramp(j, th) } }
        let input = try MLMultiArray(shape: [1, 3, NSNumber(value: th), NSNumber(value: tw)], dataType: .float16)
        var delta = [Float](repeating: 0, count: plane * 3)
        var done = 0
        for top in ys {
            for left in xs {
                try autoreleasepool {
                    let si = input.strides.map { $0.intValue }
                    let p = input.dataPointer.assumingMemoryBound(to: Float16.self)
                    for j in 0..<th {
                        let line = src + ((top + j) * width + left) * 4
                        for i in 0..<tw { for c in 0..<3 { p[c * si[1] + j * si[2] + i * si[3]] = Float16(Float(line[i * 4 + c]) / 255) } }
                    }
                    let y = try infer(input), s = y.strides.map { $0.intValue }
                    let q = y.dataPointer.assumingMemoryBound(to: Float16.self)
                    var sum: Float = 0
                    for c in 0..<3 {
                        for j in 0..<th {
                            let line = src + ((top + j) * width + left) * 4
                            for i in 0..<tw {
                                let v = Float(q[c * s[1] + j * s[2] + i * s[3]])
                                sum += v
                                delta[c * plane + j * tw + i] = max(0, min(1, v)) - Float(line[i * 4 + c]) / 255
                            }
                        }
                    }
                    withExtendedLifetime(y) {}
                    guard sum.isFinite else { throw Failure.badOutput }
                    highpass(&delta, tw, th)
                    acc.withUnsafeMutableBufferPointer { acc in
                        for j in 0..<th {
                            let wy = ramp(j, th)
                            for i in 0..<tw {
                                let w = wy * ramp(i, tw), o = ((top + j) * width + left + i) * 3
                                for c in 0..<3 { acc[o + c] += w * delta[c * plane + j * tw + i] }
                            }
                        }
                    }
                }
                done += 1
                progress(Double(done) / Double(xs.count * ys.count))
            }
        }
        var total = 0
        acc.withUnsafeBufferPointer { acc in
            for y in 0..<height {
                for x in 0..<width {
                    let k = amount * 255 / (cx[x] * cy[y]), o = y * width + x
                    for c in 0..<3 {
                        let old = src[o * 4 + c], v = UInt8(max(0, min(255, Float(old) + k * acc[o * 3 + c])).rounded())
                        total += abs(Int(v) - Int(old))
                        dst[o * 4 + c] = v
                    }
                    dst[o * 4 + 3] = 255
                }
            }
        }
        return Double(total) / Double(width * height * 3)
    }
}
