import Accelerate
import CoreML
import Foundation

/// Runs the zoom restoration network over a whole RGBA8 image in overlapping tiles.
/// Only fine detail is taken from the network, broad tone and colour stay as in the source.
enum Restore {
    static let tile = 544
    static let margin = 16      // mirrored border, hides zero padding of the convolutions
    static let overlap = 48
    static let batch = 4

    enum Failure: LocalizedError {
        case tooSmall, badOutput
        var errorDescription: String? {
            self == .tooSmall ? "Кадр слишком маленький для обработки" : "Модель вернула некорректный результат"
        }
    }

    /// Tile origins along one axis, in image coordinates (may start at -margin).
    static func origins(_ n: Int) throws -> [Int] {
        let first = -margin, last = n + margin - tile
        guard last >= first else { throw Failure.tooSmall }
        var out = [Int](), p = first
        while p < last { out.append(p); p += tile - overlap }
        out.append(last)
        return out
    }
    static func mirror(_ i: Int, _ n: Int) -> Int { i < 0 ? -i : (i >= n ? 2 * (n - 1) - i : i) }

    /// Trapezoid window. Never zero, so the normalising sum is always positive.
    static let window: [Float] = (0..<tile).map { i in
        min(1, Float(min(i, tile - 1 - i) + 1) / Float(overlap))
    }
    static func coverage(_ origins: [Int], _ n: Int) -> [Float] {
        var sum = [Float](repeating: 0, count: n)
        for o in origins { for i in 0..<tile where o + i >= 0 && o + i < n { sum[o + i] += window[i] } }
        return sum
    }

    typealias Infer = ([MLMultiArray]) throws -> [MLMultiArray]

    /// All buffers are RGBX, `width * 4` bytes per row. The network sees `soft`; `amount` blends from `src` to its result.
    /// Returns mean absolute change against `src` in 0...255 units.
    static func run(_ src: UnsafePointer<UInt8>, soft: UnsafePointer<UInt8>, _ dst: UnsafeMutablePointer<UInt8>, width: Int, height: Int,
                    amount: Float, infer: Infer, progress: (Double) -> Void = { _ in }) throws -> Double {
        let xs = try origins(width), ys = try origins(height)
        let cx = coverage(xs, width), cy = coverage(ys, height)
        let row = width * 3
        var acc = [Float](repeating: 0, count: tile * row)   // rows top ..< top + tile
        let inputs = try (0..<batch).map { _ in
            try MLMultiArray(shape: [1, 3, NSNumber(value: tile), NSNumber(value: tile)], dataType: .float16)
        }
        var table = [Float16](repeating: 0, count: 256)
        for i in 0..<256 { table[i] = Float16(Float(i) / 255) }
        var delta = [Float](repeating: 0, count: tile * tile * 3)
        var total = 0
        var done = 0

        for (r, top) in ys.enumerated() {
            for first in stride(from: 0, to: xs.count, by: batch) {
                try autoreleasepool {
                    let cols = Array(xs[first..<min(first + batch, xs.count)])
                    for (k, left) in cols.enumerated() {
                        let a = inputs[k], s = a.strides.map { $0.intValue }
                        let p = a.dataPointer.assumingMemoryBound(to: Float16.self)
                        let map = (0..<tile).map { mirror(left + $0, width) * 4 }
                        for j in 0..<tile {
                            let line = soft + mirror(top + j, height) * width * 4
                            for i in 0..<tile {
                                let q = line + map[i], o = j * s[2] + i * s[3]
                                p[o] = table[Int(q[0])]
                                p[o + s[1]] = table[Int(q[1])]
                                p[o + 2 * s[1]] = table[Int(q[2])]
                            }
                        }
                    }
                    let outputs = try infer(Array(inputs[0..<cols.count]))
                    guard outputs.count == cols.count else { throw Failure.badOutput }
                    for (k, left) in cols.enumerated() {
                        let y = outputs[k], s = y.strides.map { $0.intValue }
                        guard y.dataType == .float16, y.shape.map({ $0.intValue }) == [1, 3, tile, tile] else { throw Failure.badOutput }
                        let p = y.dataPointer.assumingMemoryBound(to: Float16.self)
                        let lo = max(0, -left), hi = min(tile, width - left)
                        var check: Float = 0
                        // Whole correction against `src`, without its broad part: the network shifts colours.
                        let map = (0..<tile).map { mirror(left + $0, width) * 4 }
                        for j in 0..<tile {
                            let at = mirror(top + j, height) * width * 4, a = src + at, b = soft + at
                            for c in 0..<3 {
                                for i in 0..<tile {
                                    let v = Float(p[c * s[1] + j * s[2] + i * s[3]])
                                    check += v
                                    delta[(c * tile + j) * tile + i] = v + (Float(b[map[i] + c]) - Float(a[map[i] + c])) / 255
                                }
                            }
                        }
                        Detail.highpass(&delta, tile, tile)
                        acc.withUnsafeMutableBufferPointer { buf in
                            for j in 0..<tile where top + j >= 0 && top + j < height {
                                let wy = window[j]
                                for i in lo..<hi {
                                    let w = wy * window[i], d = j * row + (left + i) * 3
                                    for c in 0..<3 { buf[d + c] += w * delta[(c * tile + j) * tile + i] }
                                }
                            }
                        }
                        withExtendedLifetime(y) {}
                        guard check.isFinite else { throw Failure.badOutput }
                    }
                    done += cols.count
                    progress(Double(done) / Double(xs.count * ys.count))
                }
            }
            // Rows above the next tile row are complete.
            let next = r + 1 < ys.count ? ys[r + 1] : height
            let shift = min(tile, next - top)
            acc.withUnsafeMutableBufferPointer { buf in
                for j in 0..<shift where top + j >= 0 && top + j < height {
                    let y = top + j, wy = 255 / cy[y]
                    let a = src + y * width * 4, b = dst + y * width * 4
                    for x in 0..<width {
                        let w = wy / cx[x]
                        for c in 0..<3 {
                            let old = a[x * 4 + c]
                            let v = UInt8(max(0, min(255, Float(old) + amount * w * buf[j * row + x * 3 + c])).rounded())
                            total += abs(Int(v) - Int(old))
                            b[x * 4 + c] = v
                        }
                        b[x * 4 + 3] = 255
                    }
                }
                let base = buf.baseAddress!
                let keep = (tile - shift) * row
                if keep > 0 { memmove(base, base + shift * row, keep * MemoryLayout<Float>.stride) }
                memset(base + keep, 0, shift * row * MemoryLayout<Float>.stride)
            }
        }
        return Double(total) / Double(width * height * 3)
    }

    /// iPhone photos arrive sharpened, and the network leaves sharp-looking input alone. A slight blur
    /// (`sigma` in canvas pixels) removes halos and noise, then the network rebuilds the edges.
    static func box(_ sigma: Double) -> Int { max(1, Int((6 * sigma * sigma + 1).squareRoot().rounded())) }
    static func soften(_ src: UnsafeMutablePointer<UInt8>, _ dst: UnsafeMutablePointer<UInt8>, width: Int, height: Int, sigma: Double) throws {
        let size = UInt32(2 * box(sigma) - 1)
        guard size > 1 else { memcpy(dst, src, width * height * 4); return }
        var a = vImage_Buffer(data: src, height: vImagePixelCount(height), width: vImagePixelCount(width), rowBytes: width * 4)
        var b = vImage_Buffer(data: dst, height: vImagePixelCount(height), width: vImagePixelCount(width), rowBytes: width * 4)
        guard vImageTentConvolve_ARGB8888(&a, &b, nil, 0, 0, size, size, nil, vImage_Flags(kvImageEdgeExtend)) == kvImageNoError else { throw Failure.badOutput }
    }

    static func infer(_ model: MLModel) -> Infer {
        { inputs in
            let batch = MLArrayBatchProvider(array: try inputs.map {
                try MLDictionaryFeatureProvider(dictionary: ["rgb": MLFeatureValue(multiArray: $0)])
            })
            let result = try model.predictions(from: batch, options: MLPredictionOptions())
            return try (0..<result.count).map {
                guard let y = result.features(at: $0).featureValue(for: "delta")?.multiArrayValue else { throw Failure.badOutput }
                return y
            }
        }
    }

    /// The network was trained on enlarged zoom crops: it ignores sharp input and works best when
    /// real detail is stretched about 3x. Returns the long side of the working canvas.
    static func canvas(longSide: Int, digitalZoom: Double, stretch: Double = 3) -> Int {
        let real = Double(min(longSide, 4032)) / max(1, digitalZoom)
        return Int(min(8064, max(1088, real * stretch)).rounded())
    }
}
