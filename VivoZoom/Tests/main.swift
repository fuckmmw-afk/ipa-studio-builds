import CoreImage
import CoreML
import Foundation

setbuf(stdout, nil)
func rgbx(_ path: String) throws -> [UInt8] {
    let d = [UInt8](try Data(contentsOf: URL(fileURLWithPath: path)))
    precondition(d.count == w * h * 3)
    var out = [UInt8](repeating: 255, count: w * h * 4)
    for i in 0..<(w * h) { for c in 0..<3 { out[i * 4 + c] = d[i * 3 + c] } }
    return out
}
let w = 900, h = 720
let photo = try rgbx("Tests/photo.rgb"), expected = try rgbx("Tests/expected.rgb")

// Tiling with fake networks. A constant shift is a colour shift and must vanish; fine texture must be
// amplified evenly, without seams.
func like(_ x: MLMultiArray, _ f: (Float) -> Float) throws -> MLMultiArray {
    let y = try MLMultiArray(shape: x.shape, dataType: .float16)
    let p = y.dataPointer.assumingMemoryBound(to: Float16.self), q = x.dataPointer.assumingMemoryBound(to: Float16.self)
    for i in 0..<y.count { p[i] = Float16(f(Float(q[i]))) }
    return y
}
for (tw, th) in [(900, 720), (640, 512), (1301, 517)] {
    var src = [UInt8](repeating: 255, count: tw * th * 4)
    for y in 0..<th { for x in 0..<tw { for c in 0..<3 { src[(y * tw + x) * 4 + c] = (x + y) % 2 == 0 ? 80 : 120 } } }
    for gain in [Float(0), 0.5] {
        let want = src.enumerated().map { i, v in i % 4 == 3 ? 255 : Float(v) + gain * (Float(v) - 100) }
        var dst = [UInt8](repeating: 0, count: src.count)
        _ = try Restore.run(src, soft: src, &dst, width: tw, height: th, amount: 1, infer: { try $0.map { try like($0) { 0.1 + gain * ($0 - 100 / 255) } } })
        for i in dst.indices { precondition(abs(Float(dst[i]) - want[i]) <= 1, "restore seam \(tw)x\(th) at \(i): \(dst[i])") }
        _ = try Detail.run(src, &dst, width: tw, height: th, amount: 1, infer: { try like($0) { $0 + 0.1 + gain * ($0 - 100 / 255) } })
        for i in dst.indices { precondition(abs(Float(dst[i]) - want[i]) <= 1, "detail seam \(tw)x\(th) at \(i): \(dst[i])") }
    }
}
print("tiling ok")
precondition(Restore.canvas(longSide: 4032, digitalZoom: 5, stretch: 3) == 2419)
precondition(Restore.canvas(longSide: 8064, digitalZoom: 1.25, stretch: 3) == 8064)

precondition(Restore.box(0.67 * 3) == 5 && Restore.box(0) == 1)
var raw = photo, soft = photo
try Restore.soften(&raw, &soft, width: w, height: h, sigma: 0.67 * 3)
let expectedSoft = try rgbx("Tests/soft.rgb")
var worst = 0
for i in soft.indices { worst = max(worst, abs(Int(soft[i]) - Int(expectedSoft[i]))) }
print("soften worst", worst)
precondition(worst <= 2)

let url = try MLModel.compileModel(at: URL(fileURLWithPath: "Models/ZoomUNet.mlpackage"))
for units in [MLComputeUnits.cpuOnly, .cpuAndNeuralEngine] {
    let config = MLModelConfiguration()
    config.computeUnits = units
    let model = try MLModel(contentsOf: url, configuration: config)
    var dst = [UInt8](repeating: 0, count: photo.count)
    _ = try Restore.run(photo, soft: expectedSoft, &dst, width: w, height: h, amount: 1, infer: Restore.infer(model))
    let start = Date()
    let change = try Restore.run(photo, soft: expectedSoft, &dst, width: w, height: h, amount: 1, infer: Restore.infer(model))
    let seconds = Date().timeIntervalSince(start)
    var sum = 0, far = 0
    for i in dst.indices { let d = abs(Int(dst[i]) - Int(expected[i])); sum += d; if d > 16 { far += 1 } }
    let mean = Double(sum) / Double(w * h * 3)
    print("units", units.rawValue, "change", change, "error", mean, "far", far, "seconds per tile", seconds / 4)
    precondition(change > 2 && mean < 0.1 && far == 0)
}

// Burst: shifted, noisy frames of one scene, one of them with something moved.
do {
    let W = 800, H = 620
    var seed: UInt64 = 7
    func noise() -> Double {
        var s = 0.0
        for _ in 0..<12 { seed = seed &* 6364136223846793005 &+ 1442695040888963407; s += Double(seed >> 40) / Double(1 << 24) }
        return s - 6
    }
    func view(_ dx: Int, _ dy: Int, _ sigma: Double, _ gain: Double) -> [UInt8] {
        var o = [UInt8](repeating: 255, count: W * H * 4)
        for y in 0..<H { for x in 0..<W { for c in 0..<3 {
            o[(y * W + x) * 4 + c] = UInt8(min(255, max(0, Double(photo[((y + 50 + dy) * w + x + 50 + dx) * 4 + c]) * gain + sigma * noise())))
        } } }
        return o
    }
    func rms(_ a: [UInt8], _ b: [UInt8]) -> Double {
        var s = 0.0
        for y in 60..<H - 60 { for x in 60..<W - 60 { for c in 0..<3 { let i = (y * W + x) * 4 + c, d = Double(a[i]) - Double(b[i]); s += d * d } } }
        return (s / Double((W - 120) * (H - 120) * 3)).squareRoot()
    }
    let truth = view(0, 0, 0, 1), one = view(0, 0, 10, 1)
    var frames = [(12, -7), (-20, 15), (3, 31), (-41, -2), (0, 1), (25, 25), (-9, -33), (44, 6)].map { view($0.0, $0.1, 14, 0.93) }
    for y in 250..<350 { for x in 300..<450 { for c in 0..<3 { frames[2][(y * W + x) * 4 + c] = 230 } } }
    var out = [UInt8](repeating: 0, count: one.count)
    let start = Date()
    let r = Burst.merge(photo: one, count: frames.count, frame: { i, use in frames[i].withUnsafeBufferPointer { use($0.baseAddress!) } }, width: W, height: H, out: &out)
    print("burst", r, "seconds", Date().timeIntervalSince(start), "rms", rms(one, truth), "->", rms(out, truth))
    precondition(r.used == 8 && abs(r.shift - 44.4) < 1.5 && rms(out, truth) < 0.62 * rms(one, truth))

    var same = truth
    precondition(Fidelity.tie(truth, &same, width: W, height: H, Fidelity.level(2, frames: 8)!) > 0.999 && rms(same, truth) < 0.6)
    var wrong = truth.enumerated().map { i, v in i % 4 == 3 ? 255 : UInt8((Int(v) + ((i / 4 % W) / 6 % 2 == 0 ? 90 : 0)) % 256) }
    let kept = Fidelity.tie(truth, &wrong, width: W, height: H, Fidelity.level(2, frames: 8)!)
    print("fidelity kept", kept, "rms", rms(wrong, truth))
    precondition(kept < 0.1 && rms(wrong, truth) < 3)

    // Core Image must hand frames over the same way up as Core Graphics draws the photo.
    var buffer: CVPixelBuffer?
    CVPixelBufferCreate(nil, 64, 48, kCVPixelFormatType_32BGRA, nil, &buffer)
    CVPixelBufferLockBaseAddress(buffer!, [])
    let q = CVPixelBufferGetBaseAddress(buffer!)!.assumingMemoryBound(to: UInt8.self), row = CVPixelBufferGetBytesPerRow(buffer!)
    for y in 0..<48 { for x in 0..<64 { for c in 0..<4 { q[y * row + x * 4 + c] = c == 3 || (y < 10 && x < 30) ? 255 : 0 } } }
    CVPixelBufferUnlockBaseAddress(buffer!, [])
    var bits = [UInt8](repeating: 0, count: 32 * 24 * 4)
    CIContext().render(CIImage(cvPixelBuffer: buffer!).samplingLinear().transformed(by: CGAffineTransform(scaleX: 0.5, y: 0.5)), toBitmap: &bits, rowBytes: 128,
                       bounds: CGRect(x: 0, y: 0, width: 32, height: 24), format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.displayP3)!)
    precondition(bits[(2 * 32 + 5) * 4] > 200 && bits[(20 * 32 + 5) * 4] < 50 && bits[(2 * 32 + 25) * 4] < 50, "frames are flipped")
}

// RAW burst: a sensor with known colours, noise and hand movement looks at the photo.
// The second round is the iPhone at night: levels told for 12 bits, samples in 14, white at 5% of the range.
for night in [false, true] {
    let level = night ? 0.053 : 1.0, black = night ? 2112.0 : 528.0, span = night ? 14268.0 : 3567.0, slope = night ? 0.00169 : 0.002, floor = night ? 7e-6 : 2e-5
    let W = 600, H = 448, w0 = 720, h0 = 536
    func light(_ v: UInt8) -> Double { pow(Double(v) / 255, 2.2) }
    func scene(_ x: Double, _ y: Double) -> [Double] {
        let x = min(Double(w) - 1.001, max(0, x - 0.5)), y = min(Double(h) - 1.001, max(0, y - 0.5)), ix = Int(x), iy = Int(y), fx = x - Double(ix), fy = y - Double(iy)
        return (0..<3).map { c in
            func p(_ i: Int, _ j: Int) -> Double { light(photo[((iy + j) * w + ix + i) * 4 + c]) }
            return (p(0, 0) * (1 - fx) + p(1, 0) * fx) * (1 - fy) + (p(0, 1) * (1 - fx) + p(1, 1) * fx) * fy
        }
    }
    let mixing = [[0.8, 0.15, 0.05], [0.2, 0.7, 0.1], [0.05, 0.25, 0.7]], neutral = [0.5, 1, 0.6]
    let moves = [(0.0, 0.0), (3.3, -2.6), (-5.7, 4.1), (1.5, 7.2), (-8.4, -3.9), (12.2, 0.7), (6.1, 9.8), (-2.2, -11.3)]
    var random = SystemRandomNumberGenerator()
    func noise() -> Double { (0..<12).reduce(0.0) { s, _ in s + Double.random(in: 0..<1, using: &random) } - 6 }
    let burst = moves.map { d -> Mosaic in
        var p = [UInt16](repeating: 0, count: W * H)
        for y in 0..<H { for x in 0..<W {
            let s = scene(450 + (Double(x) + 0.5 - 300 + d.0) * 1.5, 360 + (Double(y) + 0.5 - 224 + d.1) * 1.5)
            let c = y % 2 == 0 ? (x % 2 == 0 ? 0 : 1) : (x % 2 == 0 ? 1 : 2)
            var v = (0..<3).reduce(0.0) { $0 + mixing[c][$1] * s[$1] } * neutral[c] * level
            v += noise() * (slope * v + floor).squareRoot()
            p[y * W + x] = UInt16(max(0, min(night ? 16383 : 4095, v * span + black + 0.5)))
        } }
        return Mosaic(width: W, height: H, red: 0, pixels: p)
    }
    var levels = Fusion.Levels()
    levels.neutral = [0.5, 1, 0.6]
    let sorted = burst[0].pixels.sorted(), times = levels.fit(dark: Float(sorted[sorted.count / 1000]), light: Float(sorted.last!))
    print("raw night", night, "levels x", times)
    precondition(times == (night ? 4 : 1) && Double(levels.black[0]) == black)
    let start = Date(), plan = Fusion.plan(burst, levels), aligned = Date()
    precondition(plan.order.count == 8)
    let home = moves[plan.order[0]]
    var worst = 0.0
    for (i, m) in zip(plan.order, plan.maps) { worst = max(worst, abs(Double(m.c) + moves[i].0 - home.0), abs(Double(m.f) + moves[i].1 - home.1)) }
    print("raw base", plan.order[0], "alignment error", worst, "seconds", aligned.timeIntervalSince(start))
    precondition(worst < (night ? 0.4 : 0.15))
    // Apple's development would be that of the base frame.
    func shown(_ v: Double) -> Float { Float(min(1, 1.08 * pow(v, 1 / 2.4))) }
    var linear = [Float](repeating: 1, count: w0 * h0 * 4), toned = linear
    for y in 0..<h0 { for x in 0..<w0 {
        let v = scene(450 + Double(x) + 0.5 - 360 + home.0 * 1.5, 360 + Double(y) + 0.5 - 268 + home.1 * 1.5)
        for c in 0..<3 { linear[(y * w0 + x) * 4 + c] = Float(v[c]); toned[(y * w0 + x) * 4 + c] = shown(v[c]) }
    } }
    func error(_ p: [UInt8]) -> Double {
        var s = 0.0, n = 0.0
        for y in 40..<h0 - 40 { for x in 40..<w0 - 40 { for c in 0..<3 { let i = (y * w0 + x) * 4 + c, d = Double(p[i]) - 255 * Double(toned[i]); s += d * d; n += 1 } } }
        return (s / n).squareRoot()
    }
    var one = plan
    one.order = [plan.order[0]]; one.maps = [plan.maps[0]]; one.weights = [1]
    let a = Date(), (all, report) = Fusion.merge(burst, levels, plan, scale: 1.5, width: w0, height: h0), b = Date()
    let (picture, off) = Fusion.grade(all, linear: linear, toned: toned, width: w0, height: h0), c = Date()
    let (lone, _) = Fusion.merge(burst, levels, one, scale: 1.5, width: w0, height: h0)
    let (single, _) = Fusion.grade(lone, linear: linear, toned: toned, width: w0, height: h0)
    print("raw", report, "gap", off, "merge", b.timeIntervalSince(a), "grade", c.timeIntervalSince(b), "rms one", error(single), "all", error(picture))
    precondition(report.weight > 5 && off < 6 && error(picture) < 0.75 * error(single))
    let q = Burst.Affine(a: 1.01, b: 0.02, c: 5, d: -0.015, e: 0.99, f: -7), back = q.inverse.after(q).at(31, -12)
    precondition(abs(back.0 - 31) < 1e-6 && abs(back.1 + 12) < 1e-6)
}

// Small x4 networks: tiling with a fake one, then each against its PyTorch reference (a 400x300 cut).
func enlarge(_ x: CVPixelBuffer) throws -> CVPixelBuffer {
    let tw = CVPixelBufferGetWidth(x), th = CVPixelBufferGetHeight(x), y = try Quick.buffer(tw * 4, th * 4)
    CVPixelBufferLockBaseAddress(x, []); CVPixelBufferLockBaseAddress(y, [])
    let p = CVPixelBufferGetBaseAddress(x)!.assumingMemoryBound(to: UInt8.self), q = CVPixelBufferGetBaseAddress(y)!.assumingMemoryBound(to: UInt8.self)
    let a = CVPixelBufferGetBytesPerRow(x), b = CVPixelBufferGetBytesPerRow(y)
    for j in 0..<th * 4 { for i in 0..<tw * 4 { for c in 0..<4 { q[j * b + i * 4 + c] = p[j / 4 * a + i / 4 * 4 + c] } } }
    CVPixelBufferUnlockBaseAddress(x, []); CVPixelBufferUnlockBaseAddress(y, [])
    return y
}
for (tw, th) in [(900, 720), (416, 312), (400, 296)] {
    let src = (0..<tw * th * 4).map { i in i % 4 == 3 ? UInt8(255) : photo[(i / 4 / tw * w + i / 4 % tw) * 4 + i % 4] }
    var big = [UInt8](repeating: 0, count: tw * th * 64)
    try Quick.run(src, &big, width: tw, height: th, tile: 416, 312, infer: enlarge)
    for y in 0..<th * 4 { for x in 0..<tw * 4 { for c in 0..<4 { precondition(abs(Int(big[(y * tw * 4 + x) * 4 + c]) - Int(src[(y / 4 * tw + x / 4) * 4 + c])) <= 1, "quick seam \(tw)x\(th) at \(x),\(y)") } } }
    // A colour shift must be pulled back to the camera.
    var off = big.enumerated().map { i, v in i % 4 == 0 ? UInt8(max(0, Int(v) - 12)) : v }
    Quick.anchor(src, &off, width: tw, height: th, sigma: 0.8)
    var s = 0
    for i in stride(from: 0, to: off.count, by: 4) { s += abs(Int(off[i]) - Int(big[i])) }
    // A scrambled patch gives way to the camera, the rest stays.
    var odd = big
    for y in 400..<560 { for x in 400..<560 { for c in 0..<3 { odd[(y * tw * 4 + x) * 4 + c] = (x / 12 + y / 12) % 2 == 0 ? 20 : 230 } } }
    let trust = Quick.trust(src, odd, width: tw, height: th, tolerance: 6), back = Quick.restore(src, &odd, width: tw, height: th, trust: trust)
    var inside = 0, outside = 0
    for y in 440..<520 { for x in 440..<520 { inside += abs(Int(odd[(y * tw * 4 + x) * 4]) - Int(big[(y * tw * 4 + x) * 4])) } }
    for y in 700..<780 { for x in 700..<780 { outside += abs(Int(odd[(y * tw * 4 + x) * 4]) - Int(big[(y * tw * 4 + x) * 4])) } }
    print("letters", back, "inside", Double(inside) / 6400, "outside", Double(outside) / 6400)
    precondition(Double(inside) / 6400 < 15 && Double(outside) / 6400 < 1)
    print("anchor left", Double(s) / Double(off.count / 4))
    precondition(Double(s) / Double(off.count / 4) < 1.5)
}
for (name, tw, th) in [("LiveSmall", 416, 312), ("LiveLarge", 640, 480), ("Sharp", 416, 312)] {
    let compiled = try MLModel.compileModel(at: URL(fileURLWithPath: "Models/\(name).mlpackage"))
    let want = [UInt8](try Data(contentsOf: URL(fileURLWithPath: "Tests/\(name).rgb")))
    let input = try Quick.buffer(tw, th)
    Quick.fill(input, Array(photo), w, h, left: 130, top: 100)
    for units in [MLComputeUnits.cpuOnly, .cpuAndGPU, .cpuAndNeuralEngine] {
        let config = MLModelConfiguration()
        config.computeUnits = units
        do {
            let model = try MLModel(contentsOf: compiled, configuration: config)
            var out = try Quick.infer(model, input)
            let start = Date()
            for _ in 0..<3 { out = try Quick.infer(model, input) }
            let ms = Date().timeIntervalSince(start) / 3 * 1000
            CVPixelBufferLockBaseAddress(out, .readOnly)
            let p = CVPixelBufferGetBaseAddress(out)!.assumingMemoryBound(to: UInt8.self), row = CVPixelBufferGetBytesPerRow(out)
            var s = 0
            let at = try Quick.order(out)
            for y in 0..<300 { for x in 0..<400 { for c in 0..<3 { s += abs(Int(p[(y + 400) * row + (x + 600) * 4 + at[c]]) - Int(want[(y * 400 + x) * 3 + c])) } } }
            CVPixelBufferUnlockBaseAddress(out, .readOnly)
            let mean = Double(s) / 360000
            print(name, "units", units.rawValue, "ms", Int(ms), "error", mean)
            precondition(units != .cpuOnly || mean < 1)
        } catch { print(name, "units", units.rawValue, "failed:", error); precondition(units != .cpuOnly) }
    }
}
do {
    let stack = Stack(width: 416, height: 312, depth: 6)
    var spread = [Double]()
    for i in 0..<8 {
        var f = [UInt8](repeating: 255, count: 416 * 312 * 4)
        for y in 0..<312 { for x in 0..<416 { for c in 0..<3 {
            f[(y * 416 + x) * 4 + c] = UInt8(min(255, max(0, Int(photo[((y + 60 + i * 2) * w + x + 60 + i * 3) * 4 + c]) + Int.random(in: -16...16))))
        } } }
        let start = Date(), (out, used) = stack.add(f), ms = Date().timeIntervalSince(start) * 1000
        var s = 0.0
        for y in 30..<280 { for x in 30..<380 { let d = Double(out[(y * 416 + x) * 4]) - Double(photo[((y + 60 + i * 2) * w + x + 60 + i * 3) * 4]); s += d * d } }
        spread.append((s / 87500).squareRoot())
        print("stack", i, "used", used, "ms", Int(ms), "rms", spread[i])
    }
    precondition(spread[7] < 0.6 * spread[0])
    // A sudden jump must not leave the old picture shining through, a known movement must be used.
    func view(_ x0: Int, _ y0: Int) -> [UInt8] {
        (0..<416 * 312 * 4).map { i in i % 4 == 3 ? 255 : UInt8(min(255, max(0, Int(photo[((i / 4 / 416 + y0) * w + i / 4 % 416 + x0) * 4 + i % 4]) + Int.random(in: -16...16)))) }
    }
    func rms(_ p: [UInt8], _ x0: Int, _ y0: Int) -> Double {
        var s = 0.0
        for y in 30..<280 { for x in 30..<380 { let d = Double(p[(y * 416 + x) * 4]) - Double(photo[((y + y0) * w + x + x0) * 4]); s += d * d } }
        return (s / 87500).squareRoot()
    }
    let jump = Stack(width: 416, height: 312, depth: 6)
    _ = jump.add(view(20, 20)); _ = jump.add(view(24, 21))
    let (far, n1) = jump.add(view(420, 330)), (next, n2) = jump.add(view(360, 330), hint: Burst.Affine(c: -58, f: 1))
    print("stack jump", n1, rms(far, 420, 330), "hint", n2, rms(next, 360, 330))
    precondition(n1 == 1 && rms(far, 420, 330) < 1.1 * spread[0] && n2 == 2 && rms(next, 360, 330) < 0.9 * spread[0])
    let a = Burst.pyramid(view(100, 100).withUnsafeBufferPointer { Burst.Gray(rgba: $0.baseAddress!, 416, 312) }), b = Burst.pyramid(view(112, 95).withUnsafeBufferPointer { Burst.Gray(rgba: $0.baseAddress!, 416, 312) })
    let start = Date(), m = Burst.align(a, b, reach: 12)
    print("follow ms", Date().timeIntervalSince(start) * 1000, m.map { "\($0.c) \($0.f) score \(Burst.score(a, b, $0))" } ?? "lost")
    precondition(m != nil && abs(m!.c + 12) < 0.5 && abs(m!.f - 5) < 0.5 && Burst.score(a, b, m!) > 0.75)
}

// Diffusion stage, one tile against the PyTorch reference.
let folder = "Models/"
let compiled = try (0..<6).map { try MLModel.compileModel(at: URL(fileURLWithPath: folder + "Detail\($0).mlpackage")) }
var crop = [UInt8](repeating: 255, count: 640 * 480 * 4)
for y in 0..<480 { for x in 0..<640 { for c in 0..<3 { crop[(y * 640 + x) * 4 + c] = photo[((y + 100) * w + x + 130) * 4 + c] } } }
let ref = [UInt8](try Data(contentsOf: URL(fileURLWithPath: "Tests/detail.rgb")))
precondition(ref.count == 640 * 480 * 3)
for units in [MLComputeUnits.cpuOnly, .cpuAndGPU, .cpuAndNeuralEngine] {
    let config = MLModelConfiguration()
    config.computeUnits = units
    do {
        let start = Date()
        let net = try Detail(plan: URL(fileURLWithPath: folder + "DetailPlan.json"), models: compiled.map { try MLModel(contentsOf: $0, configuration: config) })
        let loaded = Date()
        var dst = [UInt8](repeating: 0, count: crop.count)
        let change = try Detail.run(crop, &dst, width: 640, height: 480, amount: 1, infer: net.predict)
        var sum = 0
        for i in 0..<(640 * 480) { for c in 0..<3 { sum += abs(Int(dst[i * 4 + c]) - Int(ref[i * 3 + c])) } }
        let mean = Double(sum) / Double(ref.count)
        print("detail units", units.rawValue, "load", loaded.timeIntervalSince(start), "tile", Date().timeIntervalSince(loaded), "change", change, "error", mean)
        if units == .cpuOnly { precondition(change > 1 && mean < 1.5) }
    } catch {
        print("detail units", units.rawValue, "failed:", error)
        precondition(units != .cpuOnly)
    }
}
