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
