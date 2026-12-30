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
