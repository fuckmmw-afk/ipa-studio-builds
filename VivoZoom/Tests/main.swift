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

// Tiling with a fake network: a constant residual must come out constant, without seams.
for value in [Float16(0), Float16(0.125)] {
    for (tw, th) in [(900, 720), (512, 512), (1301, 517)] {
        let src = [UInt8](repeating: 100, count: tw * th * 4)
        var dst = [UInt8](repeating: 0, count: src.count)
        let change = try Restore.run(src, soft: src, &dst, width: tw, height: th, amount: 1, infer: { inputs in
            try inputs.map { x in
                let y = try MLMultiArray(shape: x.shape, dataType: .float16)
                let p = y.dataPointer.assumingMemoryBound(to: Float16.self)
                for i in 0..<y.count { p[i] = value }
                return y
            }
        })
        let want = UInt8((100 + Float(value) * 255).rounded())
        for i in dst.indices { precondition(dst[i] == (i % 4 == 3 ? 255 : want), "seam \(tw)x\(th) at \(i): \(dst[i])") }
        precondition(abs(change - Double(want - 100)) < 1e-6)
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
