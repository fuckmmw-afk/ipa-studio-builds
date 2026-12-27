import Foundation
import CoreML
enum TestError: Error { case invalid(String) }
func check(_ name: String, _ input: [Int], _ output: [Int], _ key: String, _ tolerance: Float) throws {
    let source = URL(fileURLWithPath: "Models/" + name + ".mlpackage")
    let url = try MLModel.compileModel(at: source)
    defer { try? FileManager.default.removeItem(at: url) }
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuOnly
    let model = try MLModel(contentsOf: url, configuration: cfg)
    let x = try MLMultiArray(shape: input.map { NSNumber(value: $0) }, dataType: .float32)
    let p = x.dataPointer.assumingMemoryBound(to: Float.self)
    if name == "ViTStem" {
        let noise = try Data(contentsOf: URL(fileURLWithPath: "Tests/noise.u16"))
        guard noise.count == x.count*2 else { throw TestError.invalid("input") }
        noise.withUnsafeBytes { bytes in
            for i in 0..<x.count { p[i] = Float(bytes.loadUnaligned(fromByteOffset: i*2, as: UInt16.self)) }
        }
    } else {
        for i in 0..<x.count { p[i] = Float(i % 251)/250 }
    }
    let f = try MLDictionaryFeatureProvider(dictionary: ["rgb": MLFeatureValue(multiArray: x)])
    guard let y = try model.prediction(from: f).featureValue(for: key)?.multiArrayValue,
          y.shape.map({ $0.intValue }) == output, y.dataType == .float32 else { throw TestError.invalid(name) }
    let data = try Data(contentsOf: URL(fileURLWithPath: "Tests/" + name + ".f32"))
    let ref = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    guard ref.count == (y.count+256)/257 else { throw TestError.invalid("fixture") }
    let q = y.dataPointer.assumingMemoryBound(to: Float.self)
    let s = y.strides.map { $0.intValue }
    var worst: Float = 0
    for i in ref.indices {
        var offset = 0, index = i*257
        for j in output.indices.reversed() {
            offset += (index % output[j])*s[j]
            index /= output[j]
        }
        let e = abs(q[offset] - ref[i])
        guard e.isFinite else { throw TestError.invalid("NaN") }
        worst = max(worst,e)
    }
    print("Core ML CPU",name,ref.count,"samples max_error",worst)
    guard worst <= tolerance else { throw TestError.invalid(name + " error " + String(worst)) }
}
do {
    try check("VivoCNR",[1,3,480,640],[1,3,480,640],"filtered",0.000002)
    try check("ViTStem",[1,3,288,288],[1,16,288,288],"response",0)
} catch { print(error); exit(1) }
