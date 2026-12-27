import Foundation
import CoreML

func reference(_ path: String) throws -> [UInt16] {
    let data = try Data(contentsOf:URL(fileURLWithPath:path))
    return data.withUnsafeBytes { Array($0.bindMemory(to:UInt16.self)) }
}

func compare(_ name: String, _ input: [Int], _ output: [Int]) throws {
    let url = try MLModel.compileModel(at:URL(fileURLWithPath:name+".mlpackage"))
    defer { try? FileManager.default.removeItem(at:url) }
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuOnly
    let model = try MLModel(contentsOf:url,configuration:cfg)
    let x = try MLMultiArray(shape:input.map { NSNumber(value:$0) }, dataType:.float32)
    let p = x.dataPointer.assumingMemoryBound(to:Float.self)
    let plane = input[2]*input[3]
    for i in 0..<x.count {
        let v = input[1] == 3 ? (i%256)*257 : (i*971)%32000+16000
        p[i/input[1]+i%input[1]*plane] = Float(v)
    }
    let f = try MLDictionaryFeatureProvider(dictionary:["codes":MLFeatureValue(multiArray:x)])
    let start = Date()
    print(name, model.modelDescription.outputDescriptionsByName.keys)
    let result = try model.prediction(from:f).featureValue(for:"result")!.multiArrayValue!
    precondition(result.shape.map{$0.intValue} == output && result.dataType == .float32)
    let ref = try reference(name+".ref")
    precondition(ref.count == result.count)
    let s = result.strides.map{$0.intValue}
    let q = result.dataPointer.assumingMemoryBound(to:Float.self)
    var peak = 0, total = 0
    withExtendedLifetime(result) {
        for i in ref.indices {
            let j = i/output[1]
            let v = q[i%output[1]*s[1]+j/output[3]*s[2]+j%output[3]*s[3]]
            precondition(v.isFinite && v.rounded() == v && v >= 0 && v <= 65535)
            let delta = abs(Int(v)-Int(ref[i]))
            peak = max(peak,delta)
            total += delta
        }
    }
    let mae = Double(total)/Double(ref.count)
    print("Codec",name,ref.count,"peak",peak,"mae",mae,"time",Date().timeIntervalSince(start))
    precondition(mae < 2 && peak < 64)
}
setbuf(stdout, nil)
for branch in SDProfile.allCases {
    let n = branch.channels * 4800
    let x = (0..<n).map { UInt16(truncatingIfNeeded:$0*971) }
    let e = (0..<n).map { UInt16(truncatingIfNeeded:$0*719) }
    let y = try branch.step(x,e)
    let expected = try reference(branch.rawValue+".step")
    print(branch,"step mismatches",zip(y,expected).filter { $0.0 != $0.1 }.count)
    precondition(y == expected)
    print("SD step exact",branch,n)
    let rgb = [1,3,480,640], latent = [1,branch.channels,60,80]
    try compare(branch.rawValue+"_encoder",rgb,latent)
    try compare(branch.rawValue+"_decoder",latent,rgb)
}
