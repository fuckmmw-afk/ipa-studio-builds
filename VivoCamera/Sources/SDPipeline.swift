import Foundation
import CoreML

// A stage owns only its current model. Retained skip tensors are plain native codes.
struct SDPipeline {
    struct Stage: Decodable {
        let k: Int
        let shape: [Int]
        let out: [Int]
        let input_q: [Float]
        let output_q: [Float]
        let concat: Int?
    }
    enum Failure: Error { case plan, layout(String), invalidCode(String) }
    let profile: SDProfile
    let stages: [Stage]
    let root: URL
    let compiled: Bool

    init(profile: SDProfile, directory: URL, compiled: Bool = true) throws {
        self.profile = profile
        self.root = directory
        self.compiled = compiled
        let data = try Data(contentsOf: directory.appendingPathComponent("plan.json"))
        stages = try JSONDecoder().decode([Stage].self,from:data)
        guard stages.count == 38, stages.first?.k == 26, stages.last?.k == 11692,
              Set(stages.map { $0.k }).count == stages.count else { throw Failure.plan }
    }

    private func predict(_ name:String,_ batch:[[UInt16]],_ shape:[Int],_ out:[Int]) throws -> [[UInt16]] {
        try autoreleasepool {
            guard shape.count == 4, out.count == 4, batch.allSatisfy({ $0.count == shape.reduce(1,*) }) else { throw Failure.layout(name) }
            let url = root.appendingPathComponent(name).appendingPathExtension(compiled ? "mlmodelc" : "mlpackage")
            let path = compiled ? url : try MLModel.compileModel(at:url)
            defer { if !compiled { try? FileManager.default.removeItem(at:path) } }
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuOnly
            let model = try MLModel(contentsOf:path,configuration:cfg)
            return try batch.map { src in
                try autoreleasepool {
                    let x = try MLMultiArray(shape:shape.map { NSNumber(value:$0) }, dataType:.float32)
                    let p = x.dataPointer.assumingMemoryBound(to:Float.self)
                    for i in src.indices { p[i] = Float(src[i]) }
                    let provider = try MLDictionaryFeatureProvider(dictionary:["codes":MLFeatureValue(multiArray:x)])
                    guard let y = try model.prediction(from:provider).featureValue(for:"result")?.multiArrayValue,
                          y.dataType == .float32, y.shape.map({$0.intValue}) == out else { throw Failure.layout(name) }
                    defer { withExtendedLifetime(y) {} }
                    let values = y.dataPointer.assumingMemoryBound(to:Float.self)
                    let s = y.strides.map { $0.intValue }
                    var buf = [UInt16](repeating:0,count:y.count)
                    for c in 0..<out[1] {
                        for j in 0..<out[2] {
                            let offset = c*s[1]+j*s[2]
                            for i in 0..<out[3] {
                                let v = values[offset+i*s[3]]
                                guard v.isFinite, v >= 0, v <= 65535, v.rounded() == v else { throw Failure.invalidCode(name) }
                                buf[(c*out[2]+j)*out[3]+i] = UInt16(v)
                            }
                        }
                    }
                    return buf
                }
            }
        }
    }

    // Planar RGB and latent codes, batch size one. Channel permutation commutes with the scalar diffusion step.
    func run(_ rgb:[UInt16], progress:(String,[UInt16])->Void) throws -> [UInt16] {
        try runBatch([rgb]) { name, batch in progress(name,batch[0]) }[0]
    }

    // One model load for all regions. Each prediction still has batch dimension 1.
    func runBatch(_ rgb:[[UInt16]], progress:(String,[[UInt16]])->Void) throws -> [[UInt16]] {
        guard (1...4).contains(rgb.count) else { throw Failure.plan }
        let image = [1,3,480,640], latent = [1,profile.channels,60,80]
        let enc = try predict("encoder",rgb,image,latent)
        progress("encoder",enc)
        var x = enc
        var live = [Int:([[UInt16]],[Float])]()
        let saved = Set(stages.compactMap { $0.concat })
        for stage in stages {
            if let key = stage.concat {
                guard let (skip,params) = live.removeValue(forKey:key) else { throw Failure.plan }
                let target = stage.input_q
                for i in x.indices {
                    x[i].reserveCapacity(x[i].count + skip[i].count)
                    for v in skip[i] {
                        let code = (Float(v)-params[0])*params[1]/target[1]+target[0]
                        x[i].append(UInt16(min(65535,max(0,code.rounded(.toNearestOrEven)))))
                    }
                }
            }
            let name = "SD\(stage.k)"
            x = try predict(name,x,stage.shape,stage.out)
            if saved.contains(stage.k) { live[stage.k] = (x,stage.output_q) }
            progress(name,x)
        }
        guard live.isEmpty else { throw Failure.plan }
        x = try enc.indices.map { try profile.step(enc[$0],x[$0]) }
        progress("step",x)
        let result = try predict("decoder",x,latent,image)
        progress("decoder",result)
        return result
    }
}
