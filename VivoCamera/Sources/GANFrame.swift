import Foundation
import CoreML

// Interleaved sRGB bytes, 4 bytes per pixel. Input and output must not alias.
enum GANFrame {
    enum Failure: Error { case dimensions, invalidOutput, invalidCode }
    struct Span {
        let start: Int
        let destination: Int
        let length: Int
    }
    static func axis(_ n: Int, tile: Int = 544) throws -> [Span] {
        guard [288,480,544,640].contains(tile), (tile...100000).contains(n) else { throw Failure.dimensions }
        let stride = tile-32
        let count = n == tile ? 1 : (n - 16 + stride-1) / stride
        return (0..<count).map { i in
            let d = i * stride
            let origin = i == 0 ? 0 : (i == count-1 ? n-tile : d-16)
            return Span(start: origin,destination: d,length: i == count-1 ? n-d : stride)
        }
    }
    // libvivo_magic.so + 0x4c0d4. Index zero is farthest from the seam.
    static let weights: [Float] = {
        func g(_ i: Int) -> Float {
            let t = (Float(i)+2)/4
            return expf(-0.5*t*t)
        }
        let norm: Float = 0.5/(1-g(15))
        return (0..<16).map { 1-norm*(1-g($0)) }
    }()
    struct Edge {
        let x, y, w, h: Int
        let horizontal, reverse: Bool
        let values: [Float]
        func apply(_ pixels: inout [Float], width: Int, base: Int) {
            for j in 0..<h {
                for i in 0..<w {
                    let k = horizontal ? j : i
                    let a = GANFrame.weights[reverse ? 15-k : k]
                    let p = ((y-base+j)*width+x+i)*3
                    let q = (j*w+i)*3
                    for c in 0..<3 {
                        pixels[p+c] = a*pixels[p+c] + (1-a)*values[q+c]
                    }
                }
            }
        }
    }
    static func run(_ model: MLModel, _ src: UnsafePointer<UInt8>, _ dst: UnsafeMutablePointer<UInt8>,
                    width: Int, height: Int, vit: Bool = false, paired: Bool = true, compute: GANCompute? = nil, url: URL? = nil, log: (String)->Void = { _ in }, progress: (Int,Int) -> Void = { _,_ in }) throws -> (seconds: Double, blocks: Int, changed: Int) {
        let tile = vit ? 288 : 544
        let rows = try axis(height,tile:tile), columns = try axis(width,tile:tile)
        let size = paired ? 2 : 1
        let inputs = try (0..<size).map { _ in
            try MLMultiArray(shape:[1,3,NSNumber(value:tile),NSNumber(value:tile)],dataType:.float32)
        }
        let providers = try inputs.map { input in
            try MLDictionaryFeatureProvider(dictionary:["rgb":MLFeatureValue(multiArray:input)])
        }
        var seconds = 0.0, changed = 0, completed = 0
        var pending = [Edge]()
        var carry = [Float]()
        for row in rows {
            let base = max(0,row.destination-16)
            var band = carry
            band.append(contentsOf: repeatElement(Float.zero,count:row.length*width*3))
            var current = pending
            pending.removeAll(keepingCapacity:true)
            for first in stride(from:0,to:columns.count,by:size) {
                try autoreleasepool {
                    let count = min(size,columns.count-first)
                    for k in 0..<count {
                        let col = columns[first+k]
                        let input = inputs[k]
                        let x = input.dataPointer.assumingMemoryBound(to:Float.self)
                        let a = input.strides.map { $0.intValue }
                        for j in 0..<tile {
                            let off = ((row.start+j)*width+col.start)*4
                            for i in 0..<tile {
                                for c in 0..<3 {
                                    x[c*a[1]+j*a[2]+i*a[3]] = Float(src[off+i*4+c])*257
                                }
                            }
                        }
                    }
                    var chosen = model
                    if let compute = compute, let url = url, count == 2 {
                        chosen = compute.choose(model,url:url,providers:providers,log:log)
                    }
                    let start = ProcessInfo.processInfo.systemUptime
                    let predictions: [MLFeatureProvider]
                    if count == 2 {
                        let batch = MLArrayBatchProvider(array:providers)
                        if let result = try? chosen.predictions(from:batch, options:MLPredictionOptions()), result.count == count {
                            predictions = (0..<count).map { result.features(at:$0) }
                        } else {
                            if let url = url { compute?.reset(url,cpu:model) }
                            predictions = try providers.map { try model.prediction(from:$0) }
                        }
                    } else {
                        predictions = [try model.prediction(from:providers[0])]
                    }
                    seconds += ProcessInfo.processInfo.systemUptime-start
                    for k in 0..<count {
                        let col = columns[first+k]
                        completed += 1
                        progress(completed,rows.count*columns.count)
                        guard let output = predictions[k].featureValue(for:"restored")?.multiArrayValue,
                              output.dataType == .float32, output.shape.map({$0.intValue}) == [1,3,tile,tile]
                        else { throw Failure.invalidOutput }
                        let b = output.strides.map { $0.intValue }
                        let y = output.dataPointer.assumingMemoryBound(to:Float.self)
                        defer { withExtendedLifetime(output) {} }
                        func sample(_ i: Int, _ j: Int, _ c: Int) throws -> Float {
                            let q = (j-row.start)*b[2]+(i-col.start)*b[3]
                            let v = y[q+c*b[1]]
                            guard v.isFinite && v >= 0 && v <= 65535 else { throw Failure.invalidCode }
                            let value = vit ? (v-2590)*0.0008246470824815333 : (v-32768)*5.0324284529779106e-05
                            return min(1,max(0,(value+1)*0.5))
                        }
                        let top = row.destination, left = col.destination
                        let bottom = top+row.length, right = left+col.length
                        for j in top..<bottom {
                            for i in left..<right {
                                let p = ((j-base)*width+i)*3
                                for c in 0..<3 { band[p+c] = try sample(i,j,c) }
                            }
                        }
                        func edge(_ x0:Int, _ y0:Int, _ w:Int, _ h:Int, _ horizontal:Bool, _ reverse:Bool) throws -> Edge {
                            var v = [Float]()
                            v.reserveCapacity(w*h*3)
                            for j in y0..<(y0+h) {
                                for i in x0..<(x0+w) {
                                    for c in 0..<3 { v.append(try sample(i,j,c)) }
                                }
                            }
                            return Edge(x:x0,y:y0,w:w,h:h,horizontal:horizontal,reverse:reverse,values:v)
                        }
                        if top > 0 { current.append(try edge(left,top-16,col.length,16,true,false)) }
                        if left > 0 { current.append(try edge(left-16,top,16,row.length,false,false)) }
                        if right < width { current.append(try edge(right,top,16,row.length,false,true)) }
                        if bottom < height { pending.append(try edge(left,bottom,col.length,16,true,true)) }
                    }
                }
            }
            for edge in current { edge.apply(&band,width:width,base:base) }
            let end = row.destination+row.length
            let stop = end == height ? end : end-16
            for j in base..<stop {
                for i in 0..<width {
                    let off = (j*width+i)*4
                    let p = ((j-base)*width+i)*3
                    for c in 0..<3 {
                        let byte = UInt8((band[p+c]*255).rounded())
                        dst[off+c] = byte
                        if src[off+c] != byte { changed += 1 }
                    }
                    dst[off+3] = 255
                }
            }
            if stop < end { carry = Array(band.suffix(16*width*3)) }
        }
        return (seconds,rows.count*columns.count,changed)
    }
}

// Called on the serial processing queue. Keep only the winner for each model.
final class GANCompute {
    private var selected = [String:MLModel]()
    func choose(_ cpu:MLModel, url:URL, providers:[MLDictionaryFeatureProvider],
                log:(String)->Void) -> MLModel {
        let key = url.path
        if let m = selected[key] { return m }
        let batch = MLArrayBatchProvider(array:providers)
        func measure(_ m:MLModel) throws -> (Double,[Data]) {
            try autoreleasepool {
                _ = try m.predictions(from:batch, options:MLPredictionOptions())
                let start = ProcessInfo.processInfo.systemUptime
                let ys = try m.predictions(from:batch, options:MLPredictionOptions())
                let elapsed = ProcessInfo.processInfo.systemUptime-start
                guard ys.count == providers.count else { throw GANFrame.Failure.invalidOutput }
                let data = try providers.indices.map { k -> Data in
                    guard let a = ys.features(at:k).featureValue(for:"restored")?.multiArrayValue,
                          let x = providers[k].featureValue(for:"rgb")?.multiArrayValue,
                          a.dataType == .float32, a.shape == x.shape, a.strides == x.strides,
                          a.strides.last?.intValue == 1, a.strides[0].intValue == a.count
                    else { throw GANFrame.Failure.invalidOutput }
                    return Data(bytes:a.dataPointer,count:a.count*4)
                }
                return (elapsed,data)
            }
        }
        var best = cpu
        defer { selected[key] = best }
        do {
            let (time,reference) = try measure(cpu)
            var fastest = time
            log("cpuOnly seconds=\(time)")
            for units in [MLComputeUnits.cpuAndNeuralEngine,.cpuAndGPU] {
                do {
                    let config = MLModelConfiguration()
                    config.computeUnits = units
                    let m = try MLModel(contentsOf:url,configuration:config)
                    let (t,out) = try measure(m)
                    let exact = out == reference
                    log("units=\(units.rawValue) seconds=\(t) exact=\(exact)")
                    if exact && t < fastest*0.95 { best = m; fastest = t }
                } catch { log("units=\(units.rawValue) rejected=\(error)") }
            }
        } catch { log("CPU batch unavailable: \(error)") }
        log("selected=\(best.configuration.computeUnits.rawValue)")
        return best
    }
    func reset(_ url:URL, cpu:MLModel) { selected[url.path] = cpu }
}
