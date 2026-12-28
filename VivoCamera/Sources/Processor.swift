import CoreML
import UIKit

struct LocalError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

// All calls run serially on the capture queue.
final class Processor {
    static let shared = Processor()
    private var models = [String: MLModel]()
    private func load(_ name: String) throws -> MLModel {
        if let m = models[name] { journal.log("model.cached",name); return m }
        journal.log("model.load",name)
        let loadStart = CACurrentMediaTime()
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc")
        else { throw LocalError("Нет модели " + name) }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = ["VivoGAN","VivoViT"].contains(name) ? .cpuOnly : .all
        let m = try MLModel(contentsOf: url, configuration: cfg)
        models[name] = m
        journal.log("model.ready","\(name) units=\(cfg.computeUnits.rawValue) seconds=\(CACurrentMediaTime()-loadStart)")
        return m
    }
    private func predict(_ model: MLModel, _ input: MLMultiArray, _ key: String, _ out: String, _ shape: [Int]) throws -> MLMultiArray {
        let f = try MLDictionaryFeatureProvider(dictionary: [key: MLFeatureValue(multiArray: input)])
        guard let y = try model.prediction(from: f).featureValue(for: out)?.multiArrayValue,
              y.dataType == .float32, y.shape.map({$0.intValue}) == shape
        else { throw LocalError("Неожиданный формат " + out) }
        return y
    }
    private func restore(_ raw: UnsafePointer<UInt8>, _ w: Int, _ h: Int, _ orientation: UIImage.Orientation, mode: VivoMode, fast: Bool, progress: (String) -> Void) throws -> (String,UIImage) {
        let title = mode.rawValue
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let dest = CGContext(data:nil,width:w,height:h,bitsPerComponent:8,bytesPerRow:w*4,
                                  space:space,bitmapInfo:CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue),
              let dst = dest.data?.assumingMemoryBound(to:UInt8.self)
        else { throw LocalError("Не удалось выделить память для обработки") }
        let stats: (seconds:Double,blocks:Int,changed:Int)
        if let profile = mode.profile {
            guard let resources = Bundle.main.resourceURL else { throw SDPipeline.Failure.plan }
            let folder = resources.appendingPathComponent("SD").appendingPathComponent(profile.rawValue)
            let pipeline = try SDPipeline(profile:profile,directory:folder)
            let start = CACurrentMediaTime()
            let blocks = fast ? 1 : 4
            var completed = 0
            var tile = 0
            let changed = try SDFrame.run(raw,dst,inputWidth:w,inputHeight:h,profile:profile,single:fast) { codes in
                tile += 1
                var previous = CACurrentMediaTime()
                return try pipeline.run(codes) { stage, values in
                    completed += 1
                    progress("\(title) · блок \(tile)/\(blocks) · \(completed * 100 / (41*blocks))%")
                    let now = CACurrentMediaTime()
                    journal.log("sd.stage","\(profile) tile=\(tile) stage=\(stage) count=\(values.count) seconds=\(now-previous)")
                    previous = now
                }
            }
            stats = (CACurrentMediaTime()-start,tile,changed)
        } else {
            let model = try load(mode == .vit ? "VivoViT" : "VivoGAN")
            stats = try GANFrame.run(model,raw,dst,width:w,height:h,vit:mode == .vit) { done,total in
                progress("\(title) · блок \(done)/\(total)")
            }
        }
        guard let cg = dest.makeImage() else { throw LocalError("Не удалось собрать результат обработки") }
        var total = 0, visible = 0
        for i in stride(from:0,to:w*h*4,by:4) {
            for c in 0..<3 {
                let delta = abs(Int(raw[i+c])-Int(dst[i+c]))
                total += delta
                if delta >= 4 { visible += 1 }
            }
        }
        let count = Double(w*h*3)
        let info = String(format:"%@ %d×%d · %.2f с · %d бл.\nСредняя ΔRGB %.2f/255 · Δ≥4 у %.1f%%",title,w,h,stats.seconds,stats.blocks,Double(total)/count,Double(visible)*100/count)
        journal.log("model.result",info)
        return (info, UIImage(cgImage:cg,scale:1,orientation:orientation))
    }

    func run(_ photo: UIImage, mode: VivoMode, fast: Bool, progress: (String) -> Void) throws -> (UIImage?,String,UIImage) {
        guard let image = photo.cgImage, image.width >= 640, image.height >= 480 else {
            throw LocalError("Для CNR нужен кадр от 640 × 480")
        }
        let w: Int, h: Int
        if fast && mode.profile != nil {
            w = image.width >= image.height ? 640 : 480
            h = image.width >= image.height ? 480 : 640
        } else if fast {
            let ratio = min(1.0,1024.0/Double(max(image.width,image.height)))
            w = max(544,Int((Double(image.width)*ratio).rounded()))
            h = max(544,Int((Double(image.height)*ratio).rounded()))
        } else {
            w = image.width
            h = image.height
        }
        journal.log("processing.begin","width=\(w) height=\(h) sRGB")
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w*4,
                                  space: space, bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue),
              let pixels = ctx.data?.assumingMemoryBound(to: UInt8.self)
        else { throw LocalError("Недостаточно памяти для кадра") }
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        let (diagnostic,feature) = try restore(pixels,w,h,photo.imageOrientation,mode:mode,fast:fast,progress:progress)
        if fast { return (nil,diagnostic,feature) }
        do {
            progress("Vivo CNR…")
            let net = try load("VivoCNR")
            let x = try MLMultiArray(shape: [1,3,480,640], dataType: .float32)
            let src = x.dataPointer.assumingMemoryBound(to: Float.self)
            let xs = x.strides.map { $0.intValue }
            var inference = 0.0
            var absoluteChange = 0
            // Keep a separate destination so overlapping reads always see the original.
            guard let dest = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w*4,
                                       space: space, bitmapInfo: ctx.bitmapInfo.rawValue),
                  let dst = dest.data?.assumingMemoryBound(to: UInt8.self)
            else { throw LocalError("Недостаточно памяти для результата") }
            defer { withExtendedLifetime(ctx) {} }
            for y in stride(from: 0, to: h, by: 474) {
                for left in stride(from: 0, to: w, by: 634) {
                    try autoreleasepool {
                        let ox = min(w-640,max(0,left-3)), oy = min(h-480,max(0,y-3))
                        journal.log("cnr.tile.begin","src=\(ox),\(oy) dst=\(left),\(y) shape=1x3x480x640")
                        for j in 0..<480 {
                            let row = (oy+j)*w+ox
                            for i in 0..<640 {
                                let s = (row+i)*4
                                let d = j*xs[2]+i*xs[3]
                                for c in 0..<3 { src[d+c*xs[1]] = Float(pixels[s+c])/255 }
                            }
                        }
                        let start = CACurrentMediaTime()
                        let out = try predict(net,x,"rgb","filtered",[1,3,480,640])
                        inference += CACurrentMediaTime() - start
                        let os = out.strides.map { $0.intValue }
                        journal.log("cnr.tile.predict","ms=\((CACurrentMediaTime()-start)*1000) strides=\(os)")
                        let data = out.dataPointer.assumingMemoryBound(to: Float.self)
                        defer { withExtendedLifetime(out) {} }
                        for j in y..<min(y+474,h) {
                            for i in left..<min(left+634,w) {
                                let q = (j-oy)*os[2]+(i-ox)*os[3]
                                let p = (j*w+i)*4
                                for c in 0..<3 {
                                    let v = data[q+c*os[1]]
                                    guard v.isFinite else { throw LocalError("CNR вернул NaN или Inf") }
                                    dst[p+c] = UInt8((max(0,min(1,v))*255).rounded())
                                    absoluteChange += abs(Int(dst[p+c]) - Int(pixels[p+c]))
                                }
                                dst[p+3] = 255
                            }
                        }
                        journal.log("cnr.tile.end","dst=\(left),\(y)")
                    }
                }
            }
            guard let cg = dest.makeImage() else { throw LocalError("Ошибка сборки кадра") }
            let result = UIImage(cgImage: cg, scale: photo.scale, orientation: photo.imageOrientation)
            return (result, String(format: "CNR %.2f с\n%@\nИзменение CNR в RGB %.2f из 255", inference, diagnostic, Double(absoluteChange)/Double(w*h*3)),feature)
        } catch {
            journal.error("cnr",error)
            return (nil,diagnostic + "\nОшибка CNR · " + error.localizedDescription,feature)
        }
    }
}
