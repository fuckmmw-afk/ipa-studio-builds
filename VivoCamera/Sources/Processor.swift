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
        if let m = models[name] { return m }
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc")
        else { throw LocalError("Нет модели " + name) }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = name == "ViTStem" ? .cpuOnly : .all
        let m = try MLModel(contentsOf: url, configuration: cfg)
        models[name] = m
        return m
    }
    private func predict(_ model: MLModel, _ input: MLMultiArray, _ key: String, _ out: String, _ shape: [Int]) throws -> MLMultiArray {
        let f = try MLDictionaryFeatureProvider(dictionary: [key: MLFeatureValue(multiArray: input)])
        guard let y = try model.prediction(from: f).featureValue(for: out)?.multiArrayValue,
              y.dataType == .float32, y.shape.map({$0.intValue}) == shape
        else { throw LocalError("Неожиданный формат " + out) }
        return y
    }
    // Diagnostic view of the quantized L58 response, on a separate crop.
    private func probe(_ raw: UnsafePointer<UInt8>, _ w: Int, _ h: Int, _ orientation: UIImage.Orientation) throws -> (String,UIImage) {
        let net = try load("ViTStem")
        let x = try MLMultiArray(shape: [1,3,288,288], dataType: .float32)
        let s = x.strides.map { $0.intValue }
        let px = x.dataPointer.assumingMemoryBound(to: Float.self)
        for j in 0..<288 {
            for i in 0..<288 {
                let p = ((h/2-144+j)*w+w/2-144+i)*4
                for c in 0..<3 {
                    px[c*s[1]+j*s[2]+i*s[3]] = Float(Int(raw[p+c])*257)
                }
            }
        }
        let start = CACurrentMediaTime()
        let y = try predict(net,x,"rgb","response",[1,16,288,288])
        let ms = (CACurrentMediaTime() - start) * 1000
        let strides = y.strides.map { $0.intValue }
        let ptr = y.dataPointer.assumingMemoryBound(to: Float.self)
        defer { withExtendedLifetime(y) {} }
        var magnitude = [Float](repeating: 0, count: 288*288)
        for c in 0..<16 {
            for j in 0..<288 {
                for i in 0..<288 {
                    let v = ptr[c*strides[1]+j*strides[2]+i*strides[3]]
                    guard v.isFinite else { throw LocalError("ViT L23–58 вернул NaN или Inf") }
                    magnitude[j*288+i] += abs(v - 30716)
                }
            }
        }
        let display = ResponseDisplay.render(magnitude)
        guard let map = CGContext(data: nil, width: 288, height: 288, bitsPerComponent: 8,
                                  bytesPerRow: 288, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0),
              let dest = map.data?.assumingMemoryBound(to: UInt8.self)
        else { throw LocalError("Ошибка карты отклика") }
        for i in display.indices { dest[i] = display[i] }
        guard let image = map.makeImage() else { throw LocalError("Карта недоступна") }
        return (String(format: "ViT L23–58 %.2f мс", ms), UIImage(cgImage: image, scale: 1, orientation: orientation))
    }

    func run(_ photo: UIImage) throws -> (UIImage,String,UIImage?) {
        guard let image = photo.cgImage, image.width >= 640, image.height >= 480 else {
            throw LocalError("Для CNR нужен кадр от 640 × 480")
        }
        let w = image.width, h = image.height
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w*4,
                                  space: space, bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue),
              let pixels = ctx.data?.assumingMemoryBound(to: UInt8.self)
        else { throw LocalError("Недостаточно памяти для кадра") }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        let diagnostic: String
        var feature: UIImage?
        do { (diagnostic,feature) = try probe(pixels,w,h,photo.imageOrientation) }
        catch { diagnostic = "Ошибка ViT L23–58 · " + error.localizedDescription }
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
                }
            }
        }
        guard let cg = dest.makeImage() else { throw LocalError("Ошибка сборки кадра") }
        let result = UIImage(cgImage: cg, scale: photo.scale, orientation: photo.imageOrientation)
        return (result, String(format: "CNR %.2f с\n%@\nСреднее изменение RGB %.2f из 255", inference, diagnostic, Double(absoluteChange)/Double(w*h*3)),feature)
    }
}
