import CoreML
import ImageIO
import UIKit
import UniformTypeIdentifiers

struct Tuning: Equatable {
    /// Blur before the network, in real sensor pixels.
    var soften = 0.67
    var amount = 1.0
    /// How far real pixels are stretched before the diffusion model sees them, 0 = off. Smaller invents more.
    var invent = 1.8
    var inventAmount = 1.0
    var neural = false
}

struct Shot {
    let data: Data
    /// Digital magnification on top of the lens, 1 = none.
    let digitalZoom: Double
    let title: String
}

struct Enhanced {
    let before: UIImage
    let after: UIImage
    let data: Data
    let info: String
}

struct Message: LocalizedError {
    let text: String
    init(_ text: String) { self.text = text }
    var errorDescription: String? { text }
}

final class Enhancer {
    static let shared = Enhancer()
    private let queue = DispatchQueue(label: "enhancer", qos: .userInitiated)
    private var model: MLModel?
    private var detail: (units: MLComputeUnits, net: Detail)?
    private let lock = NSLock()
    private var stopped = false

    init() {
        for name in [UIApplication.didReceiveMemoryWarningNotification, UIApplication.didEnterBackgroundNotification] {
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: nil) { [weak self] _ in self?.queue.async { self?.detail = nil } }
        }
    }
    func cancel() { lock.lock(); stopped = true; lock.unlock() }
    private func check() throws {
        lock.lock(); defer { lock.unlock() }
        if stopped { throw Message("Отменено") }
    }

    private func loadDetail(_ units: MLComputeUnits) throws -> Detail {
        if let detail, detail.units == units { return detail.net }
        detail = nil
        guard let plan = Bundle.main.url(forResource: "DetailPlan", withExtension: "json") else { throw Message("В приложении нет модели дорисовки") }
        let config = MLModelConfiguration()
        config.computeUnits = units
        let start = CACurrentMediaTime()
        let models = try (0..<6).map { i -> MLModel in
            try check()
            guard let url = Bundle.main.url(forResource: "Detail\(i)", withExtension: "mlmodelc") else { throw Message("В приложении нет модели дорисовки") }
            return try MLModel(contentsOf: url, configuration: config)
        }
        let net = try Detail(plan: plan, models: models)
        journal.log("detail.ready", String(format: "units=%d %.2f с", units.rawValue, CACurrentMediaTime() - start))
        detail = (units, net)
        return net
    }

    /// The chosen processor first, then the other one if it fails or returns garbage.
    private func invent(_ src: UnsafePointer<UInt8>, _ dst: UnsafeMutablePointer<UInt8>, _ w: Int, _ h: Int, _ tuning: Tuning, _ progress: (Double) -> Void) throws -> Double {
        let order: [MLComputeUnits] = tuning.neural ? [.cpuAndNeuralEngine, .cpuAndGPU] : [.cpuAndGPU, .cpuAndNeuralEngine]
        var last: Error = Message("Модель дорисовки не загрузилась")
        for units in order {
            do {
                let net = try loadDetail(units)
                return try Detail.run(src, dst, width: w, height: h, amount: Float(tuning.inventAmount),
                                      infer: { try self.check(); return try net.predict($0) }, progress: progress)
            } catch {
                try check()
                journal.error("detail.units\(units.rawValue)", error)
                detail = nil
                last = error
            }
        }
        throw last
    }

    private func load() throws -> MLModel {
        if let model { return model }
        guard let url = Bundle.main.url(forResource: "ZoomUNet", withExtension: "mlmodelc") else { throw Message("В приложении нет модели") }
        var last: Error = Message("Модель не загрузилась")
        for units in [MLComputeUnits.cpuAndNeuralEngine, .all, .cpuOnly] {
            let config = MLModelConfiguration()
            config.computeUnits = units
            let start = CACurrentMediaTime()
            do {
                let m = try MLModel(contentsOf: url, configuration: config)
                journal.log("model.ready", String(format: "units=%d %.2f с", units.rawValue, CACurrentMediaTime() - start))
                model = m
                return m
            } catch { journal.error("model.load", error); last = error }
        }
        throw last
    }
    /// The first load compiles for the Neural Engine, so do it before the first photo.
    func warmUp() { queue.async { _ = try? self.load() } }

    static func digitalZoom(_ data: Data) -> Double {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let exif = props[kCGImagePropertyExifDictionary] as? [CFString: Any],
              let z = exif[kCGImagePropertyExifDigitalZoomRatio] as? Double, z.isFinite, z >= 1 else { return 1 }
        return z
    }

    private static func context(_ w: Int, _ h: Int, _ space: CGColorSpace) throws -> CGContext {
        guard let c = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: space,
                                bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue)
        else { throw Message("Не хватает памяти на такой кадр") }
        c.interpolationQuality = .high
        return c
    }

    func run(_ shot: Shot, _ tuning: Tuning, progress: @escaping (Double) -> Void, done: @escaping (Result<Enhanced, Error>) -> Void) {
        lock.lock(); stopped = false; lock.unlock()
        queue.async {
            let result = Result { try autoreleasepool { try self.process(shot, tuning, progress) } }
            if case .failure(let e) = result { journal.error("enhance", e) }
            DispatchQueue.main.async { done(result) }
        }
    }

    private func process(_ shot: Shot, _ tuning: Tuning, _ progress: @escaping (Double) -> Void) throws -> Enhanced {
        let begin = CACurrentMediaTime()
        guard let source = CGImageSourceCreateWithData(shot.data as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw Message("Не удалось прочитать фото") }
        var props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] ?? [:]
        let orientation = UIImage.Orientation(exif: props[kCGImagePropertyOrientation] as? UInt32 ?? 1)

        // Work in the photo's own RGB space, so wide colour survives.
        let own = image.colorSpace.flatMap { $0.model == .rgb && $0.supportsOutput ? $0 : nil }
        let space = own ?? CGColorSpace(name: CGColorSpace.displayP3)!
        let inventing = tuning.invent > 0
        let longest = max(image.width, image.height)
        // How many real pixels the long side holds.
        let real = Double(min(longest, 4032)) / max(1, shot.digitalZoom)
        let long = inventing ? Int(min(4032, max(1216, real * tuning.invent)).rounded()) : Restore.canvas(longSide: longest, digitalZoom: shot.digitalZoom)
        let scale = Double(long) / Double(max(image.width, image.height))
        let w = Int((Double(image.width) * scale).rounded()), h = Int((Double(image.height) * scale).rounded())
        let input = try Self.context(w, h, space)
        input.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        let soft = try Self.context(w, h, space), output = try Self.context(w, h, space)
        guard let src = input.data?.assumingMemoryBound(to: UInt8.self), let low = soft.data?.assumingMemoryBound(to: UInt8.self), let dst = output.data?.assumingMemoryBound(to: UInt8.self)
        else { throw Message("Не хватает памяти на такой кадр") }

        let stretch = Double(long) / real
        var base = src, invented = 0.0, inventTime = 0.0, tiles = 0
        let middle = inventing ? try Self.context(w, h, space) : nil
        if let middle {
            guard let mid = middle.data?.assumingMemoryBound(to: UInt8.self) else { throw Message("Не хватает памяти на такой кадр") }
            let t = CACurrentMediaTime()
            tiles = try Detail.tiles(w, h)
            invented = try invent(src, mid, w, h, tuning) { p in DispatchQueue.main.async { progress(p * 0.95) } }
            inventTime = CACurrentMediaTime() - t
            base = mid
        }
        // The diffusion result is already denoised, so it needs a lighter blur.
        let sigma = tuning.soften * stretch * (inventing ? 0.8 : 1)
        try Restore.soften(base, low, width: w, height: h, sigma: sigma)
        let infer = Restore.infer(try load())
        var seconds = 0.0
        let change = try Restore.run(base, soft: low, dst, width: w, height: h, amount: Float(tuning.amount), infer: { x in
            try self.check()
            let t = CACurrentMediaTime()
            defer { seconds += CACurrentMediaTime() - t }
            return try infer(x)
        }, progress: { p in DispatchQueue.main.async { progress(inventing ? 0.95 + p * 0.05 : p) } })
        if let middle { withExtendedLifetime(middle) {} }
        withExtendedLifetime((input, soft)) {}

        guard var result = output.makeImage() else { throw Message("Не удалось собрать результат") }
        let target = inventing ? min(longest, 4032) : min(long, 4032)
        if target != long {
            let k = Double(target) / Double(long)
            let small = try Self.context(Int((Double(w) * k).rounded()), Int((Double(h) * k).rounded()), space)
            small.draw(result, in: CGRect(x: 0, y: 0, width: small.width, height: small.height))
            guard let c = small.makeImage() else { throw Message("Не удалось собрать результат") }
            result = c
        }

        for key in [kCGImagePropertyPixelWidth, kCGImagePropertyPixelHeight, kCGImagePropertyDepth, kCGImagePropertyColorModel, kCGImagePropertyProfileName] { props[key] = nil }
        if var exif = props[kCGImagePropertyExifDictionary] as? [CFString: Any] {
            exif[kCGImagePropertyExifPixelXDimension] = result.width
            exif[kCGImagePropertyExifPixelYDimension] = result.height
            props[kCGImagePropertyExifDictionary] = exif
        }
        props[kCGImageDestinationLossyCompressionQuality] = 0.93
        let file = NSMutableData()
        guard let writer = CGImageDestinationCreateWithData(file, UTType.heic.identifier as CFString, 1, nil) else { throw Message("Не удалось создать HEIC") }
        CGImageDestinationAddImage(writer, result, props as CFDictionary)
        guard CGImageDestinationFinalize(writer) else { throw Message("Не удалось сохранить HEIC") }

        let info = String(format: "%@ · %d×%d · %.1f с\nДорисовка %.1f, косметика %.1f из 255", shot.title, result.width, result.height,
                          CACurrentMediaTime() - begin, invented, change)
        journal.log("enhance.done", String(format: "in=%dx%d digital=%.2f canvas=%dx%d stretch=%.2f invent=%.1f inventAmount=%.2f tiles=%d inventTime=%.2f inventChange=%.2f soften=%.2f box=%d amount=%.2f model=%.2f total=%.2f change=%.2f",
                    image.width, image.height, shot.digitalZoom, w, h, stretch, tuning.invent, tuning.inventAmount, tiles, inventTime, invented, tuning.soften, Restore.box(sigma), tuning.amount, seconds, CACurrentMediaTime() - begin, change))
        return Enhanced(before: UIImage(cgImage: image, scale: 1, orientation: orientation),
                        after: UIImage(cgImage: result, scale: 1, orientation: orientation), data: file as Data, info: info)
    }
}

extension UIImage.Orientation {
    init(exif: UInt32) {
        switch exif {
        case 2: self = .upMirrored
        case 3: self = .down
        case 4: self = .downMirrored
        case 5: self = .leftMirrored
        case 6: self = .right
        case 7: self = .rightMirrored
        case 8: self = .left
        default: self = .up
        }
    }
}
