import CoreML
import ImageIO
import UIKit
import UniformTypeIdentifiers

struct Tuning: Equatable {
    /// Blur before the network, in real sensor pixels.
    var soften = 0.67
    var amount = 1.0
    /// How far real pixels are stretched before the diffusion model sees them, 0 = off. Smaller invents more.
    var invent = 1.3
    var inventAmount = 1.0
    var gpu = false
    var burst = true
    /// 0: the model may redraw anything, 2: only what the camera could not resolve.
    var fidelity = 2
}

/// One camera frame, RGBA8 in Display P3.
struct Frame {
    let width: Int
    let height: Int
    let data: Data
}

struct Shot {
    let data: Data
    /// Digital magnification on top of the lens, 1 = none.
    let digitalZoom: Double
    let title: String
    var frames: [Frame] = []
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
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: nil) { [weak self] _ in
                journal.log("detail.drop", name.rawValue)
                self?.queue.async { self?.detail = nil }
            }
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
        let order: [MLComputeUnits] = tuning.gpu ? [.cpuAndGPU, .cpuAndNeuralEngine] : [.cpuAndNeuralEngine, .cpuAndGPU]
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
    func warmUp(detail units: MLComputeUnits?) {
        lock.lock(); stopped = false; lock.unlock()
        queue.async {
            _ = try? self.load()
            guard let units else { return }
            do { _ = try self.loadDetail(units) } catch { journal.error("detail.warm", error) }
        }
    }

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

    /// The photo cleaned up with the burst, or nil when there is nothing usable.
    private func merged(_ photo: CGImage, _ shot: Shot, _ space: CGColorSpace) throws -> (CGImage, Int)? {
        guard let first = shot.frames.first else { return nil }
        let w = first.width, h = first.height
        let good = shot.frames.filter { $0.width == w && $0.height == h && $0.data.count == w * h * 4 }
        let shape = Double(w) / Double(h) / (Double(photo.width) / Double(photo.height))
        guard abs(shape - 1) < 0.01 else { journal.log("burst.skip", "\(w)x\(h) не подходит к \(photo.width)x\(photo.height)"); return nil }
        let begin = CACurrentMediaTime()
        let ref = try Self.context(w, h, space), out = try Self.context(w, h, space)
        ref.draw(photo, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let r = ref.data?.assumingMemoryBound(to: UInt8.self), let o = out.data?.assumingMemoryBound(to: UInt8.self) else { return nil }
        let report = try Burst.merge(photo: r, count: good.count, frame: { i, use in
            try self.check()
            good[i].data.withUnsafeBytes { use($0.baseAddress!.assumingMemoryBound(to: UInt8.self)) }
        }, width: w, height: h, out: o)
        withExtendedLifetime(ref) {}
        journal.log("burst.merged", String(format: "used=%d/%d weight=%.1f shift=%.0f size=%dx%d %.2f с", report.used, good.count, report.weight, report.shift, w, h, CACurrentMediaTime() - begin))
        guard report.used > 0, let image = out.makeImage() else { return nil }
        return (image, Int(report.weight.rounded()))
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
        var picture = image, frames = 0
        if tuning.burst, let m = try merged(image, shot, space) { picture = m.0; frames = m.1 }
        let inventing = tuning.invent > 0
        let longest = max(image.width, image.height)
        // How many real pixels the long side holds.
        let real = Double(min(longest, 4032)) / max(1, shot.digitalZoom)
        // The short side must hold one tile. More stretch than asked makes the model soften instead of inventing.
        let least = Double(Detail.tw) * Double(longest) / Double(min(image.width, image.height))
        let long = inventing ? Int(min(4032, max(least, real, min(real * tuning.invent, 2700))).rounded(.up)) : Restore.canvas(longSide: longest, digitalZoom: shot.digitalZoom)
        let scale = Double(long) / Double(max(image.width, image.height))
        var w = Int((Double(image.width) * scale).rounded()), h = Int((Double(image.height) * scale).rounded())
        var input = try Self.context(w, h, space)
        input.draw(picture, in: CGRect(x: 0, y: 0, width: w, height: h))
        func bytes(_ c: CGContext) throws -> UnsafeMutablePointer<UInt8> {
            guard let p = c.data?.assumingMemoryBound(to: UInt8.self) else { throw Message("Не хватает памяти на такой кадр") }
            return p
        }

        let stretch = Double(long) / real
        var sigma = tuning.soften * stretch
        var kept = 1.0
        var invented = 0.0, inventTime = 0.0, tiles = 0
        if inventing {
            let middle = try Self.context(w, h, space)
            let t = CACurrentMediaTime()
            tiles = try Detail.tiles(w, h)
            invented = try invent(try bytes(input), try bytes(middle), w, h, tuning) { p in DispatchQueue.main.async { progress(p * 0.9) } }
            inventTime = CACurrentMediaTime() - t
            if let level = Fidelity.level(tuning.fidelity, frames: frames) {
                kept = Fidelity.tie(try bytes(input), try bytes(middle), width: w, height: h, level)
            }
            withExtendedLifetime(input) {}
            guard let drawn = middle.makeImage() else { throw Message("Не удалось собрать результат") }
            // The small network only sharpens enlarged input, at the original size it would soften.
            let k = min(2, 8064 / Double(max(w, h)))
            w = Int((Double(w) * k).rounded()); h = Int((Double(h) * k).rounded())
            input = try Self.context(w, h, space)
            input.draw(drawn, in: CGRect(x: 0, y: 0, width: w, height: h))
            sigma = tuning.soften * 1.95 * k / 2
        }
        let soft = try Self.context(w, h, space), output = try Self.context(w, h, space)
        let src = try bytes(input), low = try bytes(soft), dst = try bytes(output)
        try Restore.soften(src, low, width: w, height: h, sigma: sigma)
        let infer = Restore.infer(try load())
        var seconds = 0.0
        let change = try Restore.run(src, soft: low, dst, width: w, height: h, amount: Float(tuning.amount), infer: { x in
            try self.check()
            let t = CACurrentMediaTime()
            defer { seconds += CACurrentMediaTime() - t }
            return try infer(x)
        }, progress: { p in DispatchQueue.main.async { progress(inventing ? 0.9 + p * 0.1 : p) } })
        withExtendedLifetime((input, soft)) {}

        guard var result = output.makeImage() else { throw Message("Не удалось собрать результат") }
        let target = inventing ? min(longest, 4032) : min(max(w, h), 4032)
        if target != max(w, h) {
            let k = Double(target) / Double(max(w, h))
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

        let info = String(format: "%@ · %d×%d · %.1f с\nКадров сложено: %d. Дорисовка %.1f, косметика %.1f", shot.title, result.width, result.height,
                          CACurrentMediaTime() - begin, frames, invented, change)
        journal.log("enhance.done", String(format: "in=%dx%d digital=%.2f canvas=%dx%d stretch=%.2f invent=%.1f inventAmount=%.2f tiles=%d inventTime=%.2f inventChange=%.2f soften=%.2f box=%d amount=%.2f model=%.2f total=%.2f change=%.2f frames=%d fidelity=%d kept=%.2f",
                    image.width, image.height, shot.digitalZoom, w, h, stretch, tuning.invent, tuning.inventAmount, tiles, inventTime, invented, tuning.soften, Restore.box(sigma), tuning.amount, seconds, CACurrentMediaTime() - begin, change, frames, tuning.fidelity, kept))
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
