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
    /// Fast engine: true = the small x4 networks, false = Stable Diffusion with cosmetics.
    var fast = true
    /// 0 picks by the burst, 1 texture (PLKSR), 2 clean (Real-ESRGAN).
    var look = 0
    var burst = true
    /// Sharpening of the merged RAW burst.
    var crisp = 1.0
    /// 0: the model may redraw anything, 2: only what the camera could not resolve.
    var fidelity = 2
    /// Small letters stay as the camera saw them: 0 off, 1 usual, 2 strict.
    var letters = 1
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
    var raw: RawBurst?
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
    private var small: [String: MLModel] = [:]
    private func quick(_ name: String, gpu: Bool) throws -> MLModel {
        let key = name + (gpu ? "g" : "n")
        if let m = small[key] { return m }
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else { throw Message("В приложении нет модели \(name)") }
        let config = MLModelConfiguration()
        config.computeUnits = gpu ? .cpuAndGPU : .cpuAndNeuralEngine
        let start = CACurrentMediaTime(), m = try MLModel(contentsOf: url, configuration: config)
        journal.log("quick.ready", String(format: "%@ units=%d %.2f с", name, config.computeUnits.rawValue, CACurrentMediaTime() - start))
        small[key] = m
        return m
    }
    private func pass(_ name: String, _ src: CGContext, _ space: CGColorSpace, gpu: Bool, _ progress: (Double) -> Void = { _ in }) throws -> CGContext {
        let big = try Self.context(src.width * 4, src.height * 4, space)
        guard let a = src.data?.assumingMemoryBound(to: UInt8.self), let b = big.data?.assumingMemoryBound(to: UInt8.self) else { throw Message("Не хватает памяти на такой кадр") }
        var last: Error?
        for g in [gpu, !gpu] {
            do {
                let m = try quick(name, gpu: g)
                try Quick.run(a, b, width: src.width, height: src.height, tile: 416, 312, infer: { try self.check(); return try Quick.infer(m, $0) }, progress: progress)
                return big
            } catch { try check(); journal.error("quick", error); last = error }
        }
        throw last!
    }
    static func picture(_ f: Frame) -> UIImage? {
        guard let c = try? context(f.width, f.height, CGColorSpace(name: CGColorSpace.displayP3)!) else { return nil }
        f.data.withUnsafeBytes { c.data!.copyMemory(from: $0.baseAddress!, byteCount: f.data.count) }
        return c.makeImage().map { UIImage(cgImage: $0, scale: 1, orientation: .right) }
    }
    /// The fast engine over one frame, for the RAW comparison.
    func sharpen(_ f: Frame) throws -> UIImage {
        lock.lock(); stopped = false; lock.unlock()
        return try queue.sync {
            guard let image = Self.picture(f)?.cgImage else { throw Message("Не удалось прочитать кадр") }
            let r = try fastDraw(image, long: max(f.width * 3 / 5, 416), out: f.width * 2, space: CGColorSpace(name: CGColorSpace.displayP3)!, Tuning(look: 1), frames: 8) { _ in }
            return UIImage(cgImage: r.0, scale: 1, orientation: .right)
        }
    }
    /// `long`: real pixels on the long side, what the network was trained to enlarge.
    private func fastDraw(_ picture: CGImage, long: Int, out: Int, space: CGColorSpace, _ t: Tuning, frames: Int, _ progress: (Double) -> Void) throws -> (CGImage, String) {
        let W = Double(picture.width), H = Double(picture.height), box = CGRect(x: 0, y: 0, width: 1, height: 1)
        let k = max(Double(long) / max(W, H), 416 / W, 312 / H)
        func size(_ k: Double) -> CGRect { box.applying(CGAffineTransform(scaleX: (W * k).rounded(.up), y: (H * k).rounded(.up))) }
        var r = size(k)
        let input = try Self.context(Int(r.width), Int(r.height), space)
        input.draw(picture, in: r)
        // Texture out of a lone noisy photo would be texture out of noise.
        let first = t.look == 1 || (t.look == 0 && frames >= 4) ? "Sharp" : "LiveSmall"
        let start = CACurrentMediaTime()
        var big = try pass(first, input, space, gpu: t.gpu) { progress($0 * 0.7) }
        let sigma: Double = t.fidelity == 2 ? 0.8 : (t.fidelity == 1 ? 2 : 0)
        var fixed = 0.0, saved = 0.0
        func plain(_ small: CGContext, _ large: CGContext, _ also: (UnsafePointer<UInt8>, UnsafeMutablePointer<UInt8>) -> Void) {
            guard let a = small.data?.assumingMemoryBound(to: UInt8.self), let b = large.data?.assumingMemoryBound(to: UInt8.self) else { return }
            let trust = t.letters > 0 ? Quick.trust(a, b, width: small.width, height: small.height, tolerance: t.letters == 2 ? 4 : 6) : nil
            also(a, b)
            if let trust { saved = max(saved, Quick.restore(a, b, width: small.width, height: small.height, trust: trust)) }
        }
        plain(input, big) { a, b in if sigma > 0 { fixed = Quick.anchor(a, b, width: input.width, height: input.height, sigma: sigma) } }
        let middle = CACurrentMediaTime()
        var note = String(format: "%@ %dx%d %.2f с anchor=%.2f", first, input.width, input.height, middle - start, fixed)
        // At long zoom one pass does not fill 12 Mp: the second one keeps the edges sharp.
        if Double(max(big.width, big.height)) < Double(out) * 0.75, let half = big.makeImage() {
            r = size(max(Double(out) / 4 / max(W, H), 416 / W, 312 / H))
            let again = try Self.context(Int(r.width), Int(r.height), space)
            again.draw(half, in: r)
            big = try pass("LiveSmall", again, space, gpu: t.gpu) { progress(0.7 + $0 * 0.25) }
            plain(again, big) { _, _ in }
            note += String(format: ", второй проход %dx%d %.2f с", again.width, again.height, CACurrentMediaTime() - middle)
        }
        note += String(format: ", надписи %.0f%%", saved * 100)
        guard let drawn = big.makeImage() else { throw Message("Не удалось собрать результат") }
        r = size(Double(out) / max(W, H))
        let final = try Self.context(Int(r.width), Int(r.height), space)
        final.draw(drawn, in: r)
        if t.inventAmount < 0.99 { final.setAlpha(1 - t.inventAmount); final.draw(picture, in: r) }
        guard let result = final.makeImage() else { throw Message("Не удалось собрать результат") }
        return (result, note)
    }
    func warmQuick(gpu: Bool) {
        queue.async { for n in ["Sharp", "LiveSmall"] { do { _ = try self.quick(n, gpu: gpu) } catch { journal.error("quick.warm", error) } } }
    }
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

    static func file(_ result: CGImage, _ all: [CFString: Any]) throws -> Data {
        var props = all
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
        return file as Data
    }

    private func process(_ shot: Shot, _ tuning: Tuning, _ progress: @escaping (Double) -> Void) throws -> Enhanced {
        let begin = CACurrentMediaTime()
        guard let source = CGImageSourceCreateWithData(shot.data as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw Message("Не удалось прочитать фото") }
        let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] ?? [:]
        let orientation = UIImage.Orientation(exif: props[kCGImagePropertyOrientation] as? UInt32 ?? 1)

        // Work in the photo's own RGB space, so wide colour survives.
        let own = image.colorSpace.flatMap { $0.model == .rgb && $0.supportsOutput ? $0 : nil }
        let space = own ?? CGColorSpace(name: CGColorSpace.displayP3)!
        var picture = image, frames = 0
        // A RAW burst fills the whole sensor, the photo next to it is only a preview.
        let longest = shot.raw == nil ? max(image.width, image.height) : 4032
        if let raw = shot.raw {
            let long = Int(min(Double(longest) / max(1, shot.digitalZoom) * 0.75, 1700)) / 8 * 8
            do {
                let (f, n) = try raw.picture(long: max(416, long), single: !tuning.burst, sharpen: tuning.crisp)
                guard let p = Self.picture(f)?.cgImage else { throw Message("Не удалось собрать сырые кадры") }
                picture = p; frames = n
            } catch {
                // The photo inside the shot is one frame developed by Apple: plainer, but never broken.
                journal.error("raw", error)
                frames = 1
            }
            try check()
        } else if tuning.burst, let m = try merged(image, shot, space) { picture = m.0; frames = m.1 }
        if tuning.fast {
            // The sensor sits under a quad filter: its 48 Mp pixels are softer than they count, hence 0.75 below.
            let real = Double(min(longest, 4032)) / max(1, shot.digitalZoom)
            let (result, note) = try fastDraw(picture, long: Int(min(real * 0.75, 1700)), out: min(longest, 4032), space: space, tuning, frames: frames) { p in DispatchQueue.main.async { progress(p) } }
            let file = try Self.file(result, props)
            let seconds = CACurrentMediaTime() - begin
            journal.log("fast.done", String(format: "in=%dx%d digital=%.2f real=%.0f frames=%d look=%d fidelity=%d total=%.2f с: %@", image.width, image.height, shot.digitalZoom, real, frames, tuning.look, tuning.fidelity, seconds, note))
            return Enhanced(before: UIImage(cgImage: image, scale: 1, orientation: orientation), after: UIImage(cgImage: result, scale: 1, orientation: orientation), data: file,
                            info: String(format: "%@ · %d×%d · %.1f с\nКадров сложено: %d%@. Быстрая сеть", shot.title, result.width, result.height, seconds, frames, shot.raw == nil ? "" : (frames > 1 || !tuning.burst ? " (RAW)" : " (RAW не сложился)")))
        }
        let inventing = tuning.invent > 0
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

        let file = try Self.file(result, props)

        let info = String(format: "%@ · %d×%d · %.1f с\nКадров сложено: %d. Дорисовка %.1f, косметика %.1f", shot.title, result.width, result.height,
                          CACurrentMediaTime() - begin, frames, invented, change)
        journal.log("enhance.done", String(format: "in=%dx%d digital=%.2f canvas=%dx%d stretch=%.2f invent=%.1f inventAmount=%.2f tiles=%d inventTime=%.2f inventChange=%.2f soften=%.2f box=%d amount=%.2f model=%.2f total=%.2f change=%.2f frames=%d fidelity=%d kept=%.2f",
                    image.width, image.height, shot.digitalZoom, w, h, stretch, tuning.invent, tuning.inventAmount, tiles, inventTime, invented, tuning.soften, Restore.box(sigma), tuning.amount, seconds, CACurrentMediaTime() - begin, change, frames, tuning.fidelity, kept))
        return Enhanced(before: UIImage(cgImage: image, scale: 1, orientation: orientation),
                        after: UIImage(cgImage: result, scale: 1, orientation: orientation), data: file, info: info)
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
