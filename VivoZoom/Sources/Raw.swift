import AVFoundation
import CoreImage
import ImageIO

struct RawTuning: Equatable {
    var on = true
    /// 0 decides by the light, otherwise 8 or 16.
    var count = 0
    var short = true
}

/// Everything one press of the shutter brought. Worked out once, then kept for "Обработать заново".
final class RawBurst {
    let mosaics: [Mosaic]
    let levels: Fusion.Levels
    let crop: Double            // sensor width / picture width
    let boost: Double           // stops missing because of the short exposure
    private var files: [Data]
    private var plan: Fusion.Plan?
    private var look: (w: Int, h: Int, linear: [Float], toned: [Float])?
    private static let context = CIContext(options: [.cacheIntermediates: false])

    init(mosaics: [Mosaic], files: [Data], levels: Fusion.Levels, crop: Double, boost: Double) {
        self.mosaics = mosaics; self.files = files; self.levels = levels; self.crop = crop; self.boost = boost
    }

    /// The middle of the frame developed by Apple, RGBA floats.
    static func develop(_ dng: Data, crop: Double, _ w: Int, _ h: Int, boost: Double, linear: Bool) -> [Float]? {
        guard let f = CIRAWFilter(imageData: dng, identifierHint: "com.adobe.raw-image") else { return nil }
        f.orientation = .up
        f.exposure = Float(boost)
        // Must stay on the sensor's grid.
        if f.isLensCorrectionSupported { f.isLensCorrectionEnabled = false }
        if linear { f.boostAmount = 0; f.boostShadowAmount = 0; if f.isLocalToneMapSupported { f.localToneMapAmount = 0 } }
        guard let image = f.outputImage else { return nil }
        if linear { journal.log("raw.look", "\(Int(image.extent.width))x\(Int(image.extent.height))") }
        let e = image.extent, cw = e.width / crop, k = CGFloat(w) / cw, ch = CGFloat(h) / k
        guard e.width.isFinite, cw >= 32, let space = CGColorSpace(name: linear ? CGColorSpace.extendedLinearDisplayP3 : CGColorSpace.displayP3) else { return nil }
        let placed = image.transformed(by: CGAffineTransform(translationX: -(e.midX - cw / 2), y: -(e.midY - ch / 2)).concatenating(CGAffineTransform(scaleX: k, y: k)))
        var out = [Float](repeating: 0, count: w * h * 4)
        out.withUnsafeMutableBytes { context.render(placed, toBitmap: $0.baseAddress!, rowBytes: w * 16, bounds: CGRect(x: 0, y: 0, width: w, height: h), format: .RGBAf, colorSpace: space) }
        return out
    }

    /// `long`: width of the result. `single` leaves only the sharpest frame.
    func picture(long: Int, single: Bool, sharpen: Double = 1) throws -> (Frame, Int) {
        let begin = CACurrentMediaTime()
        let w = long, h = long * 3 / 4, scale = Double(long) * crop / Double(4032)
        if plan == nil { plan = Fusion.plan(mosaics, levels) }
        var p = plan!
        let ready = CACurrentMediaTime()
        if look == nil || look!.w != w {
            guard files.indices.contains(p.order[0]) || look != nil else { throw Message("Нет сырого кадра") }
            let file = files[p.order[0]]
            guard let a = autoreleasepool(invoking: { Self.develop(file, crop: crop, w, h, boost: boost, linear: true) }),
                  let b = autoreleasepool(invoking: { Self.develop(file, crop: crop, w, h, boost: boost, linear: false) }) else { throw Message("Не удалось проявить сырой кадр") }
            look = (w, h, a, b)
            // Only the base is ever developed again, the rest is a hundred megabytes for nothing.
            for i in files.indices where i != p.order[0] { files[i] = Data() }
        }
        let shown = CACurrentMediaTime()
        if single { p.order = [p.order[0]]; p.maps = [p.maps[0]]; p.weights = [1]; p.shift = 0 }
        let (merged, r) = Fusion.merge(mosaics, levels, p, scale: scale, width: w, height: h, sharpen: sharpen)
        let joined = CACurrentMediaTime()
        let (bytes, off) = Fusion.grade(merged, linear: look!.linear, toned: look!.toned, width: w, height: h)
        journal.log("raw.merged", String(format: "%d/%d weight=%.1f shift=%.0f base=%d noise=%.5f/%.6f gap=%.1f %dx%d scale=%.2f sharpen=%.1f align=%.2f look=%.2f merge=%.2f grade=%.2f с",
                                         r.used, mosaics.count, r.weight, r.shift, r.base, r.slope, r.floor, off, w, h, scale, sharpen, ready - begin, shown - ready, joined - shown, CACurrentMediaTime() - joined))
        // Far from Apple's picture of the same scene means the sensor data was misread: better the usual photo.
        guard off < 20 else { throw Message(String(format: "RAW: цвета не сошлись (%.0f)", off)) }
        return (Frame(width: w, height: h, data: Data(bytes)), Int(r.weight.rounded()))
    }
    /// What the phone would give from one frame, for "До".
    func before(_ w: Int) -> Frame? {
        let h = w * 3 / 4
        guard let f = files.first(where: { !$0.isEmpty }), let p = Self.develop(f, crop: crop, w, h, boost: boost, linear: false) else { return nil }
        return Frame(width: w, height: h, data: Data(Fusion.plain(p, w, h)))
    }
}

/// Collects one bracket of Bayer frames, keeping only the part around the picture.
private final class RawGrab: NSObject, AVCapturePhotoCaptureDelegate {
    var mosaics: [Mosaic] = [], files: [Data] = [], levels: Fusion.Levels?, meta: [String: Any] = [:]
    var problem: String?
    let crop: Double
    let done = DispatchSemaphore(value: 0)
    init(crop: Double) { self.crop = crop }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        if let error { problem = error.localizedDescription; return }
        guard photo.isRawPhoto, let b = photo.pixelBuffer, let file = photo.fileDataRepresentation() else { problem = "нет сырых данных"; return }
        let red: Int
        switch CVPixelBufferGetPixelFormatType(b) {
        case kCVPixelFormatType_14Bayer_RGGB: red = 0
        case kCVPixelFormatType_14Bayer_GRBG: red = 1
        case kCVPixelFormatType_14Bayer_GBRG: red = 2
        case kCVPixelFormatType_14Bayer_BGGR: red = 3
        case let f: problem = "формат \(f)"; return
        }
        CVPixelBufferLockBaseAddress(b, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(b, .readOnly) }
        let W = CVPixelBufferGetWidth(b), H = CVPixelBufferGetHeight(b), row = CVPixelBufferGetBytesPerRow(b) / 2
        guard let p = CVPixelBufferGetBaseAddress(b)?.assumingMemoryBound(to: UInt16.self), W > 3000 else { problem = "размер \(W)x\(H)"; return }
        // Room for the hand to wander, and more texture to line the frames up.
        let w = min(W, max(1280, Int(Double(W) / crop) + 512)) / 4 * 4, h = min(H, w * 3 / 4) / 4 * 4
        let x0 = (W - w) / 4 * 2, y0 = (H - h) / 4 * 2
        var out = [UInt16](repeating: 0, count: w * h)
        out.withUnsafeMutableBufferPointer { o in for y in 0..<h { (o.baseAddress! + y * w).update(from: p + (y0 + y) * row + x0, count: w) } }
        if levels == nil {
            meta = photo.metadata
            levels = Self.read(photo.metadata, file, out, red)
        }
        mosaics.append(Mosaic(width: w, height: h, red: red, pixels: out))
        files.append(file)
    }
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor settings: AVCaptureResolvedPhotoSettings, error: Error?) {
        if let error { problem = error.localizedDescription }
        done.signal()
    }
    private static func numbers(_ v: Any?) -> [Float] {
        if let n = v as? NSNumber { return [n.floatValue] }
        return (v as? [Any])?.compactMap { ($0 as? NSNumber)?.floatValue } ?? []
    }
    private static func read(_ meta: [String: Any], _ file: Data, _ pixels: [UInt16], _ red: Int) -> Fusion.Levels {
        var l = Fusion.Levels()
        let key = kCGImagePropertyDNGDictionary as String
        var dng = CGImageSourceCreateWithData(file as CFData, nil).flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [String: Any] }?[key] as? [String: Any] ?? [:]
        dng.merge(meta[key] as? [String: Any] ?? [:]) { a, _ in a }
        let black = numbers(dng[kCGImagePropertyDNGBlackLevel as String]), white = numbers(dng[kCGImagePropertyDNGWhiteLevel as String])
        let neutral = numbers(dng[kCGImagePropertyDNGAsShotNeutral as String]), noise = numbers(dng[kCGImagePropertyDNGNoiseProfile as String])
        let some = stride(from: 0, to: pixels.count, by: 37).map { pixels[$0] }.sorted()
        let dark = Float(some[some.count / 1000]), light = Float(some[some.count - 1])
        if let w = white.first, w > 100 { l.white = w } else { l.white = light > 4095 ? 16383 : 4095 }
        if black.count >= 4 { l.black = Array(black.prefix(4)) } else if let b = black.first { l.black = [b, b, b, b] } else { l.black = [Float](repeating: min(dark, l.white / 7), count: 4) }
        if neutral.count >= 3, neutral.prefix(3).allSatisfy({ $0 > 0.05 && $0 <= 2 }) { l.neutral = Array(neutral.prefix(3)) }
        let times = l.fit(dark: dark, light: light)
        // Pairs per colour or one for all; green is the reference.
        if noise.count >= 6 { l.noise = (noise[2], noise[3]) } else if noise.count >= 2 { l.noise = (noise[0], noise[1]) }
        journal.log("raw.levels", String(format: "x%.0f black=%@ white=%.0f neutral=%@ noise=%@ red=%d data=%.0f...%.0f", times, black.map { "\($0)" }.joined(separator: ","), l.white, neutral.map { "\($0)" }.joined(separator: ","),
                                         noise.map { "\($0)" }.joined(separator: ","), red, dark, light))
        return l
    }
}

/// Shoots the RAW burst. Runs on the camera queue and puts zoom and focus back.
enum RawShooter {
    static func shoot(_ output: AVCapturePhotoOutput, _ device: AVCaptureDevice, zoom: Double, _ t: RawTuning, live: () -> Bool) throws -> (RawBurst, [String: Any]) {
        guard let type = output.availableRawPhotoPixelFormatTypes.first(where: { AVCapturePhotoOutput.isBayerRAWPixelFormat($0) }) else { throw Message("RAW недоступен") }
        let begin = CACurrentMediaTime(), format = device.activeFormat
        // Exposure as metered for the zoomed picture.
        let time = CMTimeGetSeconds(device.exposureDuration), iso = Double(device.iso), most = Double(format.maxISO)
        guard time > 0, iso > 0 else { throw Message("Нет экспозиции") }
        var shutter = time
        if t.short { shutter = min(time, max(1.0 / 125, time * iso / most / 2)) }
        shutter = min(CMTimeGetSeconds(format.maxExposureDuration), max(CMTimeGetSeconds(format.minExposureDuration), shutter))
        let gain = min(most, max(Double(format.minISO), iso * time / shutter)), boost = max(0, log2(time * iso / (shutter * gain)))
        let count = t.count > 0 ? t.count : (gain > most * 0.4 ? 16 : 8), one = max(1, min(8, output.maxBracketedCapturePhotoCount))

        let focus = device.focusMode, factor = device.videoZoomFactor
        try device.lockForConfiguration()
        if device.isFocusModeSupported(.locked) { device.focusMode = .locked }
        device.videoZoomFactor = 1
        device.unlockForConfiguration()
        defer {
            if (try? device.lockForConfiguration()) != nil {
                device.videoZoomFactor = factor
                if device.isFocusModeSupported(focus) { device.focusMode = focus }
                device.unlockForConfiguration()
            }
        }
        Thread.sleep(forTimeInterval: 0.2)
        let grab = RawGrab(crop: zoom)
        var tries = 0
        while grab.mosaics.count < count, tries < (count + one - 1) / one + 1, live() {
            tries += 1
            let had = grab.mosaics.count
            let why = Attempt {
                let steps = (0..<one).map { _ in AVCaptureManualExposureBracketedStillImageSettings.manualExposureSettings(exposureDuration: CMTime(seconds: shutter, preferredTimescale: 1_000_000), iso: Float(gain)) }
                let s = AVCapturePhotoBracketSettings(rawPixelFormatType: type, processedFormat: nil, bracketedSettings: steps)
                s.photoQualityPrioritization = .speed
                s.isLensStabilizationEnabled = output.isLensStabilizationDuringBracketedCaptureSupported
                output.capturePhoto(with: s, delegate: grab)
            }
            if let why { journal.log("raw.refused", why); Thread.sleep(forTimeInterval: 0.25); continue }
            guard grab.done.wait(timeout: .now() + 6) == .success else { throw Message("RAW: камера не ответила") }
            if grab.mosaics.count == had { journal.log("raw.empty", grab.problem ?? "?") }
        }
        guard let levels = grab.levels, grab.mosaics.count >= 3 else { throw Message("RAW: кадров \(grab.mosaics.count), \(grab.problem ?? "")") }
        journal.log("raw.taken", String(format: "%d из %d, %dx%d, выдержка 1/%.0f ISO %.0f (было 1/%.0f ISO %.0f, предел %.0f) +%.1f EV, %.2f с", grab.mosaics.count, count, grab.mosaics[0].width, grab.mosaics[0].height,
                                        1 / shutter, gain, 1 / time, iso, most, boost, CACurrentMediaTime() - begin))
        return (RawBurst(mosaics: grab.mosaics, files: grab.files, levels: levels, crop: zoom, boost: boost), grab.meta)
    }
}
