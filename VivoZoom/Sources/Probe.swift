import AVFoundation
import CoreImage
import Photos
import SwiftUI

/// One way of shooting the same scene, cut to the same view.
struct Take: Identifiable {
    let id = UUID()
    let name: String
    let note: String
    let plain: UIImage
    let sharp: UIImage?
}

/// Collects every photo of one request.
private final class Grab: NSObject, AVCapturePhotoCaptureDelegate {
    var photos: [Data] = []
    var sizes: [String] = []
    var problem: String?
    let done = DispatchSemaphore(value: 0)
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        if let error { problem = error.localizedDescription }
        else if let d = photo.fileDataRepresentation() {
            photos.append(d)
            sizes.append("\(photo.resolvedSettings.rawPhotoDimensions.width)x\(photo.resolvedSettings.rawPhotoDimensions.height)")
        }
    }
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor settings: AVCaptureResolvedPhotoSettings, error: Error?) {
        if let error { problem = error.localizedDescription }
        done.signal()
    }
}

/// Shoots one scene the usual way, as a burst of Bayer RAW and as ProRAW. Runs on the camera queue.
final class Probe {
    let session: AVCaptureSession, output: AVCapturePhotoOutput, device: AVCaptureDevice, zoom: Double, frames: [Frame]
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let space = CGColorSpace(name: CGColorSpace.displayP3)!
    private var takes: [Take] = []
    private let say: (String) -> Void

    init(session: AVCaptureSession, output: AVCapturePhotoOutput, device: AVCaptureDevice, zoom: Double, frames: [Frame], say: @escaping (String) -> Void) {
        self.session = session; self.output = output; self.device = device; self.zoom = zoom; self.frames = frames; self.say = say
    }

    private func shoot(_ name: String, _ make: () -> AVCapturePhotoSettings) -> Grab? {
        let grab = Grab(), start = CACurrentMediaTime()
        if let why = Attempt({ self.output.capturePhoto(with: make(), delegate: grab) }) { journal.log("probe.refused", "\(name): \(why)"); return nil }
        guard grab.done.wait(timeout: .now() + 12) == .success else { journal.log("probe.timeout", name); return nil }
        journal.log("probe.shot", String(format: "%@: %d шт %@ %.2f с %@", name, grab.photos.count, grab.sizes.first ?? "", CACurrentMediaTime() - start, grab.problem ?? ""))
        return grab.photos.isEmpty ? nil : grab
    }
    private func setZoom(_ z: Double) {
        guard (try? device.lockForConfiguration()) != nil else { return }
        device.videoZoomFactor = min(device.maxAvailableVideoZoomFactor, max(1, CGFloat(z)))
        device.unlockForConfiguration()
        Thread.sleep(forTimeInterval: 0.35)
    }

    /// Centre crop of `image` that shows 1/`crop` of its width, drawn at the common size.
    private func cut(_ image: CIImage, crop: Double, _ w: Int, _ h: Int) -> Frame? {
        let e = image.extent, cw = e.width / crop, ch = cw * CGFloat(h) / CGFloat(w)
        guard e.width.isFinite, cw >= 32 else { return nil }
        let k = CGFloat(w) / cw
        let moved = image.transformed(by: CGAffineTransform(translationX: -(e.midX - cw / 2), y: -(e.midY - ch / 2)))
        let sized = moved.cropped(to: CGRect(x: -16, y: -16, width: cw + 32, height: ch + 32)).applyingFilter("CILanczosScaleTransform", parameters: [kCIInputScaleKey: k])
        var data = Data(count: w * h * 4)
        data.withUnsafeMutableBytes { context.render(sized, toBitmap: $0.baseAddress!, rowBytes: w * 4, bounds: CGRect(x: 0, y: 0, width: w, height: h), format: .RGBA8, colorSpace: space) }
        return Frame(width: w, height: h, data: data)
    }
    /// The sensor's own data: no noise reduction and no sharpening.
    private func develop(_ dng: Data) -> CIImage? {
        guard let f = CIRAWFilter(imageData: dng, identifierHint: "com.adobe.raw-image") else { return nil }
        f.orientation = .up
        if f.isLuminanceNoiseReductionSupported { f.luminanceNoiseReductionAmount = 0 }
        if f.isColorNoiseReductionSupported { f.colorNoiseReductionAmount = 0.3 }
        if f.isSharpnessSupported { f.sharpnessAmount = 0 }
        if f.isDetailSupported { f.detailAmount = 0 }
        if f.isMoireReductionSupported { f.moireReductionAmount = 0 }
        if f.isLensCorrectionSupported { f.isLensCorrectionEnabled = true }
        return f.outputImage
    }
    /// Same brightness and contrast as the usual photo, so that only the detail differs.
    private func tone(_ f: Frame, like r: Frame) -> Frame {
        var out = [UInt8](f.data)
        let ref = [UInt8](r.data)
        for c in 0..<3 {
            var n = 0.0, a = 0.0, b = 0.0, aa = 0.0, bb = 0.0
            for i in stride(from: c, to: min(out.count, ref.count), by: 28) { let x = Double(out[i]), y = Double(ref[i]); n += 1; a += x; b += y; aa += x * x; bb += y * y }
            let sa = (aa / n - a / n * a / n).squareRoot(), sb = (bb / n - b / n * b / n).squareRoot()
            let gain = min(3, max(0.33, sa > 1 ? sb / sa : 1))
            let table = (0..<256).map { UInt8(min(255, max(0, (Double($0) - a / n) * gain + b / n)) + 0.5) }
            for i in stride(from: c, to: out.count, by: 4) { out[i] = table[Int(out[i])] }
        }
        return Frame(width: f.width, height: f.height, data: Data(out))
    }
    private func merge(_ all: [Frame]) -> (Frame, Int) {
        let first = all[0]
        guard all.count > 1 else { return (first, 1) }
        var out = [UInt8](repeating: 255, count: first.data.count)
        let report = first.data.withUnsafeBytes { p in
            Burst.merge(photo: p.baseAddress!.assumingMemoryBound(to: UInt8.self), count: all.count - 1, frame: { i, use in
                all[i + 1].data.withUnsafeBytes { use($0.baseAddress!.assumingMemoryBound(to: UInt8.self)) }
            }, width: first.width, height: first.height, out: &out)
        }
        journal.log("probe.merged", String(format: "%d/%d weight=%.1f shift=%.0f", report.used, all.count - 1, report.weight, report.shift))
        return (Frame(width: first.width, height: first.height, data: Data(out)), report.used + 1)
    }
    private func keep(_ name: String, _ note: String, _ f: Frame) {
        // Difference of neighbours: noise and texture together, a number for the log only.
        let p = [UInt8](f.data)
        var s = 0
        for i in stride(from: 1, to: p.count - 4, by: 4) { s += abs(Int(p[i]) - Int(p[i + 4])) }
        journal.log("probe.take", String(format: "%@ (%@) %dx%d grain=%.2f", name, note, f.width, f.height, Double(s) / Double(p.count / 4)))
        guard let plain = Enhancer.picture(f) else { return }
        var sharp: UIImage?
        do { sharp = try Enhancer.shared.sharpen(f) } catch { journal.error("probe.sharpen", error) }
        takes.append(Take(name: name, note: note, plain: plain, sharp: sharp))
    }

    func run() -> [Take] {
        let crop = max(1, zoom), w = min(1680, max(832, Int(2 * 4032 / crop))) / 8 * 8, h = w * 3 / 4
        journal.log("probe.begin", String(format: "zoom=%.2f max=%d raw=%@ proraw=%d", zoom, output.maxBracketedCapturePhotoCount,
                                          output.availableRawPhotoPixelFormatTypes.map { "\($0)" }.joined(separator: ","), output.isAppleProRAWSupported ? 1 : 0))
        say("1 из 5: обычное фото")
        var usual: Frame?
        if let g = shoot("photo", {
            let s = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.hevc])
            s.photoQualityPrioritization = .quality
            return s
        }), let i = CIImage(data: g.photos[0]), let f = cut(i, crop: 1, w, h) { usual = f; keep("Обычное", "обработка Apple", f) }

        say("2 из 5: серия с видео")
        let same = frames.compactMap { f -> Frame? in
            f.data.withUnsafeBytes { b in
                guard let c = CGContext(data: UnsafeMutableRawPointer(mutating: b.baseAddress!), width: f.width, height: f.height, bitsPerComponent: 8, bytesPerRow: f.width * 4, space: space, bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue), let i = c.makeImage() else { return nil }
                return cut(CIImage(cgImage: i), crop: 1, w, h)
            }
        }
        if !same.isEmpty { let (m, n) = merge(same); keep("Серия", "\(n) видеокадров", usual.map { tone(m, like: $0) } ?? m) }

        // Bayer RAW is the whole sensor: the zoom must be off, the crop is ours.
        say("3 из 5: серия RAW, держи ровно")
        setZoom(1)
        if let type = output.availableRawPhotoPixelFormatTypes.first(where: { AVCapturePhotoOutput.isBayerRAWPixelFormat($0) }) {
            let count = min(8, max(1, output.maxBracketedCapturePhotoCount))
            var raws: [Data] = []
            for _ in 0..<(count < 6 ? 2 : 1) {
                let g = shoot("bayer x\(count)", {
                    let steps = (0..<count).map { _ in AVCaptureAutoExposureBracketedStillImageSettings.autoExposureSettings(exposureTargetBias: AVCaptureDevice.currentExposureTargetBias) }
                    let s = AVCapturePhotoBracketSettings(rawPixelFormatType: type, processedFormat: nil, bracketedSettings: steps)
                    s.photoQualityPrioritization = .speed
                    s.isLensStabilizationEnabled = self.output.isLensStabilizationDuringBracketedCaptureSupported
                    return s
                }) ?? shoot("bayer x1", {
                    let s = AVCapturePhotoSettings(rawPixelFormatType: type)
                    s.photoQualityPrioritization = .speed
                    return s
                })
                raws += g?.photos ?? []
            }
            let cuts = raws.compactMap { d in autoreleasepool { develop(d).flatMap { cut($0, crop: crop, w, h) } } }
            if let one = cuts.first {
                keep("RAW", "1 кадр", usual.map { tone(one, like: $0) } ?? one)
                if cuts.count > 1 { let (m, n) = merge(cuts); keep("Серия RAW", "\(n) кадров", usual.map { tone(m, like: $0) } ?? m) }
            } else { journal.log("probe.raw", "нет кадров, файлов \(raws.count)") }
        } else { journal.log("probe.raw", "Bayer недоступен") }

        say("4 из 5: ProRAW")
        if output.isAppleProRAWSupported {
            let size = output.maxPhotoDimensions
            session.beginConfiguration(); output.isAppleProRAWEnabled = true; session.commitConfiguration()
            _ = Attempt { self.output.maxPhotoDimensions = size }
            Thread.sleep(forTimeInterval: 0.8)
            if let type = output.availableRawPhotoPixelFormatTypes.first(where: { AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) }),
               let g = shoot("proraw", {
                   let s = AVCapturePhotoSettings(rawPixelFormatType: type)
                   s.photoQualityPrioritization = .balanced
                   s.maxPhotoDimensions = size
                   return s
               }), let f = autoreleasepool(invoking: { develop(g.photos[0]).flatMap { cut($0, crop: crop, w, h) } }) {
                keep("ProRAW", g.sizes[0], usual.map { tone(f, like: $0) } ?? f)
            }
            session.beginConfiguration(); output.isAppleProRAWEnabled = false; session.commitConfiguration()
            _ = Attempt { self.output.maxPhotoDimensions = size }
        }
        setZoom(zoom)
        say("5 из 5: новое сложение RAW")
        Thread.sleep(forTimeInterval: 0.6)      // the light is metered anew
        do {
            let (burst, _) = try RawShooter.shoot(output, device, zoom: crop, RawTuning(), live: { self.session.isRunning })
            let (f, n) = try burst.picture(long: w, single: false)
            keep("Новый RAW", "\(n) кадров", f)
        } catch { journal.error("probe.new", error) }
        journal.log("probe.end", takes.map { $0.name }.joined(separator: ", "))
        return takes
    }
}

struct ProbeView: View {
    let takes: [Take]
    @Environment(\.dismiss) private var dismiss
    @State private var index = 0
    @State private var sharp = false
    @State private var note = ""
    var body: some View {
        VStack(spacing: 12) {
            HStack {
                Button { dismiss() } label: { Label("Камера", systemImage: "chevron.left") }
                Spacer()
                Button(action: save) { Label("Сохранить все", systemImage: "square.and.arrow.down") }
            }
            let t = takes[index]
            ZoomableImage(image: sharp ? (t.sharp ?? t.plain) : t.plain)
            Text(note.isEmpty ? "\(t.name): \(t.note)" : note).font(.footnote)
            Picker("Способ", selection: $index) { ForEach(takes.indices, id: \.self) { Text(takes[$0].name).tag($0) } }.pickerStyle(.menu)
            Toggle("С нейросетью", isOn: $sharp)
            Text("Приблизь одно место и переключай способы: положение сохраняется.").font(.caption).foregroundStyle(.secondary)
        }.padding().background(Color.black.ignoresSafeArea())
    }
    private func save() {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else { DispatchQueue.main.async { note = "Разреши доступ к Фото в Настройках" }; return }
            PHPhotoLibrary.shared().performChanges({
                for t in takes { for i in [t.plain, t.sharp].compactMap({ $0 }) { PHAssetChangeRequest.creationRequestForAsset(from: i) } }
            }) { ok, error in
                if let error { journal.error("probe.save", error) }
                DispatchQueue.main.async { note = ok ? "Сохранено в Фото по порядку: каждый способ без сети и с сетью" : "Не удалось сохранить" }
            }
        }
    }
}
