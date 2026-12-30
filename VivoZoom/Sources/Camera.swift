import AVFoundation
import CoreImage
import UIKit

struct Lens: Identifiable, Equatable {
    let device: AVCaptureDevice
    /// Magnification relative to the main camera.
    let factor: Double
    var id: String { device.uniqueID }
    var name: String {
        factor < 1 ? String(format: "%.1f×", factor) : "\(Int(factor.rounded()))×"
    }
}

final class Camera: NSObject, ObservableObject, AVCapturePhotoCaptureDelegate, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "camera")
    private let output = AVCapturePhotoOutput()
    private var input: AVCaptureDeviceInput?
    // Burst: single camera frames, taken right before the photo. Touched only on `frameQueue`.
    private let video = AVCaptureVideoDataOutput()
    private let frameQueue = DispatchQueue(label: "camera.frames", qos: .userInitiated)
    private let context = CIContext(options: [.cacheIntermediates: false])
    private var frames: [Frame] = []
    private var missing = 0
    private var frameSide = 0
    private var frameNote = ""
    private var round = 0
    private var collected: (() -> Void)?
    private var wanted = false
    // Frames kept while aiming, so the shutter does not have to wait for them.
    private var ring: [Frame] = []
    private var ringAt = 0.0
    private var aim = (digital: 1.0, native: 1.0, count: 0)
    let live = Live()
    private var tuning = LiveTuning()
    private var pendingZoom = (digital: 1.0, total: 1.0)
    private var completion: ((Result<Shot, Error>) -> Void)?

    @Published var lenses: [Lens] = []
    @Published var lens: Lens?
    @Published var zoom = 1.0          // digital, on top of the lens
    @Published var ready = false
    @Published var denied = false
    @Published var error: String?
    /// Hides the viewfinder while the zoom is off for the RAW burst.
    @Published var cover: UIImage?

    let maxDigital = 12.0
    var limit: Double { min(maxDigital, Double(lens?.device.maxAvailableVideoZoomFactor ?? 1)) }
    var total: Double { zoom * (lens?.factor ?? 1) }

    func start() {
        wanted = true
        AVCaptureDevice.requestAccess(for: .video) { ok in
            DispatchQueue.main.async {
                self.denied = !ok
                guard ok, self.wanted else { return }
                if self.lenses.isEmpty { self.discover() }
                guard let lens = self.lens ?? self.lenses.last else { self.error = "Камера недоступна"; return }
                if self.input == nil { self.choose(lens) } else { self.resume() }
            }
        }
    }
    private func discover() {
        let found = AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInUltraWideCamera, .builtInWideAngleCamera, .builtInTelephotoCamera],
                                                     mediaType: .video, position: .back).devices
        func tangent(_ d: AVCaptureDevice) -> Double { tan(Double(d.activeFormat.videoFieldOfView) * .pi / 360) }
        guard let main = found.first(where: { $0.deviceType == .builtInWideAngleCamera }) else { return }
        lenses = found.map { d in
            let f = d == main ? 1 : tangent(main) / tangent(d)
            return Lens(device: d, factor: f.isFinite && f > 0 ? (f >= 1 ? f.rounded() : (f * 10).rounded() / 10) : 1)
        }.sorted { $0.factor < $1.factor }
        journal.log("lenses", lenses.map { "\($0.name) fov=\($0.device.activeFormat.videoFieldOfView)" }.joined(separator: ", "))
    }
    private func resume() {
        queue.async {
            if !self.session.isRunning { self.session.startRunning() }
            let on = self.session.isRunning
            DispatchQueue.main.async { self.ready = on && self.wanted; self.refresh(); if !on { self.error = "Камера занята другим приложением" } }
        }
    }
    func stop() {
        wanted = false
        ready = false
        refresh()
        queue.async { if self.session.isRunning { self.session.stopRunning() } }
    }
    /// `early`: how many frames to keep ready, 0 = shoot the burst after the shutter.
    func configure(_ t: LiveTuning, early: Int) {
        tuning = t
        aimCount = early
        refresh()
    }
    private var aimCount = 0
    /// Tells the frame queue and the viewfinder about the current zoom. Main thread.
    private func refresh() {
        let native = max(1, Double(lens?.device.activeFormat.secondaryNativeResolutionZoomFactors.last ?? 1))
        let next = (digital: zoom, native: native, count: ready ? aimCount : 0)
        frameQueue.async {
            if next.digital != self.aim.digital || next.count != self.aim.count || next.native != self.aim.native { self.ring = [] }
            self.aim = next
        }
        live.update(tuning, total: total, running: ready)
    }
    func choose(_ lens: Lens, zoom start: Double = 1) {
        ready = false
        refresh()
        error = nil
        queue.async {
            do {
                let new = try AVCaptureDeviceInput(device: lens.device)
                self.session.beginConfiguration()
                self.session.sessionPreset = .photo
                let old = self.input
                if let old { self.session.removeInput(old) }
                guard self.session.canAddInput(new) else {
                    if let old, self.session.canAddInput(old) { self.session.addInput(old) }
                    self.session.commitConfiguration()
                    throw Message("Не удалось переключить объектив")
                }
                self.session.addInput(new)
                self.input = new
                if self.session.outputs.isEmpty {
                    guard self.session.canAddOutput(self.output) else { self.session.commitConfiguration(); throw Message("Съёмка недоступна") }
                    self.session.addOutput(self.output)
                }
                if !self.session.outputs.contains(self.video), self.session.canAddOutput(self.video) {
                    self.session.addOutput(self.video)
                    self.video.alwaysDiscardsLateVideoFrames = true
                    self.video.automaticallyConfiguresOutputBufferDimensions = false
                    self.video.deliversPreviewSizedOutputBuffers = false
                    self.video.setSampleBufferDelegate(self, queue: self.frameQueue)
                }
                self.output.maxPhotoQualityPrioritization = .quality
                self.session.commitConfiguration()
                if let best = Self.dimensions(lens.device, full: true) { self.output.maxPhotoDimensions = best }
                let z = self.apply(start, lens.device)
                DispatchQueue.main.async { self.lens = lens; self.zoom = z }
                self.resume()
                journal.log("lens", "\(lens.name) max=\(lens.device.maxAvailableVideoZoomFactor) native=\(lens.device.activeFormat.secondaryNativeResolutionZoomFactors) sizes=\(lens.device.activeFormat.supportedMaxPhotoDimensions.map { "\($0.width)x\($0.height)" })")
            } catch { self.fail(error) }
        }
    }
    private static func dimensions(_ d: AVCaptureDevice, full: Bool) -> CMVideoDimensions? {
        let all = d.activeFormat.supportedMaxPhotoDimensions.sorted { $0.width < $1.width }
        return full ? all.last : (all.last { $0.width <= 4100 } ?? all.first)
    }
    @discardableResult private func apply(_ value: Double, _ d: AVCaptureDevice) -> Double {
        guard (try? d.lockForConfiguration()) != nil else { return Double(d.videoZoomFactor) }
        defer { d.unlockForConfiguration() }
        d.videoZoomFactor = min(d.maxAvailableVideoZoomFactor, max(d.minAvailableVideoZoomFactor, CGFloat(value)))
        return Double(d.videoZoomFactor)
    }
    func setZoom(_ value: Double) {
        zoom = min(limit, max(1, value))
        let z = zoom
        refresh()
        queue.async { if let d = self.input?.device { self.apply(z, d) } }
    }
    /// Zoom relative to the main camera, switching to the longest lens that can do it.
    func setTotal(_ value: Double) {
        guard let best = lenses.last(where: { $0.factor <= value + 0.01 }) else { return }
        if best == lens { setZoom(value / best.factor) } else { choose(best, zoom: value / best.factor) }
    }
    /// Collects `count` frames, scaled so that every real pixel gets two.
    private func collect(_ count: Int, side: Int, then: @escaping () -> Void) {
        frameQueue.async {
            self.frames = []
            self.missing = count
            self.frameSide = side
            self.frameNote = ""
            self.collected = then
            self.round += 1
            let mine = self.round
            self.frameQueue.asyncAfter(deadline: .now() + 1.5) { if self.round == mine, self.collected != nil { self.finishFrames() } }
        }
    }
    private func finishFrames() {
        let then = collected
        collected = nil
        missing = 0
        then?()
    }
    /// Sensor frame reduced to `w` x `h`, RGBA8 in Display P3.
    private func render(_ pixels: CVPixelBuffer, _ w: Int, _ h: Int, _ p: UnsafeMutableRawPointer) {
        let image = CIImage(cvPixelBuffer: pixels)
        context.render(image.samplingLinear().transformed(by: CGAffineTransform(scaleX: CGFloat(w) / image.extent.width, y: CGFloat(h) / image.extent.height)),
                       toBitmap: p, rowBytes: w * 4, bounds: CGRect(x: 0, y: 0, width: w, height: h),
                       format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.displayP3)!)
    }
    /// Brightness only, straight from the camera's buffer: a fraction of the cost of a colour picture.
    private func light(_ pixels: CVPixelBuffer, _ w: Int, _ h: Int) -> Burst.Gray {
        let kind = CVPixelBufferGetPixelFormatType(pixels), W = CVPixelBufferGetWidth(pixels), H = CVPixelBufferGetHeight(pixels)
        guard kind == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange || kind == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, W >= w, H >= h,
              CVPixelBufferLockBaseAddress(pixels, .readOnly) == kCVReturnSuccess else {
            var data = [UInt8](repeating: 0, count: w * h * 4)
            data.withUnsafeMutableBytes { render(pixels, w, h, $0.baseAddress!) }
            return data.withUnsafeBufferPointer { Burst.Gray(rgba: $0.baseAddress!, w, h) }
        }
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        var g = Burst.Gray(w, h)
        guard let base = CVPixelBufferGetBaseAddressOfPlane(pixels, 0) else { return g }
        LightReduce(base.assumingMemoryBound(to: UInt8.self), Int32(W), Int32(H), Int32(CVPixelBufferGetBytesPerRowOfPlane(pixels, 0)), &g.p, Int32(w), Int32(h))
        return g
    }
    private func frame(_ pixels: CVPixelBuffer, side: Int) -> Frame {
        let W = CVPixelBufferGetWidth(pixels), H = CVPixelBufferGetHeight(pixels), k = min(1, Double(side) / Double(max(W, H)))
        let w = Int((Double(W) * k).rounded()), h = Int((Double(H) * k).rounded())
        frameNote = "\(W)x\(H) -> \(w)x\(h)"
        var data = Data(count: w * h * 4)
        data.withUnsafeMutableBytes { render(pixels, w, h, $0.baseAddress!) }
        return Frame(width: w, height: h, data: data)
    }
    private static func side(_ digital: Double, _ native: Double) -> Int { min(2400, Int(2 * 4032 / (digital / native))) }
    func captureOutput(_ output: AVCaptureOutput, didOutput buffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixels = CMSampleBufferGetImageBuffer(buffer) else { return }
        autoreleasepool {
            if missing > 0, collected != nil {
                frames.append(frame(pixels, side: frameSide))
                missing -= 1
                if missing == 0 { finishFrames() }
                return
            }
            let now = CACurrentMediaTime()
            // 15 per second are enough, more only warms the phone.
            if aim.count > 0, aim.digital > aim.native * 1.15, now - ringAt > (aim.count > 1 ? 0.06 : 0.2) {
                ringAt = now
                // A single one only covers the screen while RAW is shot.
                ring.append(frame(pixels, side: aim.count > 1 ? Self.side(aim.digital, aim.native) : 1200))
                if ring.count > aim.count { ring.removeFirst(ring.count - aim.count) }
            }
            live.follow(now) { w, h in light(pixels, w, h) }
            if let (w, h) = live.wants(real: 4032 * aim.native / aim.digital) {
                let W = CVPixelBufferGetWidth(pixels), H = CVPixelBufferGetHeight(pixels)
                guard abs(Double(W) / Double(H) - 4.0 / 3) < 0.02 else { return }
                var data = [UInt8](repeating: 255, count: w * h * 4)
                data.withUnsafeMutableBytes { render(pixels, w, h, $0.baseAddress!) }
                live.feed(data, w, h)
            }
        }
    }
    /// Shoots the same scene in several ways, see `Probe`.
    func probe(say: @escaping (String) -> Void, done: @escaping ([Take]) -> Void) {
        guard ready, completion == nil, let device = lens?.device else { done([]); return }
        let z = zoom, native = max(1, Double(device.activeFormat.secondaryNativeResolutionZoomFactors.last ?? 1))
        live.update(tuning, total: 0, running: false)
        queue.async {
            guard self.session.isRunning, let c = self.output.connection(with: .video), c.isActive else { DispatchQueue.main.async { done([]) }; return }
            if c.isVideoOrientationSupported { c.videoOrientation = .landscapeRight }
            let wait = DispatchSemaphore(value: 0)
            self.collect(12, side: Self.side(z, native)) { wait.signal() }
            _ = wait.wait(timeout: .now() + 3)
            let frames = self.frameQueue.sync { () -> [Frame] in defer { self.frames = [] }; return self.frames }
            let takes = Probe(session: self.session, output: self.output, device: device, zoom: z, frames: frames) { t in DispatchQueue.main.async { say(t) } }.run()
            DispatchQueue.main.async { self.refresh(); done(takes) }
        }
    }
    func capture(full: Bool, burst: Int, raw: RawTuning, done: @escaping (Result<Shot, Error>) -> Void) {
        guard ready, completion == nil else { return }
        completion = done
        let info = (digital: zoom, total: total)
        let angle: AVCaptureVideoOrientation
        switch UIDevice.current.orientation {
        case .landscapeLeft: angle = .landscapeRight
        case .landscapeRight: angle = .landscapeLeft
        case .portraitUpsideDown: angle = .portraitUpsideDown
        default: angle = .portrait
        }
        queue.async {
            guard self.session.isRunning, let device = self.input?.device, let connection = self.output.connection(with: .video), connection.isActive
            else { self.fail(Message("Камера прервана, повтори съёмку")); return }
            if connection.isVideoOrientationSupported { connection.videoOrientation = angle }
            self.pendingZoom = info
            let native = max(1, Double(device.activeFormat.secondaryNativeResolutionZoomFactors.last ?? 1))
            if raw.on, info.digital > native * 1.15, self.shootRaw(device, info, native, raw) { return }
            let codec: AVVideoCodecType = self.output.availablePhotoCodecTypes.contains(.hevc) ? .hevc : .jpeg
            let settings = AVCapturePhotoSettings(format: [AVVideoCodecKey: codec])
            if let size = Self.dimensions(device, full: full) { settings.maxPhotoDimensions = size }
            journal.log("capture.begin", String(format: "total=%.1f digital=%.2f size=%d", info.total, info.digital, settings.maxPhotoDimensions.width))
            let count = info.digital > native * 1.15 && self.video.connection(with: .video)?.isActive == true ? burst : 0
            // The burst brings the detail, the photo only light and colour: no need for the slow processing.
            settings.photoQualityPrioritization = count > 0 ? .balanced : .quality
            let begin = CACurrentMediaTime()
            let early = count > 0 ? self.frameQueue.sync { () -> Int in
                guard self.ring.count >= max(4, count / 2), self.aim.digital == info.digital else { return 0 }
                self.frames = self.ring; self.ring = []
                return self.frames.count
            } : 0
            if early > 0 {
                journal.log("burst.early", "\(early) \(self.frameNote)")
                self.output.capturePhoto(with: settings, delegate: self)
                return
            }
            guard count > 0 else {
                self.frameQueue.async { self.frames = [] }
                self.output.capturePhoto(with: settings, delegate: self)
                return
            }
            self.collect(count, side: Self.side(info.digital, native)) {
                journal.log("burst.taken", String(format: "%d из %d, %@, %.2f с", self.frames.count, count, self.frameNote, CACurrentMediaTime() - begin))
                self.queue.async {
                    guard self.session.isRunning, connection.isActive else { self.fail(Message("Камера прервана, повтори съёмку")); return }
                    self.output.capturePhoto(with: settings, delegate: self)
                }
            }
        }
    }
    /// Returns false when RAW did not work out, the usual photo is taken then.
    private func shootRaw(_ device: AVCaptureDevice, _ info: (digital: Double, total: Double), _ native: Double, _ t: RawTuning) -> Bool {
        let last = frameQueue.sync { () -> Frame? in
            defer { self.ring = []; self.aim.count = 0 }
            return self.ring.last
        }
        let still = last.flatMap { Enhancer.picture($0) } ?? UIImage()
        DispatchQueue.main.async { self.cover = still; self.live.update(self.tuning, total: 0, running: false) }
        do {
            let (burst, meta) = try RawShooter.shoot(output, device, zoom: info.digital, t) { self.session.isRunning }
            guard let f = burst.before(2016), let image = Enhancer.picture(f)?.cgImage else { throw Message("Не удалось проявить сырой кадр") }
            var props = [CFString: Any]()
            for (k, v) in meta where k != kCGImagePropertyDNGDictionary as String { props[k as CFString] = v }
            let data = try Enhancer.file(image, props)
            finish(.success(Shot(data: data, digitalZoom: info.digital / native, title: String(format: "%.1f×", info.total), raw: burst)))
            return true
        } catch {
            journal.error("raw", error)
            Thread.sleep(forTimeInterval: 0.35)     // the zoom is coming back
            return false
        }
    }
    private func finish(_ result: Result<Shot, Error>) {
        DispatchQueue.main.async {
            if self.cover != nil { self.cover = nil; self.refresh() }
            let done = self.completion; self.completion = nil; done?(result)
        }
    }
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        if let error { fail(error); return }
        guard let data = photo.fileDataRepresentation() else { fail(Message("Не удалось получить фото")); return }
        let size = photo.resolvedSettings.photoDimensions
        queue.async {
            let z = self.pendingZoom
            // Up to 2x the phone takes a real sensor crop and reports 1: such a photo is sharp and must not be redrawn.
            let exif = Enhancer.digitalZoom(data)
            journal.log("capture.end", "\(size.width)x\(size.height) bytes=\(data.count) exifZoom=\(exif)")
            self.frameQueue.async {
                let frames = self.frames
                self.frames = []
                self.finish(.success(Shot(data: data, digitalZoom: exif, title: String(format: "%.1f×", z.total), frames: frames)))
            }
        }
    }
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor settings: AVCaptureResolvedPhotoSettings, error: Error?) {
        if let error { fail(error) }
    }
    func fail(_ error: Error) {
        journal.error("camera", error)
        finish(.failure(error))
        DispatchQueue.main.async { self.error = error.localizedDescription }
    }
}
