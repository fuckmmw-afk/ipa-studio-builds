import AVFoundation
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

final class Camera: NSObject, ObservableObject, AVCapturePhotoCaptureDelegate {
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "camera")
    private let output = AVCapturePhotoOutput()
    private var input: AVCaptureDeviceInput?
    private var wanted = false
    private var pendingZoom = (digital: 1.0, total: 1.0)
    private var completion: ((Result<Shot, Error>) -> Void)?

    @Published var lenses: [Lens] = []
    @Published var lens: Lens?
    @Published var zoom = 1.0          // digital, on top of the lens
    @Published var ready = false
    @Published var denied = false
    @Published var error: String?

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
            DispatchQueue.main.async { self.ready = on && self.wanted; if !on { self.error = "Камера занята другим приложением" } }
        }
    }
    func stop() {
        wanted = false
        ready = false
        queue.async { if self.session.isRunning { self.session.stopRunning() } }
    }
    func choose(_ lens: Lens, zoom start: Double = 1) {
        ready = false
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
        queue.async { if let d = self.input?.device { self.apply(z, d) } }
    }
    /// Zoom relative to the main camera, switching to the longest lens that can do it.
    func setTotal(_ value: Double) {
        guard let best = lenses.last(where: { $0.factor <= value + 0.01 }) else { return }
        if best == lens { setZoom(value / best.factor) } else { choose(best, zoom: value / best.factor) }
    }
    func capture(full: Bool, done: @escaping (Result<Shot, Error>) -> Void) {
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
            let codec: AVVideoCodecType = self.output.availablePhotoCodecTypes.contains(.hevc) ? .hevc : .jpeg
            let settings = AVCapturePhotoSettings(format: [AVVideoCodecKey: codec])
            settings.photoQualityPrioritization = .quality
            if let size = Self.dimensions(device, full: full) { settings.maxPhotoDimensions = size }
            journal.log("capture.begin", String(format: "total=%.1f digital=%.2f size=%d", info.total, info.digital, settings.maxPhotoDimensions.width))
            self.output.capturePhoto(with: settings, delegate: self)
        }
    }
    private func finish(_ result: Result<Shot, Error>) {
        DispatchQueue.main.async { let done = self.completion; self.completion = nil; done?(result) }
    }
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        if let error { fail(error); return }
        guard let data = photo.fileDataRepresentation() else { fail(Message("Не удалось получить фото")); return }
        let size = photo.resolvedSettings.photoDimensions
        queue.async {
            let z = self.pendingZoom
            // Past 2x the sensor switches to its full-resolution crop, so the photo itself knows the true upscale better.
            let exif = Enhancer.digitalZoom(data)
            journal.log("capture.end", "\(size.width)x\(size.height) bytes=\(data.count) exifZoom=\(exif)")
            self.finish(.success(Shot(data: data, digitalZoom: exif > 1 ? exif : z.digital, title: String(format: "%.1f×", z.total))))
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
