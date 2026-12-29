import SwiftUI
import AVFoundation
import Photos
import UIKit

struct Lens: Identifiable {
    let device: AVCaptureDevice
    var id: String { device.uniqueID }
    var name: String {
        if device.position == .front { return "Фронт" }
        switch device.deviceType {
        case .builtInUltraWideCamera: return "Сверхшир."
        case .builtInTelephotoCamera: return "Теле"
        default: return "Основной"
        }
    }
}

final class Camera: NSObject, ObservableObject, AVCapturePhotoCaptureDelegate {
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "camera.capture")
    private let photo = AVCapturePhotoOutput()
    private var current: AVCaptureDeviceInput?
    private var active = false
    @Published var fast = true
    @Published var directSD = false
    private var captureDirect = false
    private var captureFast = true
    private var captureMode = VivoMode.vit
    @Published var mode = VivoMode.high
    @Published var automatic = false
    @Published private(set) var resultMode = VivoMode.vit
    private var skipped = false
    var equivalent: Float? {
        guard let d = lenses.first(where: { $0.id == selected })?.device,
              d.position == .back,
              let main = lenses.first(where: { $0.device.position == .back && $0.device.deviceType == .builtInWideAngleCamera })?.device else { return nil }
        let a = Double(main.activeFormat.videoFieldOfView)
        let b = Double(d.activeFormat.videoFieldOfView)
        guard a > 0, b > 0, a < 180, b < 180 else { return nil }
        return Float(zoom * tan(a * .pi / 360) / tan(b * .pi / 360))
    }
    var autoLabel: String {
        guard let z = equivalent else { return "Оригинал · нужен задний объектив" }
        return String(format:"≈ %.2f× · ",z) + (VivoMode.route(z)?.rawValue ?? "Оригинал")
    }
    private var wantsProcessing = false
    private var originalData: Data?
    private var rotation: AVCaptureVideoOrientation = .portrait
    @Published var lenses: [Lens] = []
    @Published var selected = ""
    @Published var zoom = 1.0
    @Published var limit = 1.0
    @Published var ready = false
    @Published var busy = false
    @Published var enabled = true
    @Published var original: UIImage?
    @Published var processed: UIImage?
    @Published var feature: UIImage?
    @Published var centerCrop: UIImage?
    var displayed: UIImage? {
        switch viewIndex {
        case 1: return processed
        case 2: return feature
        case 3: return centerCrop
        default: return original
        }
    }
    @Published var viewIndex = 0
    @Published var error: String? { didSet { if let e = error { journal.log("ui.error",e.replacingOccurrences(of: NSHomeDirectory(),with:"~")) } } }
    @Published var status = ""
    @Published var saved = ""
    @Published var denied = false

    func start() {
        guard original == nil, !active || error != nil || denied else { return }
        journal.log("session.start")
        if !active { UIDevice.current.beginGeneratingDeviceOrientationNotifications() }
        active = true
        AVCaptureDevice.requestAccess(for: .video) { granted in
            DispatchQueue.main.async {
                guard self.active else { return }
                self.denied = !granted
                journal.log("camera.permission",String(granted))
                guard granted else { self.error = "Разрешите доступ к камере в настройках."; return }
                let discovery = AVCaptureDevice.DiscoverySession(
                    deviceTypes: [.builtInUltraWideCamera, .builtInWideAngleCamera, .builtInTelephotoCamera],
                    mediaType: .video, position: .unspecified)
                self.lenses = discovery.devices.map { Lens(device: $0) }
                journal.log("lenses",self.lenses.map { $0.name }.joined(separator:","))
                guard let lens = self.lenses.first(where: { $0.id == self.selected }) ??
                    self.lenses.first(where: { $0.device.position == .back && $0.device.deviceType == .builtInWideAngleCamera }) ?? self.lenses.first
                else { self.error = "Нет доступных камер"; return }
                self.choose(lens)
            }
        }
    }
    func stop() {
        journal.log("session.stop")
        active = false
        ready = false
        UIDevice.current.endGeneratingDeviceOrientationNotifications()
        queue.async { self.session.stopRunning() }
    }
    func choose(_ lens: Lens) {
        journal.log("lens.select",lens.name)
        ready = false
        error = nil
        queue.async {
            do {
                let input = try AVCaptureDeviceInput(device: lens.device)
                let old = self.current
                self.session.beginConfiguration()
                self.session.sessionPreset = .photo
                if let old = old { self.session.removeInput(old) }
                guard self.session.canAddInput(input) else {
                    if let old = old, self.session.canAddInput(old) { self.session.addInput(old) }
                    self.session.commitConfiguration()
                    throw LocalError("Не удалось переключить объектив")
                }
                self.session.addInput(input)
                self.current = input
                if self.session.outputs.isEmpty {
                    guard self.session.canAddOutput(self.photo) else {
                        self.session.commitConfiguration()
                        throw LocalError("Съёмка недоступна")
                    }
                    self.session.addOutput(self.photo)
                }
                self.session.commitConfiguration()
                if !self.session.isRunning { self.session.startRunning() }
                guard self.session.isRunning else { throw LocalError("Камера занята") }
                let maximum = min(12.0, Double(lens.device.maxAvailableVideoZoomFactor))
                try lens.device.lockForConfiguration()
                lens.device.videoZoomFactor = 1
                lens.device.unlockForConfiguration()
                DispatchQueue.main.async {
                    self.selected = lens.id
                    self.zoom = 1
                    self.limit = maximum
                    journal.log("lens.ready","\(lens.name) max=\(maximum)")
                    self.ready = self.active
                }
            } catch { self.fail(error) }
        }
    }
    func setZoom(_ amount: Double) {
        zoom = min(limit, max(1, amount))
        let factor = zoom
        queue.async {
            guard let d = self.current?.device else { return }
            do {
                try d.lockForConfiguration()
                defer { d.unlockForConfiguration() }
                d.videoZoomFactor = min(d.maxAvailableVideoZoomFactor, max(d.minAvailableVideoZoomFactor, CGFloat(factor)))
                journal.log("zoom",String(Double(d.videoZoomFactor)))
            } catch { DispatchQueue.main.async { self.error = error.localizedDescription } }
        }
    }
    func capture() {
        guard ready, !busy else { return }
        busy = true
        saved = ""
        status = ""
        error = nil
        viewIndex = 0
        let z = equivalent
        let route = automatic ? z.flatMap(VivoMode.route) : mode
        let choice = route ?? mode
        let quick = fast
        let direct = directSD && choice.profile != nil
        resultMode = choice
        let process = enabled && route != nil
        skipped = enabled && route == nil
        switch UIDevice.current.orientation {
        case .landscapeLeft: rotation = .landscapeRight
        case .landscapeRight: rotation = .landscapeLeft
        case .portraitUpsideDown: rotation = .portraitUpsideDown
        case .portrait: rotation = .portrait
        default: break
        }
        let orientation = rotation
        journal.log("capture.begin","process=\(process) zoom=\(zoom) rotation=\(orientation.rawValue) thermal=\(ProcessInfo.processInfo.thermalState.rawValue)")
        journal.log("route","directSD=\(direct) fast=\(quick) auto=\(automatic) equivalent=\(z ?? 0) model=\(process ? choice.rawValue : "skip")")
        queue.async {
            guard self.session.isRunning, let connection = self.photo.connection(with: .video), connection.isActive
            else { self.fail(LocalError("Камера прервана. Повторите съёмку.")); return }
            self.wantsProcessing = process
            self.captureMode = choice
            self.captureFast = quick
            self.captureDirect = direct
            if connection.isVideoOrientationSupported { connection.videoOrientation = orientation }
            let settings = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.jpeg])
            journal.log("shutter","id=\(settings.uniqueID) lens=\(self.current?.device.deviceType.rawValue ?? "?")")
            self.photo.capturePhoto(with: settings, delegate: self)
        }
    }
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto image: AVCapturePhoto, error: Error?) {
        guard error == nil, let data = image.fileDataRepresentation(), let ui = UIImage(data: data)
        else { fail(error ?? LocalError("Не удалось получить фотографию")); return }
        journal.log("jpeg","id=\(image.resolvedSettings.uniqueID) bytes=\(data.count) size=\(ui.size) orientation=\(ui.imageOrientation.rawValue)")
        queue.async {
            let process = self.wantsProcessing
            DispatchQueue.main.async {
                self.originalData = data
                self.original = ui
                self.ready = false
                self.status = process ? "Обработка на iPhone…" : (self.skipped ? "Авто · исходный кадр без обработки" : "Обработка выключена")
                if !process { self.busy = false }
            }
            if self.session.isRunning { self.session.stopRunning() }
            guard process else { return }
            let start = CACurrentMediaTime()
            do {
                let result = try Processor.shared.run(ui,mode:self.captureMode,fast:self.captureFast,direct:self.captureDirect) { message in
                    DispatchQueue.main.async { self.status = message }
                }
                let elapsed = CACurrentMediaTime() - start
                journal.log("processing.complete","seconds=\(elapsed) \(result.1)")
                DispatchQueue.main.async {
                    self.processed = result.0
                    self.feature = result.2
                    if let image = ui.cgImage, let crop = image.cropping(to: CGRect(
                        x: image.width/2-144, y: image.height/2-144, width: 288, height: 288)) {
                        self.centerCrop = UIImage(cgImage: crop,scale: 1,orientation: ui.imageOrientation)
                    }
                    self.viewIndex = 2
                    self.status = String(format: "Всего %.2f с · %@", elapsed, result.1)
                    self.busy = false
                }
            } catch {
                DispatchQueue.main.async {
                    self.status = String(format: "Сбой через %.2f с", CACurrentMediaTime() - start)
                    journal.error("processing",error)
                    self.error = error.localizedDescription
                    self.busy = false
                }
            }
        }
    }
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings, error: Error?) {
        journal.log("capture.end","id=\(resolvedSettings.uniqueID) ok=\(error == nil)")
        if let error = error { fail(error) }
    }
    func fail(_ issue: Error) {
        journal.error("camera",issue)
        DispatchQueue.main.async { self.busy = false; self.error = issue.localizedDescription }
    }
    func close() {
        journal.log("review.close")
        guard !busy else { return }
        if active {
            queue.async {
                if !self.session.isRunning { self.session.startRunning() }
                let running = self.session.isRunning
                DispatchQueue.main.async {
                    self.ready = self.active && running
                    if !running { self.error = "Камера занята" }
                }
            }
        }
        original = nil
        originalData = nil
        processed = nil
        feature = nil
        centerCrop = nil
        viewIndex = 0
        error = nil
        if !active { start() }
        status = ""
        saved = ""
    }
    func save() {
        guard !busy, let source = originalData else { return }
        busy = true
        saved = ""
        let result = viewIndex == 0 ? nil : displayed
        journal.log("save.begin","view=\(viewIndex)")
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { auth in
            journal.log("photos.permission",String(auth.rawValue))
            guard auth == .authorized || auth == .limited else {
                self.fail(LocalError("Разрешите добавление снимков в «Фото»")); return
            }
            let data: Data
            if let result = result {
                guard let jpeg = result.jpegData(compressionQuality: 0.98) else { self.fail(LocalError("Ошибка JPEG")); return }
                data = jpeg
            } else { data = source }
            PHPhotoLibrary.shared().performChanges({
                PHAssetCreationRequest.forAsset().addResource(with: .photo, data: data, options: nil)
            }) { ok, err in
                journal.log("save.end",String(ok))
                if let err = err { journal.error("save",err) }
                DispatchQueue.main.async {
                    self.busy = false
                    if ok { self.saved = result == nil ? "Оригинал сохранён" : "Изображение сохранено" }
                    else { self.error = err?.localizedDescription ?? "Не удалось сохранить" }
                }
            }
        }
    }
}
