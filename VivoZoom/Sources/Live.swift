import CoreImage
import CoreML
import SwiftUI

struct LiveTuning: Equatable {
    var on = true
    var from = 15.0         // total zoom
    var depth = 6
    var amount = 1.0
    var quality = 0         // 0 by zoom, 1 always small, 2 always large
    var gpu = false
    var smooth = true
}

/// Improves the viewfinder: rolling merge of the last frames, then the small x4 network.
final class Live: ObservableObject {
    @Published var rate = 0.0       // pictures per second, 0 = not running
    @Published var screen = 0.0     // how often the picture follows the hand
    let view = LiveView()
    private let queue = DispatchQueue(label: "live", qos: .userInteractive)
    private let netQueue = DispatchQueue(label: "live.net", qos: .userInteractive)
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let space = CGColorSpace(name: CGColorSpace.displayP3)!
    private let lock = NSLock()
    private var busy = false, active = false, generation = 0, waiting = 0
    /// Where the camera looks now, relative to where the epoch began. Shifts in picture widths.
    private var path = Place()
    // Touched only by `follow`.
    private var seen: [Burst.Gray]?, seenAt = 0.0, seenIn = -1, followed = 0, followTime = 0.0, followSince = 0.0
    private var tuning = LiveTuning()
    private var failed = false
    // Touched only on `queue`.
    private var stack: Stack?
    private var fed: Place?         // where the camera looked for the last merged frame
    // Touched only on `netQueue`.
    private var models: [Bool: MLModel] = [:]
    private var gpu = false
    private var since = CACurrentMediaTime(), shown = 0, spent = (stack: 0.0, net: 0.0, draw: 0.0), used = 0

    /// Call on the main thread whenever zoom, lens or settings change.
    func update(_ t: LiveTuning, total: Double, running: Bool) {
        lock.lock()
        let on = t.on && running && total >= t.from - 0.05
        let changed = on != active || t != tuning
        tuning = t; active = on; generation += 1
        if changed { failed = false }
        lock.unlock()
        if !on { view.clear(); if rate != 0 { rate = 0 }; if screen != 0 { screen = 0 } }
        if changed {
            queue.async { self.stack = nil; self.fed = nil }
            netQueue.async { self.since = CACurrentMediaTime(); self.shown = 0; self.used = 0; self.spent = (0, 0, 0) }
        }
    }
    /// Frame size for this zoom, nil when no frame is wanted now.
    func wants(real: Double) -> (Int, Int)? {
        lock.lock(); defer { lock.unlock() }
        guard active, !busy, !failed, waiting < 2, ProcessInfo.processInfo.thermalState != .critical else { return nil }
        let large = tuning.quality == 2 || (tuning.quality == 0 && real > 850 && ProcessInfo.processInfo.thermalState != .serious)
        return large ? (640, 480) : (416, 312)
    }
    func feed(_ data: [UInt8], _ w: Int, _ h: Int) {
        lock.lock()
        guard active, !busy else { lock.unlock(); return }
        busy = true
        let t = tuning, mine = generation, place = path
        lock.unlock()
        // The next frame is merged while the network still draws the previous one.
        queue.async {
            let a = CACurrentMediaTime()
            if self.stack == nil || self.stack!.w != w || self.stack!.depth != max(1, t.depth) { self.stack = Stack(width: w, height: h, depth: t.depth) }
            // The movement since the last merged frame is known from following every frame in between.
            var hint: Burst.Affine?
            if t.smooth, let f = self.fed, f.epoch == place.epoch { hint = f.map.inverse.after(place.map); hint!.c *= Double(w); hint!.f *= Double(w) }
            self.fed = place
            let (merged, count) = self.stack!.add(data, hint: hint), took = CACurrentMediaTime() - a
            self.lock.lock(); self.busy = false; self.waiting += 1; self.lock.unlock()
            self.netQueue.async {
                autoreleasepool { self.work(merged, count, took, w, h, t, mine, place) }
                self.lock.lock(); self.waiting -= 1; self.lock.unlock()
            }
        }
    }
    struct Place { var map = Burst.Affine(); var epoch = 0 }
    /// Every camera frame, on the frame queue: measures how the view moved, so the last picture can move along with it.
    func follow(_ now: Double, _ light: (Int, Int) -> Burst.Gray) {
        lock.lock()
        let on = active && tuning.smooth && !failed, mine = generation
        lock.unlock()
        guard on, ProcessInfo.processInfo.thermalState.rawValue < 2 || now - seenAt > 0.055 else { if !on { seen = nil }; return }
        let w = 320, h = 240, start = CACurrentMediaTime(), next = Burst.pyramid(light(w, h))
        // A new zoom is a new scene.
        let step = seenIn == mine && now - seenAt < 0.5 ? seen.flatMap { old in Burst.align(next, old, reach: 12).flatMap { Burst.score(next, old, $0) > 0.6 ? $0 : nil } } : nil
        seen = next; seenAt = now; seenIn = mine
        lock.lock()
        if var m = step { m.c /= Double(w); m.f /= Double(w); path.map = path.map.after(m) } else { path = Place(epoch: path.epoch + 1) }
        lock.unlock()
        followed += 1; followTime += CACurrentMediaTime() - start
        var speed: Double?
        if now - followSince > 3 {
            if now - followSince < 5 {
                speed = Double(followed) / (now - followSince)
                journal.log("live.follow", String(format: "%.0f к/с по %.0f мс", speed!, 1000 * followTime / Double(followed)))
            }
            followSince = now; followed = 0; followTime = 0
        }
        DispatchQueue.main.async {
            self.place()
            self.lock.lock(); let ok = self.active; self.lock.unlock()
            if ok, let speed { self.screen = speed }
        }
    }
    private var pictured = Place()      // main thread
    private func place() {
        lock.lock(); let now = path, smooth = tuning.smooth; lock.unlock()
        view.move(smooth && now.epoch == pictured.epoch ? now.map.inverse.after(pictured.map) : Burst.Affine())
    }
    private func model(_ large: Bool, _ gpu: Bool) throws -> MLModel {
        if gpu != self.gpu { models = [:]; self.gpu = gpu }
        if let m = models[large] { return m }
        let name = large ? "LiveLarge" : "LiveSmall"
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else { throw Message("В приложении нет модели \(name)") }
        let config = MLModelConfiguration()
        config.computeUnits = gpu ? .cpuAndGPU : .cpuAndNeuralEngine
        let start = CACurrentMediaTime(), m = try MLModel(contentsOf: url, configuration: config)
        journal.log("live.ready", String(format: "%@ units=%d %.2f с", name, config.computeUnits.rawValue, CACurrentMediaTime() - start))
        models[large] = m
        return m
    }
    private func work(_ merged: [UInt8], _ count: Int, _ stackTime: Double, _ w: Int, _ h: Int, _ t: LiveTuning, _ mine: Int, _ place: Place) {
        lock.lock(); let skip = failed || !active; lock.unlock()
        guard !skip else { return }
        do {
            let b = CACurrentMediaTime()
            let input = try Quick.buffer(w, h)
            merged.withUnsafeBufferPointer { Quick.fill(input, $0.baseAddress!, w, h) }
            let output = try Quick.infer(try model(w > 416, t.gpu), input)
            let c = CACurrentMediaTime()
            var image = CIImage(cvPixelBuffer: output, options: [.colorSpace: space])
            if t.amount < 0.99 {
                let plain = CIImage(cvPixelBuffer: input, options: [.colorSpace: space]).transformed(by: CGAffineTransform(scaleX: 4, y: 4))
                image = plain.applyingFilter("CIDissolveTransition", parameters: [kCIInputTargetImageKey: image, kCIInputTimeKey: t.amount])
            }
            guard let picture = context.createCGImage(image, from: CGRect(x: 0, y: 0, width: w * 4, height: h * 4), format: .RGBA8, colorSpace: space) else { return }
            let d = CACurrentMediaTime()
            shown += 1; used += count
            spent.stack += stackTime; spent.net += c - b; spent.draw += d - c
            var speed: Double?
            if d - since > 3 {
                let k = 1000 / Double(shown), fps = Double(shown) / (d - since)
                journal.log("live.rate", String(format: "%.1f к/с %dx%d stack=%.0f net=%.0f draw=%.0f мс frames=%.1f heat=%d", fps, w, h, spent.stack * k, spent.net * k, spent.draw * k, Double(used) / Double(shown), ProcessInfo.processInfo.thermalState.rawValue))
                speed = fps; since = d; shown = 0; used = 0; spent = (0, 0, 0)
            }
            DispatchQueue.main.async {
                self.lock.lock(); let ok = self.active && self.generation == mine; self.lock.unlock()
                guard ok else { return }
                self.pictured = place
                self.view.show(picture)
                self.place()
                if let speed { self.rate = speed }
            }
        } catch {
            journal.error("live", error)
            lock.lock(); failed = true; lock.unlock()       // until the settings change
            DispatchQueue.main.async { self.view.clear(); self.rate = 0; self.screen = 0 }
        }
    }
}

/// Frames arrive in sensor orientation, the interface is portrait only.
final class LiveView: UIView {
    private let picture = CALayer()
    override init(frame: CGRect) {
        super.init(frame: frame)
        isUserInteractionEnabled = false
        clipsToBounds = true
        picture.contentsGravity = .resizeAspect
        picture.actions = ["contents": NSNull(), "bounds": NSNull(), "position": NSNull(), "transform": NSNull()]
        layer.addSublayer(picture)
    }
    required init?(coder: NSCoder) { fatalError() }
    override func layoutSubviews() {
        super.layoutSubviews()
        picture.setAffineTransform(.identity)
        picture.bounds = CGRect(x: 0, y: 0, width: bounds.height, height: bounds.width)
        picture.position = CGPoint(x: bounds.midX, y: bounds.midY)
        move(moved)
    }
    private var moved = Burst.Affine()
    /// `m` works on the camera's own, unrotated picture around its centre, shifts in picture widths.
    func move(_ m: Burst.Affine) {
        moved = m
        let k = bounds.height
        picture.setAffineTransform(CGAffineTransform(a: m.a, b: m.d, c: m.b, d: m.e, tx: m.c * k, ty: m.f * k).concatenating(CGAffineTransform(rotationAngle: .pi / 2)))
    }
    func show(_ image: CGImage) { picture.contents = image }
    func clear() { picture.contents = nil }
}
struct LiveOverlay: UIViewRepresentable {
    let live: Live
    func makeUIView(context: Context) -> LiveView { live.view }
    func updateUIView(_ view: LiveView, context: Context) {}
}

struct LiveControls: View {
    @AppStorage("live") private var live = true
    @AppStorage("liveFrom") private var from = 15.0
    @AppStorage("liveDepth") private var depth = 6
    @AppStorage("liveAmount") private var amount = 1.0
    @AppStorage("liveQuality") private var quality = 0
    @AppStorage("liveGPU") private var gpu = false
    @AppStorage("liveSmooth") private var smooth = true
    var body: some View {
        Section {
            Toggle("Улучшать на экране", isOn: $live)
            Group {
                Picker("Начиная с", selection: $from) { ForEach([8.0, 10, 15, 20, 30], id: \.self) { Text("\(Int($0))×").tag($0) } }
                Picker("Чёткость", selection: $quality) { Text("Сама").tag(0); Text("Быстро").tag(1); Text("Чётко").tag(2) }
                Picker("Складывать кадров", selection: $depth) { ForEach([1, 4, 6, 10], id: \.self) { Text("\($0)").tag($0) } }
                HStack {
                    Text("Сила")
                    Slider(value: $amount, in: 0.2...1, step: 0.1)
                    Text("\(Int((amount * 100).rounded()))%").monospacedDigit().frame(width: 48, alignment: .trailing)
                }
                Toggle("Плавное движение", isOn: $smooth)
                Toggle("Считать на видеочипе", isOn: $gpu)
            }.disabled(!live)
        } header: { Text("Живой зум") } footer: { Text("Нейросеть улучшает картинку прямо в видоискателе. «Быстро» плавнее, «Чётко» показывает больше деталей. «Плавное движение»: между ответами нейросети картинка едет вместе с камерой, поэтому не дёргается. Больше кадров: меньше шума, но при движении возможны следы. Чтобы увидеть картинку без обработки, подержи палец на видоискателе.") }
    }
}
