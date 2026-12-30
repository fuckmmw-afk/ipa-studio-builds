import AVFoundation
import Photos
import PhotosUI
import SwiftUI

@main
struct VivoZoomApp: App {
    var body: some Scene { WindowGroup { RootView().preferredColorScheme(.dark).tint(.yellow) } }
}

final class PreviewView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
}
struct Viewfinder: UIViewRepresentable {
    let session: AVCaptureSession
    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        let layer = v.layer as! AVCaptureVideoPreviewLayer
        layer.videoGravity = .resizeAspect
        layer.session = session
        return v
    }
    func updateUIView(_ view: PreviewView, context: Context) {}
}

struct RootView: View {
    @StateObject private var camera = Camera()
    @Environment(\.scenePhase) private var phase
    @AppStorage("enabled") private var enabled = true
    @AppStorage("soften") private var soften = 0.67
    @AppStorage("cosmetic2") private var amount = 0.5
    @AppStorage("invent2") private var invent = 1.3
    @AppStorage("inventAmount2") private var inventAmount = 1.0
    @AppStorage("inventFrom2") private var inventFrom = 1.5
    @AppStorage("gpu") private var gpu = false
    @AppStorage("burst") private var burst = 12
    @AppStorage("fidelity") private var fidelity = 2
    @AppStorage("letters") private var letters = 1
    @AppStorage("fast") private var fast = true
    @AppStorage("look") private var look = 0
    @AppStorage("early") private var early = true
    @AppStorage("full") private var full = false
    @AppStorage("autosave") private var autosave = false
    @AppStorage("live") private var live = true
    @AppStorage("liveFrom") private var liveFrom = 15.0
    @AppStorage("liveDepth") private var liveDepth = 6
    @AppStorage("liveAmount") private var liveAmount = 1.0
    @AppStorage("liveQuality") private var liveQuality = 0
    @AppStorage("liveGPU") private var liveGPU = false
    @AppStorage("rawOn") private var rawOn = true
    @AppStorage("rawCount") private var rawCount = 0
    @AppStorage("rawShort") private var rawShort = true
    @AppStorage("rawCrisp") private var rawCrisp = 1.0
    @AppStorage("liveSmooth") private var liveSmooth = true
    @State private var takes: [Take] = []
    @State private var step = ""
    @State private var raw = false
    @GestureState private var peek = false
    @State private var shot: Shot?
    @State private var picked: PhotosPickerItem?
    @State private var settings = false
    @State private var busy = false
    @State private var pinch: Double?

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            VStack(spacing: 14) {
                HStack {
                    Button { settings = true } label: { Image(systemName: "gearshape").font(.title3).frame(width: 44, height: 44) }
                    Spacer()
                    Button("Проба RAW", action: probe).buttonStyle(.bordered).disabled(!camera.ready || busy)
                    Toggle(isOn: $enabled) { Text("Улучшать зум") }.toggleStyle(.button).buttonStyle(.bordered)
                }.padding(.horizontal)
                Viewfinder(session: camera.session)
                    .aspectRatio(3 / 4, contentMode: .fit)
                    .overlay { LiveOverlay(live: camera.live).opacity(peek ? 0 : 1) }
                    .overlay {
                        if let c = camera.cover {
                            ZStack { Color.black; Image(uiImage: c).resizable().scaledToFit(); Text("Снимаю, держи ровно").font(.headline).padding(10).background(.black.opacity(0.6), in: Capsule()) }
                        }
                    }
                    .overlay(alignment: .top) { LiveBadge(live: camera.live) }
                    .overlay(alignment: .bottom) {
                        Text(String(format: "%.1f×", camera.total)).font(.headline.monospacedDigit())
                            .padding(.horizontal, 12).padding(.vertical, 6).background(.black.opacity(0.5), in: Capsule()).padding(10)
                    }
                    .overlay { if busy, camera.cover == nil { VStack(spacing: 12) { ProgressView().controlSize(.large); if !step.isEmpty { Text(step).font(.headline).padding(10).background(.black.opacity(0.6), in: Capsule()) } } } }
                    .gesture(MagnificationGesture()
                        .onChanged { v in let base = pinch ?? camera.zoom; pinch = base; camera.setZoom(base * v) }
                        .onEnded { _ in pinch = nil })
                    .simultaneousGesture(LongPressGesture(minimumDuration: 0.25).sequenced(before: DragGesture(minimumDistance: 0)).updating($peek) { v, on, _ in
                        if case .second(true, _) = v { on = true }
                    })
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack {
                        ForEach([1.0, 4, 6, 8, 10, 15, 20, 30, 40], id: \.self) { z in
                            let on = abs(camera.total - z) < 0.05
                            Button("\(Int(z))×") { camera.setTotal(z) }
                                .font(.subheadline.weight(.semibold)).padding(.horizontal, 13).padding(.vertical, 9)
                                .foregroundStyle(on ? .black : .white).background(on ? Color.yellow : Color.white.opacity(0.14), in: Capsule())
                        }
                    }.padding(.horizontal)
                }.disabled(busy)
                Slider(value: Binding(get: { log(max(1, camera.zoom)) }, set: { camera.setZoom(exp($0)) }), in: 0...max(0.01, log(camera.limit)))
                    .padding(.horizontal).disabled(!camera.ready || busy)
                message
                Spacer(minLength: 0)
                HStack {
                    PhotosPicker(selection: $picked, matching: .images, preferredItemEncoding: .current) {
                        Image(systemName: "photo.on.rectangle").font(.title2).frame(width: 60, height: 60)
                    }.accessibilityLabel("Улучшить фото из галереи")
                    Spacer()
                    Button(action: take) {
                        Circle().fill(.white).padding(6).overlay(Circle().strokeBorder(.white, lineWidth: 3)).frame(width: 76, height: 76)
                    }.disabled(!camera.ready || busy).opacity(camera.ready && !busy ? 1 : 0.4).accessibilityLabel("Снять")
                    Spacer()
                    Color.clear.frame(width: 60, height: 60)
                }.padding(.horizontal, 24).padding(.bottom, 8)
            }
        }
        .statusBarHidden()
        .fullScreenCover(isPresented: Binding(get: { shot != nil }, set: { if !$0 { shot = nil } }), onDismiss: { camera.start() }) {
            if let shot { ReviewView(shot: shot, enhance: enabled && shot.digitalZoom >= inventFrom - 0.02, tuning: Tuning(soften: soften, amount: amount, invent: invent, inventAmount: inventAmount, gpu: gpu, fast: fast, look: look, burst: burst > 0 || shot.raw != nil, crisp: rawCrisp, fidelity: fidelity, letters: letters), autosave: autosave) }
        }
        .sheet(isPresented: $settings) { SettingsView() }
        .fullScreenCover(isPresented: $raw, onDismiss: { takes = []; camera.start() }) { ProbeView(takes: takes) }
        .onChange(of: setup) { _ in configure() }
        .onAppear {
            UIDevice.current.beginGeneratingDeviceOrientationNotifications()
            let info = Bundle.main.infoDictionary
            journal.log("app.open", "v=\(info?["CFBundleShortVersionString"] ?? "?") iOS=\(UIDevice.current.systemVersion)")
            configure()
            camera.start()
            warmUp()
        }
        .onChange(of: phase) { p in
            if p == .active, shot == nil { camera.start(); warmUp() } else if p == .background { camera.stop() }
        }
        .onChange(of: picked) { item in
            guard let item else { return }
            picked = nil
            busy = true
            Task { @MainActor in
                defer { busy = false }
                do {
                    guard let data = try await item.loadTransferable(type: Data.self) else { throw Message("Не удалось открыть фото") }
                    let z = Enhancer.digitalZoom(data)
                    open(Shot(data: data, digitalZoom: z, title: z > 1.01 ? String(format: "Цифровой зум %.1f×", z) : "Из галереи"))
                } catch { journal.error("pick", error); camera.error = error.localizedDescription }
            }
        }
    }
    @ViewBuilder private var message: some View {
        if camera.denied {
            Button("Разрешить доступ к камере") { UIApplication.shared.open(URL(string: UIApplication.openSettingsURLString)!) }
        } else if let e = camera.error {
            Button(e + " · Повторить") { camera.error = nil; camera.start() }.font(.footnote)
        }
    }
    private struct Setup: Equatable { var live: LiveTuning; var early: Int }
    private var setup: Setup {
        Setup(live: LiveTuning(on: live, from: liveFrom, depth: liveDepth, amount: liveAmount, quality: liveQuality, gpu: liveGPU, smooth: liveSmooth), early: enabled && rawOn ? 1 : (enabled && early ? burst : 0))
    }
    private func configure() { camera.configure(setup.live, early: setup.early) }
    private func probe() {
        busy = true
        camera.probe(say: { step = $0 }) { all in
            busy = false
            step = ""
            guard !all.isEmpty else { camera.error = "Проба не удалась, подробности в логе"; return }
            takes = all
            camera.stop()
            raw = true
        }
    }
    private func warmUp() {
        if fast { if enabled { Enhancer.shared.warmQuick(gpu: gpu) }; return }
        Enhancer.shared.warmUp(detail: enabled && invent > 0 ? (gpu ? .cpuAndGPU : .cpuAndNeuralEngine) : nil)
    }
    private func open(_ new: Shot) { camera.stop(); shot = new }
    private func take() {
        busy = true
        camera.capture(full: full, burst: enabled ? burst : 0, raw: RawTuning(on: enabled && rawOn, count: rawCount, short: rawShort)) { result in
            busy = false
            if case .success(let s) = result { open(s) }
        }
    }
}

struct LiveBadge: View {
    @ObservedObject var live: Live
    var body: some View {
        if live.rate > 0 {
            Text("ИИ \(Int(live.rate.rounded())) к/с" + (live.screen > 0 ? " · экран \(Int(live.screen.rounded()))" : "")).font(.caption.monospacedDigit()).padding(.horizontal, 10).padding(.vertical, 5).background(.black.opacity(0.5), in: Capsule()).padding(8)
        }
    }
}
struct EnginePicker: View {
    @Binding var fast: Bool
    var body: some View {
        Picker("Движок", selection: $fast) { Text("Быстрый").tag(true); Text("Stable Diffusion").tag(false) }.pickerStyle(.segmented)
    }
}
struct FastControls: View {
    @Binding var look: Int
    @Binding var amount: Double
    var body: some View {
        Picker("Характер", selection: $look) { Text("Сам").tag(0); Text("Фактура").tag(1); Text("Чисто").tag(2) }.pickerStyle(.segmented)
        HStack {
            Text("Сила").font(.footnote)
            Slider(value: Binding(get: { min(1, amount) }, set: { amount = $0 }), in: 0.2...1, step: 0.1)
            Text("\(Int((min(1, amount) * 100).rounded()))%").font(.footnote.monospacedDigit()).frame(width: 48, alignment: .trailing)
        }
    }
}

struct LettersPicker: View {
    @Binding var letters: Int
    var body: some View {
        Picker("Беречь надписи", selection: $letters) { Text("Выкл").tag(0); Text("Норма").tag(1); Text("Сильно").tag(2) }
    }
}

struct FidelityPicker: View {
    @Binding var fidelity: Int
    var body: some View {
        Picker("Верность камере", selection: $fidelity) {
            Text("Фантазия").tag(0)
            Text("Средне").tag(1)
            Text("Как в жизни").tag(2)
        }.pickerStyle(.segmented)
    }
}

struct InventControls: View {
    @Binding var invent: Double
    @Binding var amount: Double
    var body: some View {
        Picker("Дорисовка ИИ", selection: $invent) {
            Text("Выкл").tag(0.0)
            Text("Смело").tag(1.0)
            Text("Норма").tag(1.3)
            Text("Мягко").tag(1.8)
        }.pickerStyle(.segmented)
        HStack {
            Text("Дорисовка").font(.footnote)
            Slider(value: $amount, in: 0.2...1.2, step: 0.1)
            Text("\(Int((amount * 100).rounded()))%").font(.footnote.monospacedDigit()).frame(width: 48, alignment: .trailing)
        }.disabled(invent == 0)
    }
}

struct TuningControls: View {
    @Binding var soften: Double
    @Binding var amount: Double
    var body: some View {
        Picker("Обработка", selection: $soften) {
            Text("Детали").tag(0.53)
            Text("Норма").tag(0.67)
            Text("Чисто").tag(0.81)
        }.pickerStyle(.segmented)
        HStack {
            Text("Косметика").font(.footnote)
            Slider(value: $amount, in: 0...1.5, step: 0.1)
            Text("\(Int((amount * 100).rounded()))%").font(.footnote.monospacedDigit()).frame(width: 48, alignment: .trailing)
        }
    }
}

struct ReviewView: View {
    let shot: Shot
    let enhance: Bool
    @State var tuning: Tuning
    let autosave: Bool
    @Environment(\.dismiss) private var dismiss
    @State private var applied: Tuning?
    @State private var result: Enhanced?
    @State private var original: UIImage?
    @State private var after = true
    @State private var progress = 0.0
    @State private var busy = false
    @State private var note = ""

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                Button { dismiss() } label: { Label("Камера", systemImage: "chevron.left") }
                Spacer()
                Button { save() } label: { Label("Сохранить", systemImage: "square.and.arrow.down") }.disabled(busy)
            }
            ZoomableImage(image: after ? (result?.after ?? original) : original)
                .overlay { if busy { ProgressView(value: progress).padding(40).frame(maxHeight: .infinity, alignment: .bottom) } }
            if result != nil {
                Picker("Вид", selection: $after) { Text("До").tag(false); Text("После").tag(true) }.pickerStyle(.segmented)
            }
            Text(note.isEmpty ? (result?.info ?? (busy ? (progress == 0 ? "Готовлю нейросеть… После установки это до минуты, один раз" : "Обработка…") : "Оригинал без обработки. Улучшить можно кнопкой")) : note).font(.footnote.monospacedDigit()).multilineTextAlignment(.center)
            EnginePicker(fast: $tuning.fast).disabled(busy)
            if tuning.fast { FastControls(look: $tuning.look, amount: $tuning.inventAmount).disabled(busy) }
            else { InventControls(invent: $tuning.invent, amount: $tuning.inventAmount).disabled(busy) }
            FidelityPicker(fidelity: $tuning.fidelity).disabled(busy || (!tuning.fast && tuning.invent == 0))
            if tuning.fast { HStack { Text("Беречь надписи").font(.footnote); Spacer(); LettersPicker(letters: $tuning.letters).labelsHidden() }.disabled(busy) }
            if let r = shot.raw { Toggle("Складывать RAW (\(r.mosaics.count))", isOn: $tuning.burst).font(.footnote).disabled(busy) }
            if !shot.frames.isEmpty { Toggle("Серия кадров (\(shot.frames.count))", isOn: $tuning.burst).font(.footnote).disabled(busy) }
            if !tuning.fast { TuningControls(soften: $tuning.soften, amount: $tuning.amount).disabled(busy) }
            if busy {
                Button("Остановить") { Enhancer.shared.cancel() }.buttonStyle(.bordered)
            } else {
                Button(result == nil ? "Улучшить" : "Обработать заново") { process() }
                    .buttonStyle(.borderedProminent).foregroundStyle(.black).disabled(applied == tuning)
            }
        }
        .padding().background(Color.black.ignoresSafeArea())
        .onAppear {
            guard original == nil else { return }
            original = UIImage(data: shot.data)
            if enhance { process() }
        }
        .onDisappear { Enhancer.shared.cancel(); UIApplication.shared.isIdleTimerDisabled = false }
    }
    private func process() {
        busy = true
        progress = 0
        note = ""
        UIApplication.shared.isIdleTimerDisabled = true
        let t = tuning
        Enhancer.shared.run(shot, t, progress: { progress = $0 }) { r in
            busy = false
            UIApplication.shared.isIdleTimerDisabled = false
            switch r {
            case .success(let e):
                let first = result == nil
                result = e
                applied = t
                after = true
                if autosave && first { save() }
            case .failure(let e): note = e.localizedDescription
            }
        }
    }
    private func save() {
        let data = after ? (result?.data ?? shot.data) : shot.data
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                DispatchQueue.main.async { note = "Разреши доступ к Фото в Настройках" }
                return
            }
            PHPhotoLibrary.shared().performChanges({
                PHAssetCreationRequest.forAsset().addResource(with: .photo, data: data, options: nil)
            }) { ok, error in
                if let error { journal.error("save", error) }
                DispatchQueue.main.async { note = ok ? "Сохранено в Фото" : (error?.localizedDescription ?? "Не удалось сохранить") }
            }
        }
    }
}

/// Pinch and pan. Keeps the position when the image is swapped, so before and after line up.
struct ZoomableImage: UIViewRepresentable {
    let image: UIImage?
    final class View: UIScrollView, UIScrollViewDelegate {
        let picture = UIImageView()
        private var fitted = CGSize.zero
        override init(frame: CGRect) {
            super.init(frame: frame)
            delegate = self
            minimumZoomScale = 1
            maximumZoomScale = 12
            showsVerticalScrollIndicator = false
            showsHorizontalScrollIndicator = false
            contentInsetAdjustmentBehavior = .never
            picture.contentMode = .scaleAspectFit
            addSubview(picture)
            let tap = UITapGestureRecognizer(target: self, action: #selector(toggle(_:)))
            tap.numberOfTapsRequired = 2
            addGestureRecognizer(tap)
        }
        required init?(coder: NSCoder) { fatalError() }
        override func layoutSubviews() {
            super.layoutSubviews()
            if bounds.size != fitted {
                fitted = bounds.size
                zoomScale = 1
                picture.frame = CGRect(origin: .zero, size: fitted)
                contentSize = fitted
            }
        }
        func viewForZooming(in scrollView: UIScrollView) -> UIView? { picture }
        @objc private func toggle(_ g: UITapGestureRecognizer) {
            if zoomScale > 1.01 { setZoomScale(1, animated: true); return }
            let p = g.location(in: picture), s = CGSize(width: bounds.width / 4, height: bounds.height / 4)
            zoom(to: CGRect(x: p.x - s.width / 2, y: p.y - s.height / 2, width: s.width, height: s.height), animated: true)
        }
    }
    func makeUIView(context: Context) -> View { View() }
    func updateUIView(_ view: View, context: Context) { if view.picture.image !== image { view.picture.image = image } }
}

struct RawControls: View {
    @AppStorage("rawOn") private var on = true
    @AppStorage("rawCount") private var count = 0
    @AppStorage("rawShort") private var short = true
    @AppStorage("rawCrisp") private var crisp = 1.0
    var body: some View {
        Section {
            Toggle("Снимать RAW на зуме", isOn: $on)
            Group {
                Picker("Сырых кадров", selection: $count) { Text("Сама").tag(0); Text("8").tag(8); Text("16").tag(16) }
                Toggle("Короткая выдержка", isOn: $short)
                Picker("Резкость", selection: $crisp) { Text("Мягко").tag(0.5); Text("Норма").tag(1.0); Text("Сильно").tag(1.8) }
            }.disabled(!on)
        } header: { Text("RAW") } footer: { Text("На зуме больше 8× телефон снимает серию сырых кадров и сам складывает их, без обработки Apple. «Сама»: 8 кадров при хорошем свете, 16 в темноте. «Короткая выдержка» убирает смаз от дрожания руки. Если RAW не получится, снимок сделается обычным способом.") }
    }
}

struct SettingsView: View {
    @Environment(\.dismiss) private var dismiss
    @AppStorage("enabled") private var enabled = true
    @AppStorage("soften") private var soften = 0.67
    @AppStorage("cosmetic2") private var amount = 0.5
    @AppStorage("invent2") private var invent = 1.3
    @AppStorage("inventAmount2") private var inventAmount = 1.0
    @AppStorage("inventFrom2") private var inventFrom = 1.5
    @AppStorage("gpu") private var gpu = false
    @AppStorage("burst") private var burst = 12
    @AppStorage("fidelity") private var fidelity = 2
    @AppStorage("letters") private var letters = 1
    @AppStorage("fast") private var fast = true
    @AppStorage("look") private var look = 0
    @AppStorage("early") private var early = true
    @AppStorage("full") private var full = false
    @AppStorage("autosave") private var autosave = false
    var body: some View {
        NavigationStack {
            Form {
                LiveControls()
                RawControls()
                Section {
                    Picker("Серия кадров", selection: $burst) {
                        Text("Выкл").tag(0)
                        Text("6").tag(6)
                        Text("12").tag(12)
                        Text("20").tag(20)
                    }
                    Toggle("Кадры заранее", isOn: $early).disabled(burst == 0)
                } header: { Text("Серия без RAW") } footer: { Text("Работает, когда RAW выключен или не получился. На зуме больше 8× камера снимает серию и складывает её в один кадр: уходит шум, проступает настоящая фактура. Чем больше кадров, тем чище, но дольше держать телефон ровно. «Кадры заранее»: серия копится, пока ты целишься, и снимок делается сразу.") }
                Section {
                    FidelityPicker(fidelity: $fidelity)
                    LettersPicker(letters: $letters)
                } header: { Text("Верность камере") } footer: { Text("«Как в жизни»: нейросеть добавляет только то, что мельче разрешения камеры, надписи и номера не трогает. «Фантазия»: рисует смелее, но может исказить буквы и сделать картинку пластиковой. «Беречь надписи»: мелкие буквы, которые нейросеть превращает в кашу, остаются такими, как их увидела камера.") }
                Section {
                    Toggle("Улучшать зум", isOn: $enabled)
                    EnginePicker(fast: $fast)
                    if fast { FastControls(look: $look, amount: $inventAmount) } else { InventControls(invent: $invent, amount: $inventAmount) }
                    Picker("Включать сама", selection: $inventFrom) {
                        Text("Всегда").tag(1.0)
                        Text("От 10×").tag(1.2)
                        Text("От 12×").tag(1.5)
                        Text("От 16×").tag(2.0)
                        Text("От 24×").tag(3.0)
                    }
                    Toggle("Считать на видеочипе", isOn: $gpu)
                } header: { Text("Дорисовка ИИ") } footer: { Text("«Быстрый»: маленькие сети, которые не ломают надписи. «Фактура» рисует больше мелочей, «Чисто» спокойнее. Stable Diffusion придумывает мелкие детали, которых на снимке не видно. «Смело» прорисовывает больше всего и работает быстрее, «Мягко» спокойнее. До 8× телефон снимает чётко без растягивания, там обработка только портит фактуру. После установки нейросеть один раз готовится до минуты.") }
                if !fast { Section {
                    TuningControls(soften: $soften, amount: $amount)
                } header: { Text("Косметика") } footer: { Text("Маленькая сеть, чистит края. «Детали» сохраняет больше мелкой фактуры, «Чисто» сильнее убирает рваные края и шум. Если картинка кажется искусственной, уменьши силу.") } }
                Section {
                    Toggle("Снимать в 48 Мп", isOn: $full)
                    Toggle("Сохранять сразу", isOn: $autosave)
                } footer: { Text("48 Мп может дать больше деталей днём на 4–8×, но в темноте добавит шум.") }
                Section { NavigationLink("Лог") { LogView() } }
            }
            .navigationTitle("Настройки").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Готово") { dismiss() } }
        }
    }
}

struct LogView: View {
    @State private var text = ""
    var body: some View {
        ScrollView { Text(text.isEmpty ? "Пусто" : text).font(.caption2.monospaced()).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding() }
            .navigationTitle("Лог")
            .toolbar {
                Button { UIPasteboard.general.string = text } label: { Image(systemName: "doc.on.doc") }.accessibilityLabel("Копировать")
                Button { journal.clear(); text = "" } label: { Image(systemName: "trash") }.accessibilityLabel("Очистить")
            }
            .onAppear { text = journal.text() }
    }
}
