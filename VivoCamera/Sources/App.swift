import AVFoundation
import SwiftUI

@main
struct VivoCameraApp: App {
    var body: some Scene { WindowGroup { CameraScreen().preferredColorScheme(.dark) } }
}

final class Preview: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var video: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
}
struct Viewfinder: UIViewRepresentable {
    let session: AVCaptureSession
    func makeUIView(context: Context) -> Preview {
        let v = Preview()
        v.video.videoGravity = .resizeAspectFill
        v.video.session = session
        return v
    }
    func updateUIView(_ uiView: Preview, context: Context) {}
}

struct CameraScreen: View {
    @StateObject private var cam = Camera()
    @Environment(\.scenePhase) private var phase
    @State private var scale: CGFloat = 1
    @State private var baseScale: CGFloat = 1
    @State private var share = false
    @State private var report: URL?
    private var logs: some View {
        Button {
            do {
                journal.log("journal.export")
                report = try journal.snapshot()
                share = true
            } catch { cam.error = "Ошибка экспорта журнала · " + error.localizedDescription }
        } label: { Label("Лог", systemImage: "square.and.arrow.up") }
    }
    private let accent = Color(red: 0.95, green: 0.83, blue: 0.37)
    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            Viewfinder(session: cam.session).ignoresSafeArea().opacity(cam.original == nil ? 1 : 0)
            if let original = cam.original {
                VStack(spacing: 12) {
                    HStack {
                        Button { cam.close(); scale = 1; baseScale = 1 } label: { Label("Камера", systemImage: "chevron.left") }
                        Spacer()
                        logs
                        Spacer()
                        Button { cam.save() } label: { Label("Сохранить", systemImage: "square.and.arrow.down") }
                    }.disabled(cam.busy)
                    GeometryReader { geo in
                        Image(uiImage: cam.displayed ?? original)
                            .resizable().scaledToFit().scaleEffect(scale)
                            .frame(width: geo.size.width,height: geo.size.height).clipped()
                            .gesture(MagnificationGesture().onChanged { scale = min(8,max(1,baseScale * $0)) }.onEnded { _ in baseScale = scale })
                            .onTapGesture(count: 2) { scale = scale > 1 ? 1 : 3; baseScale = scale }
                    }
                    if cam.feature != nil {
                        Picker("Сравнение", selection: $cam.viewIndex) {
                            Text("Оригинал").tag(0)
                            if cam.processed != nil { Text("Vivo CNR").tag(1) }
                            if cam.centerCrop != nil { Text("Центр").tag(3) }
                            if cam.feature != nil { Text(cam.resultMode.rawValue).tag(2) }
                        }.pickerStyle(.segmented).disabled(cam.busy)
                        .onChange(of: cam.viewIndex) { _ in cam.saved = "" }
                    }
                    if cam.viewIndex == 2 { Text(cam.resultMode.rawValue + " · полный кадр").font(.caption) }
                    if cam.viewIndex == 3 { Text("Центр оригинала · 288 × 288").font(.caption) }
                    if cam.busy { ProgressView() }
                    Text(cam.status).font(.footnote.monospacedDigit()).multilineTextAlignment(.center)
                    if !cam.saved.isEmpty { Text(cam.saved).font(.footnote).foregroundStyle(accent) }
                    issue
                }.padding(.horizontal)
            } else {
                LinearGradient(colors: [.black.opacity(0.7),.clear,.clear,.black.opacity(0.85)],startPoint:.top,endPoint:.bottom).ignoresSafeArea()
                VStack {
                    HStack { Spacer(); logs }
                    if cam.enabled {
                        HStack {
                            Toggle("Сравнить CNR",isOn:Binding(get:{ !cam.fast },set:{ cam.fast = !$0 }))
                            Toggle("Авто по зуму",isOn:$cam.automatic)
                        }.font(.subheadline).disabled(cam.busy)
                        if cam.automatic || cam.mode.profile != nil {
                            Toggle("SD без добавления исходных деталей",isOn:$cam.directSD)
                                .font(.caption).disabled(cam.busy)
                        }
                        if cam.automatic {
                            Text(cam.autoLabel).font(.caption.monospacedDigit())
                        } else {
                            Picker("Модель", selection: $cam.mode) {
                                ForEach(VivoMode.allCases, id: \.self) { mode in
                                    Text(mode.rawValue).tag(mode)
                                }
                            }.pickerStyle(.segmented).disabled(cam.busy)
                        }
                    }
                    Toggle(isOn: $cam.enabled) {
                        VStack(alignment: .leading) {
                            Text("Vivo Nice Magic").font(.headline)
                            Text("Полный размер снимка").font(.caption)
                        }
                    }.tint(accent).disabled(cam.busy)
                    Spacer()
                    issue
                    if cam.denied {
                        Button("Настройки") { if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) } }
                    } else if cam.error != nil && !cam.busy {
                        Button("Повторить") { cam.start() }
                    }
                    Spacer()
                    HStack(spacing: 6) {
                        ForEach(cam.lenses) { lens in
                            Button(lens.name) { cam.choose(lens) }
                                .font(.caption.weight(.medium)).lineLimit(1).minimumScaleFactor(0.65)
                                .padding(.horizontal,10).padding(.vertical,10)
                                .foregroundColor(cam.selected == lens.id ? .black : .white)
                                .background(cam.selected == lens.id ? accent : Color.black.opacity(0.55), in: Capsule())
                        }
                    }.disabled(!cam.ready || cam.busy)
                    HStack {
                        Slider(value: Binding(get: { cam.zoom },set: { cam.setZoom($0) }), in: 1...max(1.01,cam.limit))
                        Text(String(format: "%.1f×",cam.zoom)).monospacedDigit().frame(width: 60)
                    }.disabled(!cam.ready || cam.busy || cam.limit <= 1).padding(.vertical,10)
                    Button { cam.capture() } label: {
                        ZStack {
                            Circle().strokeBorder(.white,lineWidth: 3)
                            if cam.busy { ProgressView() }
                            else { Circle().fill(.white).padding(7) }
                        }.frame(width: 78,height: 78)
                    }.disabled(!cam.ready || cam.busy).opacity(cam.ready ? 1 : 0.5).accessibilityLabel("Снять фото")
                }.padding()
            }
        }.tint(accent).statusBarHidden()
        .sheet(isPresented: $share) {
            if let report = report { ExportSheet(url: report) }
        }
        .onAppear {
            let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "?"
            journal.log("app.open","build=\(build) iOS=\(UIDevice.current.systemVersion) ram=\(ProcessInfo.processInfo.physicalMemory)")
            cam.start()
        }
        .onChange(of: cam.enabled) { journal.log("processing.toggle",String($0)) }
        .onChange(of: cam.viewIndex) { journal.log("view",String($0)) }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in journal.log("memory.warning") }
        .onReceive(NotificationCenter.default.publisher(for: ProcessInfo.thermalStateDidChangeNotification)) { _ in journal.log("thermal",String(ProcessInfo.processInfo.thermalState.rawValue)) }
        .onReceive(NotificationCenter.default.publisher(for: AVCaptureSession.runtimeErrorNotification, object: cam.session)) { note in
            if let error = note.userInfo?[AVCaptureSessionErrorKey] as? NSError { journal.error("session",error); cam.fail(error) }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVCaptureSession.wasInterruptedNotification, object: cam.session)) { note in
            journal.log("session.interrupted",String(describing: note.userInfo?[AVCaptureSessionInterruptionReasonKey]))
        }
        .onReceive(NotificationCenter.default.publisher(for: AVCaptureSession.interruptionEndedNotification, object: cam.session)) { _ in journal.log("session.resumed") }
        .onChange(of: phase) { p in
            journal.log("phase",String(describing:p))
            if p == .active { cam.start() }
            else if p == .background { cam.stop() }
        }
    }
    @ViewBuilder private var issue: some View {
        if let message = cam.error {
            Text(message).font(.footnote).multilineTextAlignment(.center)
                .padding(10).background(.black.opacity(0.8),in: RoundedRectangle(cornerRadius: 12))
        }
    }
}

struct ExportSheet: UIViewControllerRepresentable {
    let url: URL
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: [url], applicationActivities: nil)
    }
    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}
