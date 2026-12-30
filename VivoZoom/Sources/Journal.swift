import Foundation

final class Journal: @unchecked Sendable {
    static let shared = Journal()
    private let lock = NSLock()
    private let folder: URL
    private var file: URL { folder.appendingPathComponent("events.jsonl") }
    private var previous: URL { folder.appendingPathComponent("previous.jsonl") }
    private let limit: UInt64
    private let session = UUID().uuidString
    private var capture = 0
    private var failed = false
    init(folder: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Diagnostics"), limit: UInt64 = 2097152) {
        self.folder = folder
        self.limit = limit
    }
    private func prepare() throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var dir = folder
        var flags = URLResourceValues()
        flags.isExcludedFromBackup = true
        try dir.setResourceValues(flags)
    }
    func log(_ event: String, _ details: String = "") {
        lock.lock()
        defer { lock.unlock() }
        if event == "capture.begin" { capture += 1 }
        do {
            let fm = FileManager.default
            if !fm.fileExists(atPath: folder.path) { try prepare() }
            let row: [String:Any] = ["time": Date().timeIntervalSince1970, "uptime": ProcessInfo.processInfo.systemUptime,
                "session": session, "capture": capture, "event": event, "detail": String(details.prefix(2048))]
            var data = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
            data.append(10)
            if let size = (try? fm.attributesOfItem(atPath: file.path))?[.size] as? NSNumber, size.uint64Value >= limit {
                if fm.fileExists(atPath: previous.path) { try fm.removeItem(at: previous) }
                try fm.moveItem(at: file, to: previous)
            }
            if !fm.fileExists(atPath: file.path) { try data.write(to: file, options: .atomic) }
            else {
                let handle = try FileHandle(forWritingTo: file)
                defer { try? handle.close() }
                try handle.seekToEnd()
                try handle.write(contentsOf: data)
            }
        } catch { failed = true; NSLog("Diagnostics write failed %ld", (error as NSError).code) }
    }
    func error(_ stage: String, _ error: Error) {
        let n = error as NSError
        log(stage + ".error", "\(n.domain) \(n.code) " + error.localizedDescription.replacingOccurrences(of: NSHomeDirectory(), with: "~"))
    }
    /// Readable log for the in-app screen, newest last.
    func text() -> String {
        lock.lock()
        defer { lock.unlock() }
        let clock = DateFormatter()
        clock.dateFormat = "dd.MM HH:mm:ss"
        return [previous, file].compactMap { try? Data(contentsOf: $0) }.flatMap { $0.split(separator: 10) }.suffix(400).compactMap { line in
            guard let row = try? JSONSerialization.jsonObject(with: Data(line)) as? [String: Any],
                  let t = row["time"] as? Double, let e = row["event"] as? String else { return nil }
            return "\(clock.string(from: Date(timeIntervalSince1970: t)))  \(e)  \(row["detail"] as? String ?? "")"
        }.joined(separator: "\n")
    }
    func clear() {
        lock.lock()
        defer { lock.unlock() }
        for url in [previous, file] { try? FileManager.default.removeItem(at: url) }
    }
}
let journal = Journal.shared
