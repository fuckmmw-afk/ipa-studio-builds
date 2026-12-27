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
    func snapshot() throws -> URL {
        lock.lock()
        defer { lock.unlock() }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("VivoCamera-log.txt")
        var data = Data()
        for src in [previous,file] where FileManager.default.fileExists(atPath: src.path) {
            data.append(try Data(contentsOf: src))
        }
        if failed { data.append(Data("{\"event\":\"journal.write_failed\"}\n".utf8)) }
        guard !data.isEmpty else { throw CocoaError(.fileReadNoSuchFile) }
        try data.write(to: url, options: .atomic)
        return url
    }
}
let journal = Journal.shared
