
let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
defer { try? FileManager.default.removeItem(at: root) }
let j = Journal(folder: root,limit: 4096)
DispatchQueue.concurrentPerform(iterations: 100) { i in j.log("test","line\n\(i)") }
j.log("capture.begin")
j.error("test",NSError(domain:"test",code:77))
let url = try Journal(folder: root).snapshot()
let contents = try Data(contentsOf:url)
let rows = try contents.split(separator:10).map { try JSONSerialization.jsonObject(with: Data($0)) as! [String:Any] }
precondition(rows.count > 2 && rows.count < 100)
precondition(rows.last?["event"] as? String == "test.error" && rows.last?["capture"] as? Int == 1)
print("Journal rotation, concurrency, restart and export passed")
