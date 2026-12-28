import CoreML
import Foundation

@main
struct Chain {
    static func main() throws {
        setbuf(stdout,nil)
        for profile in SDProfile.allCases {
            let folder = URL(fileURLWithPath:"Programs/\(profile.rawValue)", isDirectory:true)
            guard FileManager.default.fileExists(atPath:folder.path) else { continue }
            let pipeline = try SDPipeline(profile:profile,directory:folder,compiled:false)
            var input = [UInt16](repeating: 0, count: 921600)
            for i in input.indices {
                let interleaved = (i % 307200) * 3 + i / 307200
                input[i] = UInt16((interleaved % 256) * 257)
            }
            let start = Date()
            let output = try pipeline.run(input) { name, codes in
                print(profile,name,codes.count,codes.min()!,codes.max()!,codes.reduce(0) { $0 + Int($1) })
            }
            precondition(output.count == input.count && output.min() != output.max())
            print("Full SD tile",profile,Date().timeIntervalSince(start))
        }
    }
}
