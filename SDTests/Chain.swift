import CoreML
import Foundation

@main
struct Chain {
    static func main() throws {
        setbuf(stdout,nil)
        var failures = [String]()
        for profile in SDProfile.allCases {
            let folder = URL(fileURLWithPath:"Programs/\(profile.rawValue)", isDirectory:true)
            precondition(FileManager.default.fileExists(atPath:folder.path))
            let pipeline = try SDPipeline(profile:profile,directory:folder,compiled:false)
            var input = [UInt16](repeating: 0, count: 921600)
            for i in input.indices {
                let interleaved = (i % 307200) * 3 + i / 307200
                input[i] = UInt16((interleaved % 256) * 257)
            }
            let start = Date()
            let batch = try pipeline.runBatch([input,Array(input.reversed()),input,input]) { name, codes in
                print(profile,name,codes.count,codes[0].count)
            }
            let output = batch[0]
            precondition(batch.count == 4 && batch[1] != output && batch[2] == output && batch[3] == output)
            precondition(output.count == input.count && output.min() != output.max())
            let reference = try Data(contentsOf:URL(fileURLWithPath:profile.rawValue+".synthetic.u16"))
            let expected = reference.withUnsafeBytes { Array($0.bindMemory(to:UInt16.self)) }
            precondition(expected.count == output.count)
            var peak = 0, total = 0
            for i in expected.indices {
                let d = abs(Int(expected[i])-Int(output[i]))
                peak = max(peak,d)
                total += d
            }
            let scale: Double = profile == .base ? 2.253347156511154e-05 : 1.9475597582641058e-05
            let mae = Double(total)/Double(output.count)
            print("Full SD tile",profile,Date().timeIntervalSince(start),"MAE",mae,"peak",peak,"RGB8 MAE",mae*scale*255)
            if mae*scale*255 >= 0.5 { failures.append(profile.rawValue) }
        }
        precondition(failures.isEmpty, "SD parity failed for \(failures)")
    }
}
