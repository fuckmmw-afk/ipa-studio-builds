import Foundation
import CoreML

// Interleaved sRGB bytes, 4 bytes per pixel. Input and output must not alias.
enum GANFrame {
    enum Failure: Error { case dimensions, invalidOutput, invalidCode }
    struct Span {
        let start: Int
        let destination: Int
        let length: Int
    }
    static func axis(_ n: Int) throws -> [Span] {
        guard (544...100000).contains(n) else { throw Failure.dimensions }
        let count = n == 544 ? 1 : (n - 16 + 511) / 512
        return (0..<count).map { i in
            let d = i * 512
            let origin = i == 0 ? 0 : (i == count-1 ? n-544 : d-16)
            return Span(start: origin,destination: d,length: i == count-1 ? n-d : 512)
        }
    }
    static func run(_ model: MLModel, _ src: UnsafePointer<UInt8>, _ dst: UnsafeMutablePointer<UInt8>,
                    width: Int, height: Int) throws -> (seconds: Double, blocks: Int, changed: Int) {
        let rows = try axis(height), columns = try axis(width)
        let input = try MLMultiArray(shape:[1,3,544,544],dataType:.float32)
        let x = input.dataPointer.assumingMemoryBound(to:Float.self)
        let a = input.strides.map { $0.intValue }
        let features = try MLDictionaryFeatureProvider(dictionary:["rgb":MLFeatureValue(multiArray:input)])
        var seconds = 0.0, changed = 0
        for row in rows {
            for col in columns {
                try autoreleasepool {
                    for j in 0..<544 {
                        let base = ((row.start+j)*width+col.start)*4
                        for i in 0..<544 {
                            for c in 0..<3 {
                                x[c*a[1]+j*a[2]+i*a[3]] = Float(src[base+i*4+c])*257
                            }
                        }
                    }
                    let start = ProcessInfo.processInfo.systemUptime
                    guard let output = try model.prediction(from:features).featureValue(for:"restored")?.multiArrayValue,
                          output.dataType == .float32, output.shape.map({$0.intValue}) == [1,3,544,544]
                    else { throw Failure.invalidOutput }
                    seconds += ProcessInfo.processInfo.systemUptime-start
                    let b = output.strides.map { $0.intValue }
                    let y = output.dataPointer.assumingMemoryBound(to:Float.self)
                    defer { withExtendedLifetime(output) {} }
                    for j in row.destination..<(row.destination+row.length) {
                        for i in col.destination..<(col.destination+col.length) {
                            let off = (j*width+i)*4
                            let q = (j-row.start)*b[2]+(i-col.start)*b[3]
                            for c in 0..<3 {
                                let v = y[q+c*b[1]]
                                guard v.isFinite && v >= 0 && v <= 65535 else { throw Failure.invalidCode }
                                let channel = ((v-32768)*5.0324284529779106e-05 + 1)*127.5
                                let byte = UInt8(min(255,max(0,channel)).rounded())
                                dst[off+c] = byte
                                if src[off+c] != byte { changed += 1 }
                            }
                            dst[off+3] = 255
                        }
                    }
                }
            }
        }
        return (seconds,rows.count*columns.count,changed)
    }
}
