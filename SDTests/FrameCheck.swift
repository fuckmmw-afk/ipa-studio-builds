import Foundation
@main struct FrameCheck {
    static func main() throws {
        for profile in SDProfile.allCases {
            let w = 1216, h = 896
            let src = (0..<(w*h*4)).map { UInt8(truncatingIfNeeded: $0/4) }
            var dst = [UInt8](repeating:0,count:src.count)
            var count = 0
            let changed = try SDFrame.run(src,&dst,inputWidth:w,inputHeight:h,profile:profile) { codes in
                // Identity through the actual I/O quantizers, only for the geometry test.
                count += 1
                let z: Float = profile == .base ? 8161 : 7980
                let scale: Float = profile == .base ? 2.253347156511154e-05 : 1.9475597582641058e-05
                return codes.map { UInt16((Float($0)/65535/scale + z).rounded()) }
            }
            precondition(count == 4 && changed == 0)
            for i in stride(from:3,to:dst.count,by:4) { precondition(dst[i] == 255) }
            print("SD frame geometry",profile,count,w*h*3)
        }
    }
}
