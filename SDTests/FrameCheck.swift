import Foundation
@main struct FrameCheck {
    static func main() throws {
        let cases: [(Float,VivoMode?)] = [
            (1, nil),
            (9.89, nil),
            (9.9, .unet),
            (10, .unet),
            (23.99, .unet),
            (24, .unet),
            (25.99, .unet),
            (26, .vit),
            (40, .vit),
            (48.59, .vit),
            (48.6, .base),
            (50, .base),
            (80, .base),
            (88.999, .base),
            (89, .high),
            (100, .high),
            (999, .high),
            (1000, nil)
        ]
        for (z,m) in cases { precondition(VivoMode.route(z) == m) }
        print("Vivo zoom profiles",cases.count)
        for profile in SDProfile.allCases {
            for single in [true,false] {
            let w = single ? 640 : 1216, h = single ? 480 : 896
            let src = (0..<(w*h*4)).map { UInt8(truncatingIfNeeded: $0/4) }
            var dst = [UInt8](repeating:0,count:src.count)
            var count = 0
            let changed = try SDFrame.run(src,&dst,inputWidth:w,inputHeight:h,profile:profile,single:single) { codes in
                // Identity through the actual I/O quantizers, only for the geometry test.
                count += 1
                let z: Float = profile == .base ? 8161 : 7980
                let scale: Float = profile == .base ? 2.253347156511154e-05 : 1.9475597582641058e-05
                return codes.map { UInt16((Float($0)/65535/scale + z).rounded()) }
            }
            precondition(count == (single ? 1 : 4) && changed == 0)
            for i in stride(from:3,to:dst.count,by:4) { precondition(dst[i] == 255) }
            print("SD frame geometry",profile,count,w*h*3)
            }
        }
    }
}
