import Foundation
@main struct FrameCheck {
    static func main() throws {
        let neutral = [Float](repeating:0.5,count:64*64*3)
        var detail = neutral.indices.map { $0%2 == 0 ? Float(0.125) : Float(0.375) }
        VivoWavelet.fuse(neutral,&detail,64,64)
        for i in detail.indices { precondition(detail[i] == (i%2 == 0 ? 0.375 : 0.625)) }
        print("Wavelet color and detail passed")
        let pattern = (0..<(17*11*4)).map { i in UInt8(truncatingIfNeeded:(i*37) ^ (i/3)) }
        var uv = [UInt8](repeating:0,count:pattern.count)
        try MagicCNR.run(pattern,&uv,width:17,height:11)
        let expected = Array(Data(base64Encoded:"GSIY/7G0qP89TUP/t8K5/25ta/9VTk//lI2V/y4sMf/Bxsz/TVBW/73Dxf98gX//SkpQ/66ztv8tJzf/zcDH/3FqcP++zb7/iY+G/2pzbP+gqZ//T1FL/6amn/9raGj/UlBO/5OZl/8fIyX/0dXV/1FUUv/BwMb/YWNp/2FacP+lm6r/Kigz/8PGwP9ESEb/t7+0/5ObkP9lZV7/oKCY/1NSUP/Kysb/Zmhk/2dpa/+JjI7/Jywp/5WVmv9PTk7/k4yZ/0g8Qf9xa2//nqmq/1ViYf+hr6n/QEhC/5ygmv+eoJv/d3V1/9HQz/8mJSX/pKSq/z1BRf+Znp7/nJ6j/15fW//X1Nr/NDI0/7y7uP8xNDz/cnh3/4aSjP9VXlX/qayk/z0/OP+WkpH/sK2r/3p4eP/Rztb/U1Rb/7W6u/8rLzb/mpya/6Kcn/9hXVv/0si8/zk+SP+ms7P/IzIy/3N7e/+fpqH/VlpW/8XAxP8yMDT/m5ug/yIjLv9wdX3/Gh8l/6yyvP9CSkj/u7++/2lvbv9UUUT/loua/yguM/++ycf/S1FT/73EwP98gX7/S0pL/6+zsv8pKyz/w8TL/2lucf/CyMr/iI2T/21yav+kqJ3/TlJH/6mnkf9qZ27/SVNV/5Gblv8fIiT/z9bS/01WUP/AwsD/YWRi/15gXv+foKT/KCot/8LFyP9ER0z/ur23/5Gblf9eaGL/nKGZ/1xNVv/Hys//Ymlm/2Zpb/+HjY7/Jiws/5OWmv9KUFD/jJGR/z9ARP9sbm//pKem/11eY/+prKT/PklC/5yhlf+co5f/fnJ2/8zS0v8eKSb/oqSt/ztCRf+Znp//m56l/1hgZP/N2dv/LTU1/7e9uf8zNDb/dnV6/4mRiv9PYFb/pqyo/zo/Pv+hjY//rq2t/3d6d//N0Nb/UFZY/7W6uf8tLjT/l52g/5aho/9aYGL/x8vJ/zw+Qf+vrrf/KC8x/299e/+hpKP/VVpW/w==")!)
        for i in uv.indices { precondition(abs(Int(uv[i])-Int(expected[i])) <= 1) }
        print("Magic CNR reflected edges",uv.count)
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
            for w in [1216,4032] {
            let h = w == 1216 ? 896 : 3024
            let src = (0..<(w*h*4)).map { UInt8(truncatingIfNeeded: $0/4) }
            var dst = [UInt8](repeating:0,count:src.count)
            var count = 0
            let changed = try SDFrame.run(src,&dst,inputWidth:w,inputHeight:h,profile:profile) { codes in
                // Identity through the actual I/O quantizers, only for the geometry test.
                count += codes.count
                let z: Float = profile == .base ? 8161 : 7980
                let scale: Float = profile == .base ? 2.253347156511154e-05 : 1.9475597582641058e-05
                return codes.map { tile in tile.map { UInt16((Float($0)/65535/scale + z).rounded()) } }
            }
            precondition(count == 4 && changed == 0)
            for i in stride(from:3,to:dst.count,by:4) { precondition(dst[i] == 255) }
            if w == 4032 {
                let offset = profile == .base ? 8161 : 7980
                _ = try SDFrame.run([UInt8](repeating:0,count:src.count),&dst,inputWidth:w,inputHeight:h,profile:profile,direct:true) { inputs in
                    inputs.map { [UInt16](repeating:UInt16(offset),count:$0.count) }
                }
                for i in dst.indices { precondition(dst[i] == (i%4 == 3 ? 255 : 0)) }
            }
            print("SD frame geometry",profile,count,w*h*3)
            }
        }
    }
}
