import Foundation

// Fixed XML profile, 2x2 tiles, 16-pixel fusion. Working canvas dimensions are inferred.
enum SDFrame {
    static let width = 1216, height = 896
    static let tw = 640, th = 480
    struct Position {
        let start: Int
        let fraction: Float
        init(_ i: Int, _ src: Int, _ dst: Int) {
            let f = max(0,min(Float(src-1),(Float(i)+0.5)*Float(src)/Float(dst)-0.5))
            start = min(src-2,Int(f))
            fraction = f-Float(start)
        }
    }

    static func run(_ src: UnsafePointer<UInt8>, _ dst: UnsafeMutablePointer<UInt8>,
                    inputWidth w: Int, inputHeight h: Int, profile: SDProfile, single: Bool = false,
                    infer: ([UInt16]) throws -> [UInt16]) throws -> Int {
        guard w >= 2, h >= 2 else { throw GANFrame.Failure.dimensions }
        let width = single ? tw : Self.width, height = single ? th : Self.height
        var rgb = [Float](repeating:0,count:width*height*3)
        let inputX = (0..<width).map { Position($0,w,width) }
        let inputY = (0..<height).map { Position($0,h,height) }
        let plane = tw*th
        let zp: Float = profile == .base ? 8161 : 7980
        let scale: Float = profile == .base ? 2.253347156511154e-05 : 1.9475597582641058e-05
        var tiles = [(GANFrame.Span,GANFrame.Span,[UInt16])]()
        let rows = try GANFrame.axis(height,tile:th)
        let cols = try GANFrame.axis(width,tile:tw)
        for row in rows {
            for col in cols {
                var codes = [UInt16](repeating:0,count:3*plane)
                for j in 0..<th {
                    let y = inputY[row.start+j]
                    for i in 0..<tw {
                        let x = inputX[col.start+i]
                        let p = (y.start*w+x.start)*4
                        for c in 0..<3 {
                            let a = Float(src[p+c])*(1-x.fraction)+Float(src[p+4+c])*x.fraction
                            let b = Float(src[p+4*w+c])*(1-x.fraction)+Float(src[p+4*w+4+c])*x.fraction
                            codes[c*plane+j*tw+i] = UInt16(min(65535,(a*(1-y.fraction)+b*y.fraction)*257))
                        }
                    }
                }
                let output = try infer(codes)
                guard output.count == codes.count else { throw GANFrame.Failure.invalidOutput }
                func sample(_ x:Int,_ y:Int,_ c:Int) -> Float {
                    let v = output[c*plane+(y-row.start)*tw+x-col.start]
                    return max(0,min(1,(Float(v)-zp)*scale))
                }
                let l=col.destination, t=row.destination, r=l+col.length, b=t+row.length
                for y in t..<b {
                    for x in l..<r {
                        for c in 0..<3 { rgb[(y*width+x)*3+c] = sample(x,y,c) }
                    }
                }
                // Cache each tile until adjacent central regions have been written.
                tiles.append((col,row,output))
            }
        }
        for (col,row,output) in tiles {
            let l=col.destination, t=row.destination, r=l+col.length, b=t+row.length
            func edge(_ x0:Int,_ y0:Int,_ dx:Int,_ dy:Int,_ horizontal:Bool,_ reverse:Bool) {
                var v = [Float]()
                v.reserveCapacity(dx*dy*3)
                for j in y0..<(y0+dy) {
                    for i in x0..<(x0+dx) {
                        for c in 0..<3 {
                            let u = output[c*plane+(j-row.start)*tw+i-col.start]
                            v.append(max(0,min(1,(Float(u)-zp)*scale)))
                        }
                    }
                }
                GANFrame.Edge(x:x0,y:y0,w:dx,h:dy,horizontal:horizontal,reverse:reverse,values:v).apply(&rgb,width:width,base:0)
            }
            if t>0 { edge(l,t-16,col.length,16,true,false) }
            if l>0 { edge(l-16,t,16,row.length,false,false) }
            if r<width { edge(r,t,16,row.length,false,true) }
            if b<height { edge(l,b,col.length,16,true,true) }
        }
        let outputX = (0..<w).map { Position($0,width,w) }
        var changed = 0
        for j in 0..<h {
            let y = Position(j,height,h)
            for i in 0..<w {
                let x = outputX[i]
                let p = (y.start*width+x.start)*3
                let off = (j*w+i)*4
                for c in 0..<3 {
                    let a = rgb[p+c]*(1-x.fraction)+rgb[p+3+c]*x.fraction
                    let b = rgb[p+3*width+c]*(1-x.fraction)+rgb[p+3*width+3+c]*x.fraction
                    dst[off+c] = UInt8(clamping:Int(((a*(1-y.fraction)+b*y.fraction)*255).rounded()))
                    if dst[off+c] != src[off+c] { changed += 1 }
                }
                dst[off+3] = 255
            }
        }
        return changed
    }
}
