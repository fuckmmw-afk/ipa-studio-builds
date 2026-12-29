import Foundation

// Fixed XML profile, 2x2 tiles, 16-pixel fusion. Working canvas dimensions are inferred.
enum SDFrame {
    static let width = 1216, height = 896
    static let tw = 640, th = 480
    struct Position {
        let start: Int
        let fraction: Float
        init(_ i: Int, _ src: Int, _ dst: Int, direct: Bool = false) {
            let f = direct ? Float(i)*(Float(src)/Float(dst)) : max(0,min(Float(src-1),(Float(i)+0.5)*Float(src)/Float(dst)-0.5))
            start = min(src-2,Int(f))
            fraction = f-Float(start)
        }
    }

    // libvivo_magic clLanczos3ResizeRGBU8ToRGBF32, including the unusual tap order.
    static let table: [Float] = (0...30).map { i in
        if i == 0 { return 1 }
        let x = Double(Float(i)/10)
        let a = x * Double.pi
        return Float(sin(a)*3*sin(a/3)/(x*(Double.pi*Double.pi)*x))
    }
    struct Taps {
        var index = SIMD8<Int32>(repeating:0)
        var weight = SIMD8<Float>(repeating:0)
        init(_ i:Int, _ n:Int, _ m:Int) {
            let f = max(0,min(Float(n-1),(Float(i)+0.5)*(Float(n)/Float(m))-0.5))
            var sum:Float = 0
            for (k,d) in [-1,0,1,2,3,-2].enumerated() {
                let t = min(n-1,max(0,Int(f)+d))
                index[k] = Int32(t)
                weight[k] = SDFrame.table[Int(abs(f-Float(t))*10)]
                sum += weight[k]
            }
            weight /= SIMD8<Float>(repeating:sum)
        }
    }
    static func prepare(_ src:UnsafePointer<UInt8>,_ w:Int,_ h:Int) -> [Float] {
        let xs = (0..<width).map { Taps($0,w,width) }
        var result = [Float](repeating:0,count:width*height*3)
        var line = [SIMD3<Float>](repeating:.zero,count:width)
        for j in 0..<height {
            let y = Taps(j,h,height)
            for k in 0..<6 {
                let row = Int(y.index[k])*w*4
                for i in 0..<width {
                    let x = xs[i]
                    var rgb = SIMD3<Float>.zero
                    for a in 0..<6 {
                        let p = row+Int(x.index[a])*4
                        let pixel = SIMD3<Float>(Float(src[p]),Float(src[p+1]),Float(src[p+2]))
                        rgb += pixel*x.weight[a]
                    }
                    if k == 0 { line[i] = .zero }
                    line[i] += rgb.rounded(.down)*y.weight[k]
                }
            }
            for i in 0..<width {
                for c in 0..<3 { result[(j*width+i)*3+c] = min(255,max(0,line[i][c]))/255 }
            }
        }
        return result
    }

    static func run(_ src: UnsafePointer<UInt8>, _ dst: UnsafeMutablePointer<UInt8>,
                    inputWidth w: Int, inputHeight h: Int, profile: SDProfile, direct: Bool = false,
                    infer: ([[UInt16]]) throws -> [[UInt16]]) throws -> Int {
        guard w >= 2, h >= 2 else { throw GANFrame.Failure.dimensions }
        let source = prepare(src,w,h)
        var rgb = [Float](repeating:0,count:source.count)
        let plane = tw*th
        let zp: Float = profile == .base ? 8161 : 7980
        let scale: Float = profile == .base ? 2.253347156511154e-05 : 1.9475597582641058e-05
        var tiles = [(GANFrame.Span,GANFrame.Span,[UInt16])]()
        let rows = try GANFrame.axis(height,tile:th)
        let cols = try GANFrame.axis(width,tile:tw)
        var inputs = [[UInt16]]()
        for row in rows {
            for col in cols {
                var codes = [UInt16](repeating:0,count:3*plane)
                for j in 0..<th {
                    for i in 0..<tw {
                        let p = ((row.start+j)*width+col.start+i)*3
                        for c in 0..<3 { codes[c*plane+j*tw+i] = UInt16(source[p+c]*65535) }
                    }
                }
                inputs.append(codes)
            }
        }
        let outputs = try infer(inputs)
        guard outputs.count == inputs.count else { throw GANFrame.Failure.invalidOutput }
        for row in rows {
            for col in cols {
                let output = outputs[tiles.count]
                guard output.count == plane*3 else { throw GANFrame.Failure.invalidOutput }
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
        VivoWavelet.fuse(source,&rgb,width,height)
        // iPhone adaptation: lift only the fused correction to the original sampling grid.
        if !direct { for i in rgb.indices { rgb[i] -= source[i] } }
        let outputX = (0..<w).map { Position($0,width,w,direct:direct) }
        var changed = 0
        for j in 0..<h {
            let y = Position(j,height,h,direct:direct)
            for i in 0..<w {
                let x = outputX[i]
                let p = (y.start*width+x.start)*3
                let off = (j*w+i)*4
                for c in 0..<3 {
                    let a = rgb[p+c]*(1-x.fraction)+rgb[p+3+c]*x.fraction
                    let b = rgb[p+3*width+c]*(1-x.fraction)+rgb[p+3*width+3+c]*x.fraction
                    let v = a*(1-y.fraction)+b*y.fraction
                    if direct {
                        // clImageResizeRGBF32ConvertRGBU16_Bit, followed by iPhone RGB8 encoding.
                        let u14 = Int(min(65535,max(0,v*65535))) >> 2
                        dst[off+c] = UInt8((u14*255+8191)/16383)
                    } else {
                        dst[off+c] = UInt8(clamping:Int((Float(src[off+c])+v*255).rounded()))
                    }
                    if dst[off+c] != src[off+c] { changed += 1 }
                }
                dst[off+3] = 255
            }
        }
        return changed
    }
}

// Separate GanProcess path at +0x44824, not a mandatory filter on the network outputs.
enum MagicCNR {
    static func run(_ src: UnsafePointer<UInt8>, _ dst: UnsafeMutablePointer<UInt8>,
                    width w:Int, height h:Int) throws {
        guard w > 3, h > 3 else { throw GANFrame.Failure.dimensions }
        func reflect(_ i:Int,_ n:Int) -> Int { i >= n ? 2*(n-1)-i : abs(i) }
        func read(_ p:Int) -> SIMD3<Float> {
            SIMD3<Float>(Float(src[p]),Float(src[p+1]),Float(src[p+2]))/255
        }
        func luma(_ rgb:SIMD3<Float>) -> Float {
            min(1,max(0,0.299*rgb.x + 0.587*rgb.y + 0.114*rgb.z))
        }
        var uv = [SIMD2<Float>](repeating:.zero,count:w+6)
        var ring = [SIMD2<Float>](repeating:.zero,count:7*w)
        for j in 0..<h {
            for y in min(h,j == 0 ? 0 : j+3)..<min(h,j+4) {
                for x in 0..<w {
                    let rgb = read((y*w+x)*4)
                    let v = luma(rgb)
                    let cr = min(1,max(0,(rgb.x-v)*0.713+0.5))
                    let cb = min(1,max(0,(rgb.z-v)*0.564+0.5))
                    uv[x+3] = SIMD2<Float>(cr,cb)
                }
                for k in 1...3 {
                    uv[3-k] = uv[3+k]
                    uv[w+2+k] = uv[w+2-k]
                }
                for x in 0..<w {
                    var acc = SIMD2<Float>.zero
                    for k in 0..<7 { acc += uv[x+k] }
                    ring[y%7*w+x] = acc/7
                }
            }
            let offsets = (-3...3).map { reflect(j+$0,h)%7*w }
            for x in 0..<w {
                let p = (j*w+x)*4
                let v = luma(read(p))
                var acc = SIMD2<Float>.zero
                for off in offsets { acc += ring[off+x] }
                let cr = acc.x/7-0.5, cb = acc.y/7-0.5
                let rgb = SIMD3<Float>(v+1.403*cr,v-0.714*cr-0.344*cb,v+1.773*cb)
                for c in 0..<3 { dst[p+c] = UInt8(clamping:Int((rgb[c]*255).rounded())) }
                dst[p+3] = 255
            }
        }
    }
}

// libvivo_magic +0x7c350 and +0x8d9f8. The two decompositions are linear
// before the final clamp, so filter their difference using two reusable planes.
enum VivoWavelet {
    static func low(_ input:[Float], _ output:inout [Float], _ w:Int, _ h:Int, _ r:Int) {
        let s = w*3
        for y in 0..<h {
            let up = (y <= r ? y+r : y-r)*s
            let down = (y+r >= h-1 ? y-r : y+r)*s
            let mid = y*s
            for x in 0..<w {
                let left = (x < r ? x+r : x-r)*3
                let right = (x < w-r ? x+r : x-r)*3
                for c in 0..<3 {
                    let i = x*3+c
                    let a = input[up+left+c]+2*input[up+i]+input[up+right+c]
                    let b = input[mid+left+c]+2*input[mid+i]+input[mid+right+c]
                    let d = input[down+left+c]+2*input[down+i]+input[down+right+c]
                    output[mid+i] = (a+2*b+d)*0.0625
                }
            }
        }
    }
    static func fuse(_ source:[Float], _ result:inout [Float], _ w:Int, _ h:Int) {
        precondition(w>33 && h>33 && source.count == w*h*3 && result.count == source.count)
        var a = [Float](repeating:0,count:source.count)
        var b = a
        for i in a.indices { a[i] = source[i]-result[i] }
        for r in [1,2,4,8,16] {
            low(a,&b,w,h,r)
            swap(&a,&b)
        }
        for i in a.indices { result[i] = min(1,max(0,result[i]+a[i])) }
    }
}
