import Foundation
func testFusion() throws {
    let d = try Data(contentsOf:URL(fileURLWithPath:"Fusion.f32"))
    let ref = d.withUnsafeBytes { Array($0.bindMemory(to:Float.self)) }
    let w=41,h=37,W=73,H=69,n=16*3*73,m=16*3*69
    func gen(_ i:Int)->Float { Float((i*73+17)%251)/251 }
    var worst: Float = 0
    for row in 0..<3 {
        for col in 0..<3 {
            var a = (0..<(W*H*3)).map(gen)
            func apply(_ start:Int,_ x:Int,_ y:Int,_ u:Int,_ v:Int,_ hor:Bool,_ reverse:Bool) {
                let edge = GANFrame.Edge(x:x,y:y,w:u,h:v,horizontal:hor,reverse:reverse,values:(start..<(start+u*v*3)).map(gen))
                edge.apply(&a,width:W,base:0)
            }
            if row > 0 { apply(0,16,0,w,16,true,false) }
            if col > 0 { apply(n,0,16,16,h,false,false) }
            if col < 2 { apply(n+m,16+w,16,16,h,false,true) }
            if row < 2 { apply(n+2*m,16,16+h,w,16,true,true) }
            for i in a.indices { worst = max(worst,abs(a[i]-ref[(row*3+col)*a.count+i])) }
        }
    }
    print("Vivo ARM64 fusion",ref.count,"max error",worst)
    precondition(worst < 0.0000002)
}
