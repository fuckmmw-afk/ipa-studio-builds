import CoreML
import Foundation

func test() throws {
    try testFusion()
    let url = try MLModel.compileModel(at: URL(fileURLWithPath:"../VivoCamera/Models/VivoGAN.mlpackage"))
    defer { try? FileManager.default.removeItem(at:url) }
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuOnly
    let model = try MLModel(contentsOf:url,configuration:cfg)
    let n = 544
    let shape = [1,3,n,n]
    let input = try MLMultiArray(shape:shape.map{ NSNumber(value:$0) },dataType:.float32)
    let p = input.dataPointer.assumingMemoryBound(to:Float.self)
    let f = try MLDictionaryFeatureProvider(dictionary:["rgb": MLFeatureValue(multiArray:input)])
    var errors = 0
    for name in ["noise","ramp"] {
        func codes(_ suffix:String) throws -> [UInt16] {
            let d = try Data(contentsOf:URL(fileURLWithPath:name+suffix))
            precondition(d.count == n*n*6)
            return d.withUnsafeBytes { Array($0.bindMemory(to:UInt16.self)) }
        }
        let x = try codes(".raw")
        let ref = try codes(".out")
        for i in x.indices { p[i/3+i%3*n*n] = Float(x[i]) }
        let start = Date()
        let result = try model.prediction(from:f).featureValue(for:"restored")!.multiArrayValue!
        precondition(result.shape.map{$0.intValue} == shape && result.dataType == .float32)
        let s = result.strides.map{$0.intValue}
        let q = result.dataPointer.assumingMemoryBound(to:Float.self)
        var peak: Float = 0
        var mismatch = 0
        withExtendedLifetime(result) {
            for i in ref.indices {
                let v = q[i%3*s[1]+i/3/n*s[2]+i/3%n*s[3]]
                precondition(v.isFinite)
                let delta = abs(v-Float(ref[i]))
                peak = max(peak,delta)
                if delta != 0 { mismatch += 1 }
            }
        }
        print("RGB",name,ref.count,"mismatch",mismatch,"peak",peak,"time",Date().timeIntervalSince(start))
        errors += mismatch
    }
    for n in [544,545,1024,1040,1041,3024,4032] {
        let spans = try GANFrame.axis(n)
        var pos = 0
        for span in spans {
            precondition(span.destination == pos && span.start >= 0 && span.start + 544 <= n)
            precondition(pos >= span.start && pos + span.length <= span.start + 544)
            pos += span.length
        }
        precondition(pos == n)
    }
    let width = 1031, height = 769
    let src = (0..<(width*height*4)).map { UInt8(truncatingIfNeeded: $0/4) }
    var dst = [UInt8](repeating:0,count:src.count)
    let stats = try GANFrame.run(model,src,&dst,width:width,height:height,compute:GANCompute(),url:url,log:{ print("GAN compute",$0) })
    precondition(stats.blocks == 4)
    var serial = [UInt8](repeating:0,count:src.count)
    let baseline = try GANFrame.run(model,src,&serial,width:width,height:height,vit:false,paired:false)
    precondition(serial == dst)
    print("GAN serial vs pair",baseline.seconds,stats.seconds)
    for i in stride(from:3,to:dst.count,by:4) { precondition(dst[i] == 255) }
    print("Whole frame",width,height,stats)
    if errors > 0 { exit(1) }
}
func vitTest() throws {

    let url = try MLModel.compileModel(at: URL(fileURLWithPath:"../VivoCamera/Models/VivoViT.mlpackage"))
    defer { try? FileManager.default.removeItem(at:url) }
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuOnly
    let model = try MLModel(contentsOf:url,configuration:cfg)
    let n = 288
    let shape = [1,3,n,n]
    let input = try MLMultiArray(shape:shape.map{ NSNumber(value:$0) },dataType:.float32)
    let p = input.dataPointer.assumingMemoryBound(to:Float.self)
    let f = try MLDictionaryFeatureProvider(dictionary:["rgb": MLFeatureValue(multiArray:input)])
    var errors = 0
    for name in ["vit-noise","vit-ramp","vit-grey"] {
        func codes(_ suffix:String) throws -> [UInt16] {
            let d = try Data(contentsOf:URL(fileURLWithPath:name+suffix))
            precondition(d.count == n*n*6)
            return d.withUnsafeBytes { Array($0.bindMemory(to:UInt16.self)) }
        }
        let x = try codes(".raw")
        let ref = try codes(".out")
        for i in x.indices { p[i/3+i%3*n*n] = Float(x[i]) }
        let start = Date()
        let result = try model.prediction(from:f).featureValue(for:"restored")!.multiArrayValue!
        precondition(result.shape.map{$0.intValue} == shape && result.dataType == .float32)
        let s = result.strides.map{$0.intValue}
        let q = result.dataPointer.assumingMemoryBound(to:Float.self)
        var peak: Float = 0
        var total = 0.0
        var mismatch = 0
        withExtendedLifetime(result) {
            for i in ref.indices {
                let v = q[i%3*s[1]+i/3/n*s[2]+i/3%n*s[3]]
                precondition(v.isFinite)
                let delta = abs(v-Float(ref[i]))
                peak = max(peak,delta)
                total += Double(delta)
                if delta != 0 { mismatch += 1 }
            }
        }
        print("RGB",name,ref.count,"mismatch",mismatch,"peak",peak,"time",Date().timeIntervalSince(start))
        let mae = total/Double(ref.count)
        print("ViT MAE",mae)
        if peak > 8 || mae > 0.5 { errors += 1 }
    }

    let w = 545, h = 300
    let src = (0..<(w*h*4)).map { UInt8(truncatingIfNeeded:$0/4) }
    var dst = [UInt8](repeating:0,count:src.count)
    let stats = try GANFrame.run(model,src,&dst,width:w,height:h,vit:true,compute:GANCompute(),url:url,log:{ print("ViT compute",$0) })
    print("ViT frame",stats)
    precondition(stats.blocks == 6)
    var serial = [UInt8](repeating:0,count:src.count)
    let baseline = try GANFrame.run(model,src,&serial,width:w,height:h,vit:true,paired:false)
    precondition(serial == dst)
    print("GAN serial vs pair",baseline.seconds,stats.seconds)
    for i in stride(from:3,to:dst.count,by:4) { precondition(dst[i] == 255) }
    if errors > 0 { exit(1) }
}
setbuf(stdout,nil)
do { try test(); try vitTest() } catch { print(error); exit(1) }
