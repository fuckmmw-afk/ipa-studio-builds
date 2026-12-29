import Foundation
import CoreML
@main struct Labels {
 static func main() throws {
    let source = URL(fileURLWithPath:"SPELabels.mlpackage")
    let url = try MLModel.compileModel(at:source)
    defer { try? FileManager.default.removeItem(at:url) }
    let model = try MLModel(contentsOf:url)
    let input = try MLMultiArray(shape:[120,160,152],dataType:.float32)
    let p = input.dataPointer.assumingMemoryBound(to:Float.self)
    for i in 0..<input.count {
        let tie = (i / (160*152))%2 == 0 && (i%152 == 7 || i%152 == 136)
        p[i] = tie ? 255 : Float((i*17+i/13)%251)
    }
    let f = try MLDictionaryFeatureProvider(dictionary:["scores":MLFeatureValue(multiArray:input)])
    let labels = try model.prediction(from:f).featureValue(for:"labels")!.multiArrayValue!
    let expected = try Data(contentsOf:URL(fileURLWithPath:"labels.u8"))
    precondition(labels.count == 19200)
    for i in 0..<labels.count { precondition(labels[i].intValue == Int(expected[i])) }
    print("SPE labels matched",labels.count)
 }
}
