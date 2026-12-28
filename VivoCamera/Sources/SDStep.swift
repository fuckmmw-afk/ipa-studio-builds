import Foundation

enum SDProfile: String, CaseIterable {
    case base, highratio
    var channels: Int { self == .base ? 16 : 4 }

    // Parameters from the graph I/O in the original QNN contexts.
    func step(_ encoded: [UInt16], _ noise: [UInt16]) throws -> [UInt16] {
        guard encoded.count == 4800 * channels, noise.count == encoded.count else {
            throw StepError.invalidLatent
        }
        let params: (Float, Float, Float, Float, Float, Float)
        switch self {
        case .base:
            params = (38402, 0.00011922608246095479, 33742, 8.852611063048244e-05, 37007, 0.00013456420856527984)
        case .highratio:
            params = (32352, 0.00012155278091086075, 34807, 0.00014950873446650803, 30509, 0.00012982514454051852)
        }
        let (xz,xs,ez,es,yz,ys) = params
        let alpha: Float = 0.7537
        let factor = -(1 - alpha).squareRoot()
        let root = alpha.squareRoot()
        return encoded.indices.map { i in
            let x = (Float(encoded[i]) - xz) * xs
            let e = (Float(noise[i]) - ez) * es
            let y = x.addingProduct(factor,e) / root
            return UInt16(min(65535, max(0, y / ys + yz + 0.5)))
        }
    }
    enum StepError: Error { case invalidLatent }
}

enum VivoMode: String, CaseIterable {
    case vit = "GAN ViT"
    case unet = "GAN UNet"
    case base = "SD Base"
    case high = "SD High"
    case chroma = "UV"
    var profile: SDProfile? {
        switch self {
        case .base: return .base
        case .high: return .highratio
        default: return nil
        }
    }
    // NiceMagicConfig.xml default route, Vivo Bayer profile 3, no special-scene override.
    static func route(_ zoom: Float) -> VivoMode? {
        guard zoom >= 9.9, zoom < 1000 else { return nil }
        if zoom < 26 { return .unet }
        if zoom < 48.6 { return .vit }
        return zoom < 89 ? .base : .high
    }
}
