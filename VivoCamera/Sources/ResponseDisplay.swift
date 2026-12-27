// Display only. The convolution's input, output and learned weights are untouched.
enum ResponseDisplay {
    static func render(_ values: [Float], side: Int = 288) -> [UInt8] {
        precondition(side > 2 && values.count == side*side)
        var interior = [Float]()
        interior.reserveCapacity((side-2)*(side-2))
        for y in 1..<(side-1) {
            interior.append(contentsOf: values[(y*side+1)..<(y*side+side-1)])
        }
        interior.sort()
        let low = interior[interior.count/100]
        let high = interior[interior.count*99/100]
        let dynamic = high > low + max(0.0001,high*0.001)
        var result = [UInt8](repeating: 0,count: values.count)
        for y in 0..<side {
            for x in 0..<side {
                // Extend the nearest valid response over the one-pixel padding boundary.
                let v = values[min(side-2,max(1,y))*side + min(side-2,max(1,x))]
                let t = dynamic ? (v-low)/(high-low) : v/max(0.0001,interior.last ?? 0)
                result[y*side+x] = UInt8((max(0,min(1,t))*255).rounded())
            }
        }
        return result
    }
}
