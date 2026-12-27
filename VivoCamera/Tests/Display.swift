let n = 288
var data = [Float](repeating: 10000,count: n*n)
for row in 1..<(n-1) {
    for col in 1..<(n-1) { data[row*n+col] = Float(8+col%36) }
}
let display = ResponseDisplay.render(data)
precondition(display.max() == 255 && display.min() == 0)
precondition(display[0] == display[n+1] && display[n-1] == display[2*n-2])
precondition(display[n+20] > 100 && display[n+20] < 180)
for val in [Float(0),Float(42)] {
    let flat = ResponseDisplay.render(Array(repeating: val,count: n*n))
    precondition(flat.max() == flat.min())
}
print("Display range, boundary and flat field checks passed")
