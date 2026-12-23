import AVFoundation
import OnnxRuntimeBindings
import XCTest
@testable import VolleySplice

final class JointVideoTests: XCTestCase {
    private let media = MediaDescription(duration: 2, width: 224, height: 126, rotation: 0, audio: false)

    func testFullFrameEligibilityAndClippedUnionOfTrajectoryWindows() throws {
        XCTAssertTrue(PlayerVideo.supports(media: media, roi: .fullFrame, switches: false))
        XCTAssertFalse(PlayerVideo.supports(media: media, roi: AnalysisRegion(), switches: true))
        var rotated = media
        rotated.rotation = 90
        XCTAssertFalse(PlayerVideo.supports(media: rotated, roi: .fullFrame, switches: true))
        rotated.width = media.height
        rotated.height = media.width
        XCTAssertTrue(PlayerVideo.supports(media: rotated, roi: .fullFrame, switches: true))
        XCTAssertFalse(PlayerVideo.supports(media: rotated, roi: .fullFrame, switches: false))
        var small = media
        small.width = 192
        small.height = 108
        XCTAssertFalse(PlayerVideo.supports(media: small, roi: .fullFrame, switches: false))
        XCTAssertEqual(ServingBallVideo.ticks([2.25, 2.26], start: 0, end: 6), Array(16...44))
        XCTAssertEqual(ServingBallVideo.ticks([0.1, 0.5], start: 0.15, end: 2), Array(2...19))
    }

    func testNativeMotionPlanesMatchOriginalONNXDetector() throws {
        let assets = try JointAssets.load()
        let original = try assets.session("ball")
        let optimized = try assets.session("ballHead")
        let pixels = 512 * 288
        let frames = NSMutableData(length: 9 * pixels)!
        let packed = NSMutableData(length: 6 * pixels * MemoryLayout<Float>.stride)!
        let images = try ORTValue(tensorData: frames, elementType: .uInt8, shape: [1, 3, 288, 512, 3])
        let features = try ORTValue(tensorData: packed, elementType: .float, shape: [1, 6, 288, 512])
        var state: UInt32 = 17
        for _ in 0..<5 {
            var source = [[UInt8]]()
            for frame in 0..<3 {
                let offset = frame * pixels * 3
                let bytes = frames.mutableBytes.advanced(by: offset).assumingMemoryBound(to: UInt8.self)
                for i in 0..<(pixels * 3) {
                    state = state &* 1664525 &+ 1013904223
                    bytes[i] = UInt8(state >> 24)
                }
                source.append(Array(UnsafeBufferPointer(start: bytes, count: pixels * 3)))
            }
            ServingBallVideo.pack(source[0], source[1], source[2], into: packed)
            let expected = try original.run(withInputs: ["images": images], outputNames: ["peaks", "logits"], runOptions: nil)
            let actual = try optimized.run(withInputs: ["features": features], outputNames: ["peaks", "logits"], runOptions: nil)
            for name in ["peaks", "logits"] {
                let reference = try XCTUnwrap(expected[name]).tensorData() as Data
                let output = try XCTUnwrap(actual[name]).tensorData() as Data
                XCTAssertEqual(output, reference, name)
            }
        }
    }

    func testBundledDetectorsAcceptNV12AndKeepTripletsInsideEachWindow() throws {
        let assets = try JointAssets.load()
        for asset in ["primary", "fallback"] {
            XCTAssertEqual(try Data(contentsOf: assets.url(asset)).count, 18200)
        }
        let detector = try XCTUnwrap(PlayerVideo.make(media: media, roi: .fullFrame, start: 0.24, end: 2, switches: true))
        XCTAssertEqual(detector.times, [0, 0.5, 1, 1.5])
        var image: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, media.width, media.height,
                                          kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, nil, &image), kCVReturnSuccess)
        let buffer = try XCTUnwrap(image)
        CVPixelBufferLockBaseAddress(buffer, [])
        for plane in 0..<2 {
            let pixels = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(buffer, plane)?.assumingMemoryBound(to: UInt8.self))
            let count = CVPixelBufferGetBytesPerRowOfPlane(buffer, plane) * CVPixelBufferGetHeightOfPlane(buffer, plane)
            pixels.update(repeating: plane == 0 ? 192 : 128, count: count)
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        detector.accept(0, buffer)
        XCTAssertThrowsError(try detector.finish())
        detector.reset()
        for index in [2, 3, 1, 0] { detector.accept(index, buffer) }
        _ = try detector.finish()

        let ball = try ServingBallVideo(assets: assets)
        XCTAssertThrowsError(try ball.accept(0, 0.061, buffer))
        let ticks = [0, 1, 2, 3, 10, 11, 12]
        for tick in ticks { try ball.accept(tick, Double(tick) / 10, buffer) }
        let peaks = try ball.finish(ticks: ticks)
        XCTAssertEqual(peaks.keys.sorted(), [1, 2, 11])
        XCTAssertTrue(peaks.values.allSatisfy { $0.count == 36 && $0.allSatisfy(\.isFinite) })
        XCTAssertEqual(peaks[1], peaks[2])
        XCTAssertEqual(peaks[1], peaks[11])
        ball.reset()
        for tick in 0...7 { try ball.accept(tick, Double(tick) / 10, buffer) }
        let repeated = try ball.finish(ticks: Array(0...7))
        XCTAssertEqual(repeated.keys.sorted(), Array(1...6))
        XCTAssertTrue(repeated.values.allSatisfy { $0 == peaks[1] })
    }
}
