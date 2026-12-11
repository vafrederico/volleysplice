import Foundation
import XCTest
@testable import VolleyCore

final class Mp4AndDecodePlanTests: XCTestCase {

    // MARK: - BitstreamFrameClassifier (AVC)

    func testAvcNonReferenceAndIdrAcrossAllNaluLengthSizes() {
        for lenSize in 1...4 {
            let nonRef = lengthPrefixed(lenSize, [
                [0x09, 0x30],             // AUD (9)
                [0x06, 0x05, 0x01, 0x02], // SEI (6)
                [0x0C, 0xFF],             // Filler (12)
                [0x01, 0x9A, 0x24]        // Non-ref slice (type 1, nal_ref_idc = 0)
            ])
            XCTAssertTrue(
                BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                    codec: .avc, data: nonRef, naluLengthSize: lenSize
                ),
                "lenSize=\(lenSize)"
            )
            XCTAssertFalse(
                BitstreamFrameClassifier.isIdrLengthPrefixed(
                    codec: .avc, data: nonRef, naluLengthSize: lenSize
                ),
                "lenSize=\(lenSize)"
            )

            // Verify pointer overloads with non-zero offset & exact slice length
            let padded: [UInt8] = [0xDE, 0xAD, 0xBE] + nonRef + [0xEF, 0xCA]
            padded.withUnsafeBytes { raw in
                XCTAssertTrue(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                    codec: .avc, data: raw, offset: 3, length: nonRef.count, naluLengthSize: lenSize
                ))
                XCTAssertFalse(BitstreamFrameClassifier.isIdrLengthPrefixed(
                    codec: .avc, data: raw, offset: 3, length: nonRef.count, naluLengthSize: lenSize
                ))
            }
            padded.withUnsafeBufferPointer { buf in
                XCTAssertTrue(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                    codec: .avc, data: buf, offset: 3, length: nonRef.count, naluLengthSize: lenSize
                ))
                XCTAssertFalse(BitstreamFrameClassifier.isIdrLengthPrefixed(
                    codec: .avc, data: buf, offset: 3, length: nonRef.count, naluLengthSize: lenSize
                ))
            }

            // Multi-slice non-reference frame (types 1..4 with nal_ref_idc = 0)
            let multiSlice = lengthPrefixed(lenSize, [[0x01, 0x11], [0x02, 0x22], [0x03, 0x33], [0x04, 0x44]])
            XCTAssertTrue(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                codec: .avc, data: multiSlice, naluLengthSize: lenSize
            ))
        }
    }

    func testAvcRejectsReferenceSlicesIdrParameterSetsAndMalformed() {
        // Reference slices: nal_ref_idc in 1...3
        for hdr: UInt8 in [0x21, 0x41, 0x61, 0x22, 0x43, 0x64] {
            let sample = lengthPrefixed(4, [[hdr, 0x10, 0x20]])
            XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                codec: .avc, data: sample, naluLengthSize: 4
            ))
            XCTAssertFalse(BitstreamFrameClassifier.isIdrLengthPrefixed(
                codec: .avc, data: sample, naluLengthSize: 4
            ))
        }

        // Mixed non-ref + ref slice in one access unit -> must return false
        let mixed = lengthPrefixed(4, [[0x01, 0x10], [0x41, 0x20]])
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: mixed, naluLengthSize: 4
        ))

        // Closed-GOP IDR (type 5) with SPS/PPS/AUD
        let idr = lengthPrefixed(4, [
            [0x09, 0x10],             // AUD
            [0x67, 0x42, 0x00, 0x1F], // SPS (7)
            [0x68, 0xCE, 0x3C],       // PPS (8)
            [0x65, 0x88, 0x84]        // IDR (5)
        ])
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: idr, naluLengthSize: 4
        ))
        XCTAssertTrue(BitstreamFrameClassifier.isIdrLengthPrefixed(
            codec: .avc, data: idr, naluLengthSize: 4
        ))

        // Even malformed IDR with nal_ref_idc == 0 (0x05) is never disposable
        let idrZeroRef = lengthPrefixed(4, [[0x05, 0x88]])
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: idrZeroRef, naluLengthSize: 4
        ))
        XCTAssertTrue(BitstreamFrameClassifier.isIdrLengthPrefixed(
            codec: .avc, data: idrZeroRef, naluLengthSize: 4
        ))

        // Parameter sets / EOS / EOB alongside non-ref slice -> must return false
        for nonVclType: UInt8 in [7, 8, 10, 11, 13, 15] {
            let withParam = lengthPrefixed(4, [[0x60 | nonVclType, 0x01], [0x01, 0x02]])
            XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                codec: .avc, data: withParam, naluLengthSize: 4
            ))
        }

        // Non-VCL only (AUD + SEI) -> no VCL -> false
        let nonVclOnly = lengthPrefixed(4, [[0x09, 0x10], [0x06, 0x05]])
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: nonVclOnly, naluLengthSize: 4
        ))
        XCTAssertFalse(BitstreamFrameClassifier.isIdrLengthPrefixed(
            codec: .avc, data: nonVclOnly, naluLengthSize: 4
        ))

        // Forbidden zero bit set (0x81) -> malformed -> false
        let forbidden = lengthPrefixed(4, [[0x81, 0x10]])
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: forbidden, naluLengthSize: 4
        ))
    }

    // MARK: - BitstreamFrameClassifier (HEVC & Malformed)

    func testHevcClassificationRulesAndCraRejection() {
        let disposableTypes = [0, 2, 4, 6, 8] // TRAIL_N, TSA_N, STSA_N, RADL_N, RASL_N
        let referenceTypes = [1, 3, 5, 7, 9, 16, 17, 18, 21] // *_R, BLA, CRA (open-GOP)
        let idrTypes = [19, 20] // IDR_W_RADL, IDR_N_LP

        for type in disposableTypes {
            let sample = lengthPrefixed(4, [
                hevcNalu(type: 35, layerId: 0, tidPlus1: 1, payload: [0x50]), // AUD
                hevcNalu(type: 39, layerId: 0, tidPlus1: 1, payload: [0x01]), // PREFIX_SEI
                hevcNalu(type: type, layerId: 0, tidPlus1: 2, payload: [0xAA, 0xBB]),
                hevcNalu(type: 62, layerId: 0, tidPlus1: 1, payload: [0x7E])  // RPU
            ])
            XCTAssertTrue(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                codec: .hevc, data: sample, naluLengthSize: 4
            ), "HEVC disposable type \(type)")
            XCTAssertFalse(BitstreamFrameClassifier.isIdrLengthPrefixed(
                codec: .hevc, data: sample, naluLengthSize: 4
            ), "HEVC disposable type \(type) must not be IDR")
        }

        for type in referenceTypes {
            let sample = lengthPrefixed(4, [hevcNalu(type: type, layerId: 0, tidPlus1: 1, payload: [0xAA])])
            XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                codec: .hevc, data: sample, naluLengthSize: 4
            ), "HEVC ref type \(type)")
            XCTAssertFalse(BitstreamFrameClassifier.isIdrLengthPrefixed(
                codec: .hevc, data: sample, naluLengthSize: 4
            ), "HEVC type \(type) (incl. CRA 21) must not be closed-GOP IDR")
        }

        for type in idrTypes {
            let sample = lengthPrefixed(4, [
                hevcNalu(type: 32, layerId: 0, tidPlus1: 1, payload: [0x01]), // VPS
                hevcNalu(type: 33, layerId: 0, tidPlus1: 1, payload: [0x02]), // SPS
                hevcNalu(type: 34, layerId: 0, tidPlus1: 1, payload: [0x03]), // PPS
                hevcNalu(type: type, layerId: 0, tidPlus1: 1, payload: [0xAA])
            ])
            XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                codec: .hevc, data: sample, naluLengthSize: 4
            ))
            XCTAssertTrue(BitstreamFrameClassifier.isIdrLengthPrefixed(
                codec: .hevc, data: sample, naluLengthSize: 4
            ))
        }

        // Parameter sets / EOS alongside TRAIL_N must NOT be disposable
        for psType in [32, 33, 34, 36, 37, 63] {
            let withPs = lengthPrefixed(4, [
                hevcNalu(type: psType, layerId: 0, tidPlus1: 1, payload: [0x01]),
                hevcNalu(type: 0, layerId: 0, tidPlus1: 1, payload: [0xAA])
            ])
            XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
                codec: .hevc, data: withPs, naluLengthSize: 4
            ))
        }

        // Invalid temporal_id_plus1 == 0, non-zero layerId, truncated 1-byte NALU -> false
        let badTid = lengthPrefixed(4, [hevcNalu(type: 0, layerId: 0, tidPlus1: 0, payload: [0xAA])])
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .hevc, data: badTid, naluLengthSize: 4
        ))
        let nonZeroLayer = lengthPrefixed(4, [hevcNalu(type: 0, layerId: 1, tidPlus1: 1, payload: [0xAA])])
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .hevc, data: nonZeroLayer, naluLengthSize: 4
        ))
        let truncatedNalu = lengthPrefixed(4, [[0x00]])
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .hevc, data: truncatedNalu, naluLengthSize: 4
        ))
    }

    func testUnknownCodecsAndCorruptLengthPrefixesFailClosed() {
        let validAvc = lengthPrefixed(4, [[0x01, 0x10]])
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .unknown, data: validAvc, naluLengthSize: 4
        ))
        XCTAssertFalse(BitstreamFrameClassifier.isIdrLengthPrefixed(
            codec: .unknown, data: validAvc, naluLengthSize: 4
        ))
        XCTAssertEqual(BitstreamFrameClassifier.codecKind(forMime: "video/avc"), .avc)
        XCTAssertEqual(BitstreamFrameClassifier.codecKind(forMime: "video/hevc"), .hevc)
        XCTAssertEqual(BitstreamFrameClassifier.codecKind(forMime: "video/dolby-vision"), .hevc)
        XCTAssertEqual(BitstreamFrameClassifier.codecKind(forMime: "video/vp9"), .unknown)
        XCTAssertEqual(BitstreamFrameClassifier.codecKind(forMime: nil), .unknown)

        // Corrupt lengths, overflows, invalid naluLengthSize, out-of-bounds
        let tooLong: [UInt8] = [0x00, 0x00, 0x00, 0x10, 0x01, 0x02]
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: tooLong, naluLengthSize: 4
        ))
        let overflowLen: [UInt8] = [0xFF, 0xFF, 0xFF, 0xFF, 0x01]
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: overflowLen, naluLengthSize: 4
        ))
        let truncatedPrefix: [UInt8] = [0x00, 0x00, 0x01]
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: truncatedPrefix, naluLengthSize: 4
        ))
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: validAvc, naluLengthSize: 0
        ))
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: validAvc, naluLengthSize: 5
        ))
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: validAvc, offset: -1, length: 4, naluLengthSize: 4
        ))
        XCTAssertFalse(BitstreamFrameClassifier.isNonReferenceLengthPrefixed(
            codec: .avc, data: validAvc, offset: 0, length: 99, naluLengthSize: 4
        ))
    }

    // MARK: - Mp4TrackIndex & Mp4BufferedReader

    func testParsesBundledEditorFixtureAndClassifiesSamplesWithBufferedReader() throws {
        let testsDir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let iosRoot = testsDir.deletingLastPathComponent()
        let stagedMp4 = iosRoot.appendingPathComponent("Fixtures/ios-editor-fixture.mp4")
        let fixtureB64 = testsDir.appendingPathComponent("Fixtures/ios-editor-fixture.mp4.b64")

        let mp4Data: Data
        if FileManager.default.fileExists(atPath: stagedMp4.path) {
            mp4Data = try Data(contentsOf: stagedMp4)
        } else if FileManager.default.fileExists(atPath: fixtureB64.path) {
            let b64Text = try String(contentsOf: fixtureB64, encoding: .utf8)
            mp4Data = try XCTUnwrap(Data(base64Encoded: b64Text, options: .ignoreUnknownCharacters))
        } else {
            throw XCTSkip("ios-editor-fixture MP4 not present in Fixtures/ or Tests/Fixtures/")
        }

        let memIndex = try XCTUnwrap(Mp4TrackIndex.parse(data: mp4Data, wantVideo: true, wantAudio: false))
        let memTrack = try XCTUnwrap(memIndex.videoTrack)

        let tempFile = try writeTempFile(name: "ios-editor-fixture.mp4", data: mp4Data)
        defer { try? FileManager.default.removeItem(at: tempFile) }

        let fileTrack = try XCTUnwrap(Mp4TrackIndex.parseVideoTrack(url: tempFile))
        XCTAssertEqual(fileTrack.sampleCount, 200)
        XCTAssertEqual(fileTrack.sampleCount, memTrack.sampleCount)
        XCTAssertEqual(fileTrack.codec, .avc)
        XCTAssertEqual(fileTrack.mimeType, "video/avc")
        XCTAssertEqual(fileTrack.naluLengthSize, 4)
        XCTAssertEqual(fileTrack.mediaTimescale, 10_240)
        XCTAssertEqual(fileTrack.movieTimescale, 10_240)
        XCTAssertTrue(fileTrack.hasEditList)
        XCTAssertFalse(fileTrack.hasNegativePresentationTime)
        XCTAssertEqual(fileTrack.ptsTicks, memTrack.ptsTicks)
        XCTAssertEqual(fileTrack.dtsTicks, memTrack.dtsTicks)
        XCTAssertEqual(fileTrack.offsets, memTrack.offsets)
        XCTAssertEqual(fileTrack.sizes, memTrack.sizes)
        XCTAssertEqual(fileTrack.syncSampleIndices, Array(stride(from: 0, to: 200, by: 10)))
        XCTAssertEqual(fileTrack.cleanClosedGopCutIndices, Array(stride(from: 0, to: 200, by: 10)))
        XCTAssertEqual(fileTrack.sortedPresentationTimes.first ?? -1, 0.0, accuracy: 1e-12)
        XCTAssertEqual(fileTrack.sortedPresentationTimes.last ?? -1, 19.9, accuracy: 1e-12)

        // Share one Mp4FileDescriptor across two Mp4BufferedReader instances (small buffer to exercise refills).
        let sharedFd = try Mp4FileDescriptor(url: tempFile)
        let readerA = Mp4BufferedReader(descriptor: sharedFd, bufferSize: 4096)
        let readerB = Mp4BufferedReader(descriptor: sharedFd, bufferSize: 8192)
        defer {
            readerA.close()
            readerB.close()
        }

        var idrCount = 0
        var nonRefCount = 0
        for i in 0..<fileTrack.sampleCount {
            let isIdr = try readerA.isSampleIdr(track: fileTrack, sampleIndex: i)
            let isNonRef = try readerB.isSampleDisposableNonReference(track: fileTrack, sampleIndex: i)
            if isIdr { idrCount += 1 }
            if isNonRef { nonRefCount += 1 }
            XCTAssertFalse(isIdr && isNonRef)
            if fileTrack.isSyncSample(i) {
                XCTAssertTrue(isIdr, "Sync sample \(i) must be closed-GOP IDR")
            }
            let copied = try readerA.readSampleData(offset: fileTrack.offsets[i], length: Int(fileTrack.sizes[i]))
            let viewMatched: Bool = try readerB.withSampleBytes(
                offset: fileTrack.offsets[i],
                length: Int(fileTrack.sizes[i])
            ) { raw in
                Data(raw) == copied
            }
            XCTAssertTrue(viewMatched)
        }
        XCTAssertEqual(idrCount, 20)
        XCTAssertEqual(nonRefCount, 80)
    }

    func testParsesSignedCttsV1TwoEntryElstLargeBoxCo64MoovAfterMdatAndStz2() throws {
        // 1. ctts v1 (signed negative offsets) + 2-entry elst (empty edit + media shift)
        //    + 64-bit box size (size == 1) + co64 + moov-after-mdat + hvc1 (naluLengthSize=2)
        //    + ignored meta track
        let samples: [[UInt8]] = [
            lengthPrefixed(2, [hevcNalu(type: 19, layerId: 0, tidPlus1: 1, payload: [0xAA, 0xBB])]),
            lengthPrefixed(2, [hevcNalu(type: 1, layerId: 0, tidPlus1: 1, payload: [0x11, 0x22, 0x33])]),
            lengthPrefixed(2, [hevcNalu(type: 0, layerId: 0, tidPlus1: 2, payload: [0x44])]),
            lengthPrefixed(2, [hevcNalu(type: 0, layerId: 0, tidPlus1: 2, payload: [0x55, 0x66])])
        ]
        var builder = SyntheticMp4Builder()
        builder.movieTimescale = 1_000
        builder.trackTimescale = 10_000
        builder.codecFourCC = "hvc1"
        builder.naluLengthSize = 2
        builder.samples = samples
        builder.sttsCounts = [4]
        builder.sttsDeltas = [1_000]
        builder.cttsVersion = 1
        builder.cttsCounts = [1, 1, 1, 1]
        builder.cttsOffsets = [0, 2_000, -1_000, -1_000]
        builder.elstVersion = 1
        builder.elstDurations = [250, 10_000]
        builder.elstMediaTimes = [-1, 500]
        builder.elstRates = [0x0001_0000, 0x0001_0000]
        builder.stssEntries = [1]
        builder.useCo64 = true
        builder.useLargeSizeMoov = true
        builder.addIgnoredMetaTrack = true

        let mp4 = builder.build()
        let file = try writeTempFile(name: "synthetic-hevc.mp4", data: mp4)
        defer { try? FileManager.default.removeItem(at: file) }

        let idx = try XCTUnwrap(Mp4TrackIndex.parse(url: file, wantVideo: true, wantAudio: false))
        let track = try XCTUnwrap(idx.videoTrack)
        XCTAssertEqual(track.codec, .hevc)
        XCTAssertEqual(track.mimeType, "video/hevc")
        XCTAssertEqual(track.naluLengthSize, 2)
        XCTAssertEqual(track.mediaTimescale, 10_000)
        XCTAssertEqual(track.movieTimescale, 1_000)
        // rawCts: [0, 3000, 1000, 2000], + emptyEdit(250 * 10000 / 1000 = 2500) - shift(500)
        // => ptsTicks: [2000, 5000, 3000, 4000] => [0.2, 0.5, 0.3, 0.4]
        XCTAssertEqual(track.ptsTicks, [2_000, 5_000, 3_000, 4_000])
        XCTAssertEqual(track.ptsSeconds, [0.2, 0.5, 0.3, 0.4])
        XCTAssertEqual(track.sortedPresentationTimes, [0.2, 0.3, 0.4, 0.5])
        XCTAssertEqual(track.dtsTicks, [2_000, 3_000, 4_000, 5_000])

        let reader = try Mp4BufferedReader(url: file)
        defer { reader.close() }
        XCTAssertTrue(try reader.isSampleIdr(track: track, sampleIndex: 0))
        XCTAssertFalse(try reader.isSampleDisposableNonReference(track: track, sampleIndex: 0))
        XCTAssertFalse(try reader.isSampleDisposableNonReference(track: track, sampleIndex: 1))
        XCTAssertTrue(try reader.isSampleDisposableNonReference(track: track, sampleIndex: 2))
        XCTAssertTrue(try reader.isSampleDisposableNonReference(track: track, sampleIndex: 3))

        // 2. Compact stz2 across 4-bit, 8-bit, and 16-bit field sizes + moov-before-mdat
        for fieldSize in [4, 8, 16] {
            var stz2Builder = SyntheticMp4Builder()
            stz2Builder.codecFourCC = "avc1"
            stz2Builder.naluLengthSize = 4
            stz2Builder.samples = [
                lengthPrefixed(4, [[0x65, 0x01, 0x02]]), // 7 bytes (fits in 4-bit <= 15)
                lengthPrefixed(4, [[0x01, 0x03, 0x04, 0x05]]), // 8 bytes
                lengthPrefixed(4, [[0x01, 0x06]]) // 6 bytes
            ]
            stz2Builder.sttsCounts = [3]
            stz2Builder.sttsDeltas = [1_000]
            stz2Builder.stz2FieldSize = fieldSize
            stz2Builder.moovBeforeMdat = (fieldSize == 8)
            let data = stz2Builder.build()
            let container = try XCTUnwrap(Mp4TrackIndex.parse(data: data), "stz2 fieldSize=\(fieldSize)")
            let t = try XCTUnwrap(container.videoTrack)
            XCTAssertEqual(t.sizes, [7, 8, 6])
        }

        // 3. Oversized sample streaming NALU header peek (> reader bufferSize)
        var hugePayload = [UInt8](repeating: 0xAB, count: 16_384)
        hugePayload[0] = 0x01 // non-ref AVC slice
        let hugeSample = lengthPrefixed(4, [hugePayload])
        var hugeBuilder = SyntheticMp4Builder()
        hugeBuilder.codecFourCC = "avc1"
        hugeBuilder.naluLengthSize = 4
        hugeBuilder.samples = [hugeSample]
        hugeBuilder.sttsCounts = [1]
        hugeBuilder.sttsDeltas = [1_000]
        let hugeFile = try writeTempFile(name: "oversized-sample.mp4", data: hugeBuilder.build())
        defer { try? FileManager.default.removeItem(at: hugeFile) }
        let hugeTrack = try XCTUnwrap(Mp4TrackIndex.parseVideoTrack(url: hugeFile))
        let smallBufReader = try Mp4BufferedReader(url: hugeFile, bufferSize: 4096)
        defer { smallBufReader.close() }
        XCTAssertTrue(try smallBufReader.isSampleDisposableNonReference(track: hugeTrack, sampleIndex: 0))
        XCTAssertFalse(try smallBufReader.isSampleIdr(track: hugeTrack, sampleIndex: 0))
        let readBack = try smallBufReader.readSampleData(offset: hugeTrack.offsets[0], length: Int(hugeTrack.sizes[0]))
        XCTAssertEqual(readBack, Data(hugeSample))
    }

    func testCleanClosedGopCutIndicesExcludesOpenGopAndCrossingBFrames() {
        let pts: [Int64] = [
            0, 300, 100, 200,         // GOP 0: max = 300
            400, 700, 500, 600,       // GOP 1 (clean closed): min = 400 > 300
            1_000, 800, 900,          // GOP 2 (open GOP): idx 9 has 800 < 1000
            1_100, 1_200              // GOP 3 (clean closed): min = 1100 > 1000
        ]
        XCTAssertEqual(
            Mp4TrackIndex.TrackIndex.computeCleanClosedGopCutIndices(ptsTicks: pts, syncSampleIndices: [0, 4, 8, 11]),
            [0, 4, 11]
        )

        let crossingFromLeft: [Int64] = [0, 500, 100, 400, 600]
        XCTAssertEqual(
            Mp4TrackIndex.TrackIndex.computeCleanClosedGopCutIndices(ptsTicks: crossingFromLeft, syncSampleIndices: [0, 3]),
            [0]
        )
    }

    func testFailsClosedOnFragmentedEncryptedMultipleStsdMalformedAndComplexElst() {
        let validSample = [lengthPrefixed(4, [[0x65, 0x01, 0x02]])]

        // 1. Fragmented MP4 (mvex inside moov)
        var mvex = SyntheticMp4Builder()
        mvex.samples = validSample; mvex.sttsCounts = [1]; mvex.sttsDeltas = [1_000]; mvex.addMvex = true
        XCTAssertNil(Mp4TrackIndex.parse(data: mvex.build()))

        // 2. Fragmented MP4 (top-level moof)
        var moof = SyntheticMp4Builder()
        moof.samples = validSample; moof.sttsCounts = [1]; moof.sttsDeltas = [1_000]; moof.addTopLevelMoof = true
        XCTAssertNil(Mp4TrackIndex.parse(data: moof.build()))

        // 3. Multiple sample descriptions in stsd
        var multiStsd = SyntheticMp4Builder()
        multiStsd.samples = validSample; multiStsd.sttsCounts = [1]; multiStsd.sttsDeltas = [1_000]; multiStsd.stsdEntryCount = 2
        XCTAssertNil(Mp4TrackIndex.parse(data: multiStsd.build()))

        // 4. Encrypted video (encv)
        var encv = SyntheticMp4Builder()
        encv.codecFourCC = "encv"; encv.samples = validSample; encv.sttsCounts = [1]; encv.sttsDeltas = [1_000]
        XCTAssertNil(Mp4TrackIndex.parse(data: encv.build()))

        // 5. Encrypted via sinf box
        var sinf = SyntheticMp4Builder()
        sinf.samples = validSample; sinf.sttsCounts = [1]; sinf.sttsDeltas = [1_000]; sinf.addSinf = true
        XCTAssertNil(Mp4TrackIndex.parse(data: sinf.build()))

        // 6. Complex 3-entry elst
        var elst3 = SyntheticMp4Builder()
        elst3.samples = validSample; elst3.sttsCounts = [1]; elst3.sttsDeltas = [1_000]
        elst3.elstVersion = 0; elst3.elstDurations = [100, 100, 100]; elst3.elstMediaTimes = [-1, 0, 500]
        elst3.elstRates = [0x0001_0000, 0x0001_0000, 0x0001_0000]
        XCTAssertNil(Mp4TrackIndex.parse(data: elst3.build()))

        // 7. 2-media-entry elst (no empty edit)
        var elst2m = SyntheticMp4Builder()
        elst2m.samples = validSample; elst2m.sttsCounts = [1]; elst2m.sttsDeltas = [1_000]
        elst2m.elstVersion = 0; elst2m.elstDurations = [100, 100]; elst2m.elstMediaTimes = [0, 500]
        elst2m.elstRates = [0x0001_0000, 0x0001_0000]
        XCTAssertNil(Mp4TrackIndex.parse(data: elst2m.build()))

        // 8. Non-1.0x elst rate
        var slowMo = SyntheticMp4Builder()
        slowMo.samples = validSample; slowMo.sttsCounts = [1]; slowMo.sttsDeltas = [1_000]
        slowMo.elstVersion = 0; slowMo.elstDurations = [1_000]; slowMo.elstMediaTimes = [0]; slowMo.elstRates = [0x0000_8000]
        XCTAssertNil(Mp4TrackIndex.parse(data: slowMo.build()))

        // 9. Zero samples & missing stts & truncated file & non-MP4
        var zero = SyntheticMp4Builder()
        zero.samples = []; zero.sttsCounts = []; zero.sttsDeltas = []
        XCTAssertNil(Mp4TrackIndex.parse(data: zero.build()))

        var noStts = SyntheticMp4Builder()
        noStts.samples = validSample; noStts.omitStts = true
        XCTAssertNil(Mp4TrackIndex.parse(data: noStts.build()))

        var valid = SyntheticMp4Builder()
        valid.samples = validSample; valid.sttsCounts = [1]; valid.sttsDeltas = [1_000]
        let validBytes = valid.build()
        XCTAssertNil(Mp4TrackIndex.parse(data: validBytes.dropLast(2)))
        XCTAssertNil(Mp4TrackIndex.parse(data: Data([0x1A, 0x45, 0xDF, 0xA3, 0, 0, 0, 0, 0, 0, 0, 0])))

        // 10. Dolby Vision (dvh1) with avcC instead of hvcC -> fail closed
        var dvAvcc = SyntheticMp4Builder()
        dvAvcc.codecFourCC = "dvh1"; dvAvcc.forceAvcConfig = true
        dvAvcc.samples = validSample; dvAvcc.sttsCounts = [1]; dvAvcc.sttsDeltas = [1_000]
        XCTAssertNil(Mp4TrackIndex.parse(data: dvAvcc.build()))
    }

    // MARK: - VideoDecodePlan (Main Video)

    func testPlanMainVideoPartialWindowBoundsAndBFrameReorderAndDuplicatePts() throws {
        // 1. Partial window skips leading/trailing footage ONLY onto verified closed-GOP IDRs.
        let total = 600
        let pts = (0..<total).map { Double($0) / 30.0 }
        let cuts = Array(stride(from: 0, to: total, by: 60))
        // Window [8.5, 12.5): first target 8.5s -> sample 255; cut 240 is marked non-IDR -> must fall back to 180.
        let targets = try VideoFrameSelection.targets(start: 8.5, end: 12.5, fps: 4)
        let plan = try VideoDecodePlan.planMainVideo(
            ptsSeconds: pts,
            syncIndices: cuts,
            cleanCutIndices: cuts,
            targets: targets,
            end: 12.5,
            maxChunks: 1,
            isIdr: { $0 != 240 }
        )
        XCTAssertEqual(plan.startSampleIndex, 180)
        // Last target 12.25s -> sample 367 or 368 (367/30=12.2333, 368/30=12.2667 -> 367 is closer? 0.016667 tie -> prefersEarlier = 367!)
        let expectedPts = try VideoFrameSelection.select(presentationTimes: pts, targets: targets, end: 12.5)
        XCTAssertEqual(plan.targetPresentationTimes, expectedPts)
        XCTAssertEqual(plan.endSampleIndexExclusive, (plan.materializedSampleIndices.max() ?? -1) + 1)
        XCTAssertLessThan(plan.endSampleIndexExclusive, 375)

        // 2. Prior bracketing frame wins on clipped start (4.98s beats 5.03s IDR for target 5.0s).
        let bracketPts = [0.0, 2.0, 4.0, 4.98, 5.03, 5.25, 5.50]
        let bracketCuts = [0, 2, 4]
        let bracketPlan = try VideoDecodePlan.planMainVideo(
            ptsSeconds: bracketPts,
            syncIndices: bracketCuts,
            cleanCutIndices: bracketCuts,
            targets: [5.0, 5.25],
            end: 5.5,
            isIdr: { _ in true }
        )
        XCTAssertEqual(bracketPlan.targetSampleIndices, [3, 5])
        XCTAssertEqual(bracketPlan.startSampleIndex, 2) // Cannot start at IDR 4 because sample 3 (4.98s) won target 5.0!
        XCTAssertEqual(bracketPlan.endSampleIndexExclusive, 6)

        // 3. B-frame reorder at tail: decode order I(0), P(3), B(1), B(2), P(6), B(4), B(5)
        let bPts = [0.0, 0.3, 0.1, 0.2, 0.6, 0.4, 0.5]
        let bPlan = try VideoDecodePlan.planMainVideo(
            ptsSeconds: bPts,
            syncIndices: [0],
            cleanCutIndices: [0],
            targets: [0.1, 0.2],
            end: 0.7,
            isIdr: { $0 == 0 }
        )
        XCTAssertEqual(bPlan.targetSampleIndices, [2, 3])
        XCTAssertEqual(bPlan.startSampleIndex, 0)
        XCTAssertEqual(bPlan.endSampleIndexExclusive, 4) // Includes P(0.3) at idx 1 and B(0.2) at idx 3; skips idx 4..6!

        // 4. Duplicate PTS: first decode image wins, matching MediaDecoder.frames
        let dupPts = [0.0, 0.4, 0.4, 0.9, 1.0]
        let dupPlan = try VideoDecodePlan.planMainVideo(
            ptsSeconds: dupPts,
            syncIndices: [0],
            cleanCutIndices: [0],
            targets: [0.0, 0.25, 0.5, 0.75, 0.99],
            end: 1.0,
            isIdr: { $0 == 0 }
        )
        XCTAssertEqual(dupPlan.targetSampleIndices, [0, 1, 1, 3, 3]) // Sample 1 wins over duplicate sample 2; sample 4 at end=1.0 excluded
        XCTAssertEqual(dupPlan.targetPresentationTimes, [0.0, 0.4, 0.4, 0.9, 0.9])
    }

    func testPlanMainVideoParallelClosedGopChunksAndSingleChunkFallbacks() throws {
        let total = 600
        let pts = (0..<total).map { Double($0) / 60.0 }
        let cuts = [0, 100, 200, 300, 400, 500]
        let targets = try VideoFrameSelection.targets(start: 0.0, end: 9.5, fps: 4)

        let plan3 = try VideoDecodePlan.planMainVideo(
            ptsSeconds: pts,
            syncIndices: cuts,
            cleanCutIndices: cuts,
            targets: targets,
            end: 9.5,
            maxChunks: 3,
            isIdr: { _ in true }
        )
        XCTAssertEqual(plan3.chunks.count, 3)
        XCTAssertEqual(plan3.chunks[0].startSampleIndex, 0)
        XCTAssertEqual(plan3.chunks[1].startSampleIndex, 200)
        XCTAssertEqual(plan3.chunks[2].startSampleIndex, 400)

        var coveredTargets = 0
        for (i, chunk) in plan3.chunks.enumerated() {
            XCTAssertEqual(chunk.chunkIndex, i)
            XCTAssertEqual(chunk.targetRange.lowerBound, coveredTargets)
            XCTAssertGreaterThan(chunk.targetRange.count, 0)
            coveredTargets = chunk.targetRange.upperBound
            for idx in chunk.materializedSampleIndices {
                XCTAssertGreaterThanOrEqual(idx, chunk.startSampleIndex)
                XCTAssertLessThan(idx, chunk.endSampleIndexExclusive)
            }
            if i > 0 {
                let prevLastPts = plan3.targetPresentationTimes[plan3.chunks[i - 1].targetRange.upperBound - 1]
                let curFirstPts = plan3.targetPresentationTimes[chunk.targetRange.lowerBound]
                XCTAssertLessThan(prevLastPts, curFirstPts, "Chunk boundary must not split equal PTS")
            }
        }
        XCTAssertEqual(coveredTargets, targets.count)

        // No verified IDR cuts -> falls back cleanly to 1 chunk
        let noIdr = try VideoDecodePlan.planMainVideo(
            ptsSeconds: pts,
            syncIndices: cuts,
            cleanCutIndices: cuts,
            targets: targets,
            end: 9.5,
            maxChunks: 3,
            isIdr: { _ in false }
        )
        XCTAssertEqual(noIdr.chunks.count, 1)

        // Short clip (< 240 packets) -> falls back to 1 chunk
        let shortPts = (0..<180).map { Double($0) / 30.0 }
        let shortTargets = try VideoFrameSelection.targets(start: 0.0, end: 5.5, fps: 4)
        let shortPlan = try VideoDecodePlan.planMainVideo(
            ptsSeconds: shortPts,
            syncIndices: [0, 60, 120],
            cleanCutIndices: [0, 60, 120],
            targets: shortTargets,
            end: 5.5,
            maxChunks: 3,
            isIdr: { _ in true }
        )
        XCTAssertEqual(shortPlan.chunks.count, 1)
    }

    // MARK: - VideoDecodePlan (Specialist Segments & Packet Action)

    func testPlanSpecialistSegmentsBFramesGapGroupingOpenGopAndTerminalFallback() throws {
        // 1. B-frame GOPs with gap > 5s splitting into 2 segments
        let pts: [Double] = [
            // GOP 0 (sync 0): 0.000 .. 0.367
            0.0, 0.1, 0.033333, 0.066667, 0.2, 0.133333, 0.166667,
            0.3, 0.233333, 0.266667, 0.366667, 0.333333,
            // GOP 1 (sync 12): 0.400 .. 0.700
            0.4, 0.5, 0.433333, 0.466667, 0.6, 0.533333, 0.566667,
            0.7, 0.633333, 0.666667,
            // GOP 2 (sync 22): 9.000 .. 9.800 (after a gap > 5s)
            9.0, 9.2, 9.4, 9.6, 9.8
        ]
        let syncs = [0, 12, 22]
        let targets = [0.466667, 0.533333, 9.95]

        let segments = try XCTUnwrap(VideoDecodePlan.planSpecialistSegments(
            ptsSeconds: pts,
            syncIndices: syncs,
            targets: targets,
            duration: 10.0,
            maxGapSeconds: 5.0
        ))
        XCTAssertEqual(segments.count, 2)

        // Segment 0: targets [0.466667, 0.533333] -> samples 15 and 17, seek at 12, tight end at 18
        XCTAssertEqual(segments[0].targetRange, 0..<2)
        XCTAssertEqual(segments[0].seekSyncIndex, 12)
        XCTAssertEqual(segments[0].endSampleIndexExclusive, 18)
        XCTAssertEqual(segments[0].materializedSampleIndices, [15, 17])
        XCTAssertEqual(segments[0].targetSampleIndices, [15, 17])

        // Segment 1: terminal target 9.95 beyond last frame 9.80 -> reuses terminal sample 26, seek at 22
        XCTAssertEqual(segments[1].targetRange, 2..<3)
        XCTAssertEqual(segments[1].seekSyncIndex, 22)
        XCTAssertEqual(segments[1].endSampleIndexExclusive, 27)
        XCTAssertEqual(segments[1].materializedSampleIndices, [26])
        XCTAssertEqual(segments[1].targetSampleIndices, [26])

        // 2. Open-GOP CRA leading frame (199.5ms before CRA 200ms) steps back to preceding sync 0
        let openGopPts = [0.0, 0.05, 0.10, 0.15, 0.20, 0.1995, 0.25, 0.30]
        let openSegs = try XCTUnwrap(VideoDecodePlan.planSpecialistSegments(
            ptsSeconds: openGopPts,
            syncIndices: [0, 4],
            targets: [0.20],
            duration: 5.0
        ))
        XCTAssertEqual(openSegs.count, 1)
        XCTAssertEqual(openSegs[0].targetSampleIndices, [5]) // 0.1995 + 0.001 >= 0.20
        XCTAssertEqual(openSegs[0].seekSyncIndex, 0)         // Stepped back before CRA 4 because 0.1995 < 0.20!
        XCTAssertEqual(openSegs[0].endSampleIndexExclusive, 6)

        // 3. Unsatisfiable middle segment fails closed (returns nil)
        let truncated = try VideoDecodePlan.planSpecialistSegments(
            ptsSeconds: [0.0, 0.1, 0.2],
            syncIndices: [0],
            targets: [50.0],
            duration: 100.0
        )
        XCTAssertNil(truncated)

        // 4. Invalid targets throw SpecialistFrameSelection.Failure.invalidTargets
        XCTAssertThrowsError(try VideoDecodePlan.planSpecialistSegments(
            ptsSeconds: pts, syncIndices: syncs, targets: [10.0], duration: 10.0
        ))
        XCTAssertThrowsError(try VideoDecodePlan.planSpecialistSegments(
            ptsSeconds: pts, syncIndices: syncs, targets: [1.0, 0.5], duration: 10.0
        ))
    }

    func testClassifyPacketActionNeverSkipsMaterializedOrSyncOrReferenceFrames() {
        XCTAssertEqual(
            VideoDecodePlan.classifyPacketAction(isMaterialized: true, isSync: false, isDisposableNonReference: true),
            .decodeAndOutput
        )
        XCTAssertEqual(
            VideoDecodePlan.classifyPacketAction(isMaterialized: true, isSync: true, isDisposableNonReference: false),
            .decodeAndOutput
        )
        XCTAssertEqual(
            VideoDecodePlan.classifyPacketAction(isMaterialized: false, isSync: true, isDisposableNonReference: true),
            .decodeOnlyReference
        )
        XCTAssertEqual(
            VideoDecodePlan.classifyPacketAction(isMaterialized: false, isSync: false, isDisposableNonReference: false),
            .decodeOnlyReference
        )
        XCTAssertEqual(
            VideoDecodePlan.classifyPacketAction(isMaterialized: false, isSync: false, isDisposableNonReference: true),
            .skipDisposableNonReference
        )
    }

    // MARK: - Helpers

    private func writeTempFile(name: String, data: Data) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mp4-test-\(UUID().uuidString)-\(name)")
        try data.write(to: url, options: .atomic)
        return url
    }

    private func hevcNalu(type: Int, layerId: Int, tidPlus1: Int, payload: [UInt8]) -> [UInt8] {
        var out: [UInt8] = [
            UInt8(((type & 0x3F) << 1) | ((layerId >> 5) & 0x01)),
            UInt8(((layerId & 0x1F) << 3) | (tidPlus1 & 0x07))
        ]
        out.append(contentsOf: payload)
        return out
    }

    private func lengthPrefixed(_ naluLengthSize: Int, _ nalus: [[UInt8]]) -> [UInt8] {
        var out: [UInt8] = []
        for nalu in nalus {
            let len = nalu.count
            for shift in stride(from: (naluLengthSize - 1) * 8, through: 0, by: -8) {
                out.append(UInt8((len >> shift) & 0xFF))
            }
            out.append(contentsOf: nalu)
        }
        return out
    }
}

/// Deterministic ISO-BMFF builder for unit-testing MP4 edge cases in memory.
private struct SyntheticMp4Builder {
    var movieTimescale: UInt32 = 1_000
    var trackTimescale: UInt32 = 10_000
    var handler: String = "vide"
    var codecFourCC: String = "avc1"
    var naluLengthSize: Int = 4
    var stsdEntryCount: UInt32 = 1
    var samples: [[UInt8]] = []
    var sttsCounts: [UInt32] = []
    var sttsDeltas: [UInt32] = []
    var omitStts = false
    var cttsVersion: Int = -1
    var cttsCounts: [UInt32] = []
    var cttsOffsets: [Int32] = []
    var elstVersion: Int = -1
    var elstDurations: [UInt64] = []
    var elstMediaTimes: [Int64] = []
    var elstRates: [Int32] = []
    var stssEntries: [UInt32]?
    var useCo64 = false
    var stz2FieldSize = 0
    var useLargeSizeMoov = false
    var moovBeforeMdat = false
    var addMvex = false
    var addTopLevelMoof = false
    var addSinf = false
    var addIgnoredMetaTrack = false
    var forceAvcConfig = false

    func build() -> Data {
        var ftypPayload = Data("isom".utf8)
        ftypPayload.append(Data(count: 4))
        ftypPayload.append(Data("isom".utf8))
        let ftyp = makeBox("ftyp", payload: ftypPayload)

        var mdatPayload = Data()
        for sample in samples { mdatPayload.append(contentsOf: sample) }
        let mdat = makeBox("mdat", payload: mdatPayload)

        var file = Data()
        file.append(ftyp)

        if moovBeforeMdat {
            // Two-pass to compute exact mdat payload offset after moov.
            let dummyMoovPayload = buildMoovPayload(chunkOffset: 0)
            let dummyMoov = useLargeSizeMoov
                ? makeLargeBox("moov", payload: dummyMoovPayload)
                : makeBox("moov", payload: dummyMoovPayload)
            let chunkOffset = UInt64(ftyp.count + dummyMoov.count + 8)
            let realMoovPayload = buildMoovPayload(chunkOffset: chunkOffset)
            let realMoov = useLargeSizeMoov
                ? makeLargeBox("moov", payload: realMoovPayload)
                : makeBox("moov", payload: realMoovPayload)
            file.append(realMoov)
            file.append(mdat)
        } else {
            let chunkOffset = UInt64(ftyp.count + 8)
            file.append(mdat)
            let moovPayload = buildMoovPayload(chunkOffset: chunkOffset)
            let moov = useLargeSizeMoov
                ? makeLargeBox("moov", payload: moovPayload)
                : makeBox("moov", payload: moovPayload)
            file.append(moov)
        }

        if addTopLevelMoof {
            file.append(makeBox("moof", payload: Data(count: 8)))
        }
        return file
    }

    private func buildMoovPayload(chunkOffset: UInt64) -> Data {
        var out = Data()
        out.append(buildMvhd())
        if addIgnoredMetaTrack {
            out.append(buildIgnoredMetaTrack())
        }
        out.append(buildTrak(chunkOffset: chunkOffset))
        if addMvex {
            out.append(makeBox("mvex", payload: makeBox("trex", payload: Data(count: 24))))
        }
        return out
    }

    private func buildMvhd() -> Data {
        var b = Data()
        b.appendBE(UInt32(0)) // ver/flags
        b.appendBE(UInt32(0)); b.appendBE(UInt32(0)) // create/mod
        b.appendBE(movieTimescale)
        b.appendBE(movieTimescale)
        b.append(Data(count: 76))
        return makeBox("mvhd", payload: b)
    }

    private func buildIgnoredMetaTrack() -> Data {
        let tkhd = makeBox("tkhd", payload: Data(count: 84))
        var mdia = Data()
        mdia.append(buildMdhd(timescale: 1_000, duration: 0))
        mdia.append(buildHdlr("meta"))
        var trak = Data()
        trak.append(tkhd)
        trak.append(makeBox("mdia", payload: mdia))
        return makeBox("trak", payload: trak)
    }

    private func buildTrak(chunkOffset: UInt64) -> Data {
        var trak = Data()
        trak.append(makeBox("tkhd", payload: Data(count: 84)))
        if elstVersion >= 0 {
            trak.append(makeBox("edts", payload: buildElst()))
        }
        var stbl = Data()
        stbl.append(buildStsd())
        if !omitStts { stbl.append(buildStts()) }
        if cttsVersion >= 0 { stbl.append(buildCtts()) }
        stbl.append(buildStsc())
        stbl.append(buildStszOrStz2())
        stbl.append(buildStcoOrCo64(chunkOffset: chunkOffset))
        if let stssEntries { stbl.append(buildStss(entries: stssEntries)) }

        let minf = makeBox("minf", payload: makeBox("stbl", payload: stbl))
        var mdia = Data()
        mdia.append(buildMdhd(timescale: trackTimescale, duration: trackTimescale))
        mdia.append(buildHdlr(handler))
        mdia.append(minf)
        trak.append(makeBox("mdia", payload: mdia))
        return makeBox("trak", payload: trak)
    }

    private func buildMdhd(timescale: UInt32, duration: UInt32) -> Data {
        var b = Data()
        b.appendBE(UInt32(0))
        b.appendBE(UInt32(0)); b.appendBE(UInt32(0))
        b.appendBE(timescale)
        b.appendBE(duration)
        b.appendBE(UInt32(0))
        return makeBox("mdhd", payload: b)
    }

    private func buildHdlr(_ code: String) -> Data {
        var b = Data()
        b.appendBE(UInt32(0)); b.appendBE(UInt32(0))
        b.append(Data(code.utf8))
        b.append(Data(count: 12))
        return makeBox("hdlr", payload: b)
    }

    private func buildElst() -> Data {
        var b = Data()
        b.appendBE(UInt32(elstVersion) << 24)
        b.appendBE(UInt32(elstDurations.count))
        for i in 0..<elstDurations.count {
            if elstVersion == 0 {
                b.appendBE(UInt32(elstDurations[i]))
                b.appendBE(UInt32(bitPattern: Int32(elstMediaTimes[i])))
            } else {
                b.appendBE(elstDurations[i])
                b.appendBE(UInt64(bitPattern: elstMediaTimes[i]))
            }
            b.appendBE(UInt32(bitPattern: elstRates[i]))
        }
        return makeBox("elst", payload: b)
    }

    private func buildStsd() -> Data {
        var entryPayload = Data()
        if handler == "vide" {
            entryPayload.append(Data(count: 78))
            if forceAvcConfig || codecFourCC.hasPrefix("avc") {
                var avcc = [UInt8](repeating: 0, count: 7)
                avcc[0] = 1
                avcc[4] = UInt8(0xFC | ((naluLengthSize - 1) & 0x03))
                entryPayload.append(makeBox("avcC", payload: Data(avcc)))
            } else if codecFourCC.hasPrefix("hvc") || codecFourCC.hasPrefix("hev") || codecFourCC.hasPrefix("dv") {
                var hvcc = [UInt8](repeating: 0, count: 23)
                hvcc[0] = 1
                hvcc[21] = UInt8(0xFC | ((naluLengthSize - 1) & 0x03))
                entryPayload.append(makeBox("hvcC", payload: Data(hvcc)))
            }
        } else {
            entryPayload.append(Data(count: 28))
        }
        if addSinf {
            entryPayload.append(makeBox("sinf", payload: Data(count: 8)))
        }
        let entry = makeBox(codecFourCC, payload: entryPayload)
        var stsd = Data()
        stsd.appendBE(UInt32(0))
        stsd.appendBE(stsdEntryCount)
        for _ in 0..<stsdEntryCount {
            stsd.append(entry)
        }
        return makeBox("stsd", payload: stsd)
    }

    private func buildStts() -> Data {
        var b = Data()
        b.appendBE(UInt32(0))
        b.appendBE(UInt32(sttsCounts.count))
        for i in 0..<sttsCounts.count {
            b.appendBE(sttsCounts[i])
            b.appendBE(sttsDeltas[i])
        }
        return makeBox("stts", payload: b)
    }

    private func buildCtts() -> Data {
        var b = Data()
        b.appendBE(UInt32(cttsVersion) << 24)
        b.appendBE(UInt32(cttsCounts.count))
        for i in 0..<cttsCounts.count {
            b.appendBE(cttsCounts[i])
            b.appendBE(UInt32(bitPattern: cttsOffsets[i]))
        }
        return makeBox("ctts", payload: b)
    }

    private func buildStsc() -> Data {
        var b = Data()
        b.appendBE(UInt32(0))
        b.appendBE(UInt32(1))
        b.appendBE(UInt32(1))
        b.appendBE(UInt32(max(1, samples.count)))
        b.appendBE(UInt32(1))
        return makeBox("stsc", payload: b)
    }

    private func buildStszOrStz2() -> Data {
        var b = Data()
        if stz2FieldSize > 0 {
            b.appendBE(UInt32(0))
            b.appendBE(UInt32(stz2FieldSize))
            b.appendBE(UInt32(samples.count))
            if stz2FieldSize == 16 {
                for s in samples { b.appendBE(UInt16(s.count)) }
            } else if stz2FieldSize == 8 {
                for s in samples { b.append(UInt8(s.count)) }
            } else if stz2FieldSize == 4 {
                var i = 0
                while i < samples.count {
                    let hi = UInt8(samples[i].count & 0x0F)
                    let lo = (i + 1 < samples.count) ? UInt8(samples[i + 1].count & 0x0F) : 0
                    b.append((hi << 4) | lo)
                    i += 2
                }
            }
            return makeBox("stz2", payload: b)
        }
        b.appendBE(UInt32(0))
        b.appendBE(UInt32(0))
        b.appendBE(UInt32(samples.count))
        for s in samples { b.appendBE(UInt32(s.count)) }
        return makeBox("stsz", payload: b)
    }

    private func buildStcoOrCo64(chunkOffset: UInt64) -> Data {
        var b = Data()
        b.appendBE(UInt32(0))
        b.appendBE(UInt32(1))
        if useCo64 {
            b.appendBE(chunkOffset)
            return makeBox("co64", payload: b)
        }
        b.appendBE(UInt32(chunkOffset))
        return makeBox("stco", payload: b)
    }

    private func buildStss(entries: [UInt32]) -> Data {
        var b = Data()
        b.appendBE(UInt32(0))
        b.appendBE(UInt32(entries.count))
        for e in entries { b.appendBE(e) }
        return makeBox("stss", payload: b)
    }

    private func makeBox(_ type: String, payload: Data) -> Data {
        var out = Data(capacity: 8 + payload.count)
        out.appendBE(UInt32(8 + payload.count))
        out.append(Data(type.utf8))
        out.append(payload)
        return out
    }

    private func makeLargeBox(_ type: String, payload: Data) -> Data {
        var out = Data(capacity: 16 + payload.count)
        out.appendBE(UInt32(1))
        out.append(Data(type.utf8))
        out.appendBE(UInt64(16 + payload.count))
        out.append(payload)
        return out
    }
}

private extension Data {
    mutating func appendBE(_ value: UInt16) {
        var v = value.bigEndian
        Swift.withUnsafeBytes(of: &v) { append(contentsOf: $0) }
    }

    mutating func appendBE(_ value: UInt32) {
        var v = value.bigEndian
        Swift.withUnsafeBytes(of: &v) { append(contentsOf: $0) }
    }

    mutating func appendBE(_ value: UInt64) {
        var v = value.bigEndian
        Swift.withUnsafeBytes(of: &v) { append(contentsOf: $0) }
    }
}
