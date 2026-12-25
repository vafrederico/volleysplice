import Foundation
@preconcurrency import AVFoundation
import XCTest
@testable import VolleySplice

final class SourceVideoAccessTests: XCTestCase {
    func testRecordingStartsSeedEditableEventsAndSplitOnlyExplicitBoundaries() throws {
        let sections: [RecordingTimeline.Section] = [.init(startMs: 10000, kind: .set), .init(startMs: 15000, kind: .match)]
        let raw = [Interval(start: 4, end: 11, confidence: 1), Interval(start: 17, end: 19, confidence: 1)]
        XCTAssertEqual(RecordingTimeline.split(raw, at: []), raw)
        let ranges = RecordingTimeline.split(raw, at: sections)
        XCTAssertEqual(ranges.map(\.start), [4, 10, 17])
        let cuts = ranges.enumerated().map { i, r in
            EditableCut(id: "r\(i)", coreStartMs: Int64(r.start * 1000), coreEndMs: Int64(r.end * 1000))
        }
        let tracking = RecordingTimeline.seed(ScoreTracking(), sections: sections, cuts: cuts, window: TimeRange(startMs: 0, endMs: 20000))
        XCTAssertEqual(tracking.scoreChanges.map(\.rallyId), ["r1", "r2"])
        XCTAssertEqual(tracking.scoreChanges.map(\.timestampMs), [10000, 17000])
        XCTAssertEqual(tracking.context(at: 12000).set, 2)
        XCTAssertEqual(tracking.context(at: 12000).nearTeam, 2)
        XCTAssertEqual(tracking.scoreChanges.first?.winner, 0)
        XCTAssertEqual(tracking.context(at: 18000).set, 1)
        XCTAssertEqual(tracking.context(at: 18000).nearTeam, 1)
        XCTAssertEqual(try ScoreTracking.fromJSON(tracking.jsonValue(), durationMs: 20000), tracking)
        let cropped = RecordingTimeline.seed(ScoreTracking(), sections: sections, cuts: cuts, window: TimeRange(startMs: 10000, endMs: 15000))
        XCTAssertTrue(cropped.scoreChanges.isEmpty)
    }

    func testJoinedSourceHasCombinedDurationAndReopens() async throws {
        let (root, documents, _) = try folders()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = try XCTUnwrap(Bundle.main.url(forResource: "overlay-fixture", withExtension: "mp4"))
        let original = try await MediaDecoder.describe(url)
        let library = SourceVideoLibrary(folder: root.appendingPathComponent("Links"), documents: documents)
        let timeline = try await RecordingTimeline.create([SourceVideoAccess(url), SourceVideoAccess(url)], library: library)
        let output = timeline.url
        XCTAssertEqual(output.pathExtension, "vclist")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: documents.path), [])
        let joined = try await timeline.describe()
        XCTAssertEqual(joined.duration, original.duration * 2, accuracy: 0.1)
        XCTAssertEqual(joined.audio, original.audio)
        let fingerprint = try await SourceVideoLibrary.inspect(SourceVideoAccess(output))
        await library.remember(timeline, fingerprint: fingerprint)
        let reopened = SourceVideoLibrary(folder: root.appendingPathComponent("Links"), documents: documents)
        let access = try await reopened.resolve(name: timeline.filename, fingerprint: fingerprint)
        XCTAssertEqual(access.clips.count, 2)
        XCTAssertEqual(access.url, output)
    }

    func testJoinNormalizesDifferentOrientations() async throws {
        let (root, documents, _) = try folders()
        defer { try? FileManager.default.removeItem(at: root) }
        let clips = try ["overlay-fixture", "overlay-fixture-90"].map {
            SourceVideoAccess(try XCTUnwrap(Bundle.main.url(forResource: $0, withExtension: "mp4")))
        }
        let library = SourceVideoLibrary(folder: root.appendingPathComponent("Links"), documents: documents)
        let timeline = try await RecordingTimeline.create(clips, library: library, starts: [nil, .set])
        XCTAssertEqual(try RecordingTimeline.sections(timeline.url).first?.kind, .set)
        let joined = try await timeline.describe()
        XCTAssertEqual(joined.duration, 2, accuracy: 0.1)
        XCTAssertEqual(joined.width, 320)
        XCTAssertEqual(joined.height, 240)
        XCTAssertEqual(joined.rotation, 0)
        let editor = try await EditorTimeline.read(asset: XCTUnwrap(timeline.composition), name: timeline.filename, clips: timeline.clips)
        XCTAssertEqual(editor.sources.map(\.name), clips.map(\.filename))
        XCTAssertEqual(editor.sources.map(\.width), [320, 240])
        let range = [FinalCutInterval(startMs: 500, endMs: 1500)]
        let fcp = try editor.render(.fcpxml, intervals: range)
        XCTAssertTrue(fcp.contains("ref=\"r4\" name=\"overlay-fixture-90.mp4\""))
        XCTAssertFalse(fcp.contains(".vclist"))
        let xml = try editor.render(.xml, intervals: range)
        XCTAssertTrue(xml.contains("<file id=\"file-2\"><name>overlay-fixture-90.mp4</name>"))
        let manifest = try XCTUnwrap(RecordingTimeline.manifest(timeline.url))
        try ProjectArchive.validateRecordings(manifest, duration: joined.duration)
        let entries = try XCTUnwrap(manifest.array)
        let fresh = SourceVideoLibrary(folder: root.appendingPathComponent("NewLinks"), documents: documents)
        let restored = try await RecordingTimeline.relink(Array(clips.reversed()), recordings: entries, library: fresh)
        XCTAssertEqual(restored.clips.map(\.url), clips.map(\.url))
        XCTAssertEqual(restored.starts, [nil, .set])
        for wrong in [[clips[0]], [clips[0], clips[0]]] {
            do {
                _ = try await RecordingTimeline.relink(wrong, recordings: entries, library: fresh)
                XCTFail("A missing or substituted video must not be linked")
            } catch is ProjectError {}
        }
    }

    @MainActor func testProjectImportRelinksRenamedVideosAndReopensWithEdits() async throws {
        let (root, documents, external) = try folders()
        defer { try? FileManager.default.removeItem(at: root) }
        let support = root.appendingPathComponent("support")
        let clips = try ["overlay-fixture", "overlay-fixture-90", "overlay-fixture-180"].map {
            SourceVideoAccess(try XCTUnwrap(Bundle.main.url(forResource: $0, withExtension: "mp4")))
        }
        let original = try await RecordingTimeline.create(clips, library:
            SourceVideoLibrary(folder: root.appendingPathComponent("OriginalLinks"), documents: documents),
            starts: [nil, .set, .match])
        // A single local file matching the top-level name must not bypass the recording list.
        try FileManager.default.copyItem(at: clips[0].url, to: documents.appendingPathComponent("match.mp4"))
        var source = ProjectArchive.source(projectId: "fixture", name: "match.mp4", sizeBytes: 0, lastModifiedMs: 0,
            duration: try await original.describe().duration, width: 320, height: 240)
        source["recordings"] = try RecordingTimeline.manifest(original.url)
        var draft = EditorDraft(sourceRevision: "fixture", cuts: [
            .init(id: "R001", coreStartMs: 250, coreEndMs: 750),
            .init(id: "R002", coreStartMs: 1100, coreEndMs: 1500),
            .init(id: "R003", coreStartMs: 2200, coreEndMs: 2500)
        ])
        draft.reviewedCutIds = ["R001"]
        var tracking = RecordingTimeline.seed(ScoreTracking(team1Name: "Cedar", team2Name: "Harbor",
            removedModelMarkerIds: ["serve-R001"]), sections: try RecordingTimeline.sections(original.url),
            cuts: draft.cuts, window: TimeRange(startMs: 0, endMs: 3000))
        tracking.scoreChanges[0].winner = 1
        tracking.scoreChanges[1].team1Name = "Pine"
        tracking.scoreChanges[1].team2Name = "Tide"
        var style = BoardStyle()
        style.rows = 2; style.size = 135; style.showSets = false; style.colors[0] = "#16324F"
        tracking.scoreChanges[1].style = style
        var correction = ScoreChange(id: "fix", at: 250, kind: .correction, rallyId: "R001")
        correction.team1Score = 8; correction.team2Score = 6
        tracking = tracking.replacing(correction)
        draft.scoreTracking = try tracking.jsonValue()
        draft.fadeScoreOverlay = true
        let bundle = try ProjectArchive.create(source: source, initialInference: ProjectArchive.initialInference(ranges: draft.cuts),
                                               draft: draft, analysis: nil)
        let archive = external.appendingPathComponent("match.model-feedback.json")
        try JSONEncoder().encode(bundle).write(to: archive)
        let model = WorkspaceModel(documents: documents, support: support)
        func settle(_ workspace: WorkspaceModel) async throws {
            for _ in 0..<500 where workspace.busy { try await Task.sleep(for: .milliseconds(20)) }
            XCTAssertFalse(workspace.busy)
            XCTAssertNil(workspace.error)
        }
        model.openProject(archive)
        try await settle(model)
        XCTAssertEqual(model.reconnectRecordings?.count, 3)
        XCTAssertEqual(model.reconnectFileNames, clips.map(\.filename))
        model.reconnectSource([clips[0]])
        for _ in 0..<500 where model.busy { try await Task.sleep(for: .milliseconds(20)) }
        let message = try XCTUnwrap(model.error)
        for clip in clips { XCTAssertTrue(message.contains(clip.filename)) }
        XCTAssertNil(model.project)
        model.error = nil
        model.reconnectSource(Array(clips.reversed()))
        try await settle(model)
        let saved = try XCTUnwrap(model.project)
        let renamed = external.appendingPathComponent("renamed.mp4")
        try FileManager.default.copyItem(at: clips[0].url, to: renamed)
        model.beginReconnect()
        model.reconnectSource([clips[1], SourceVideoAccess(renamed), clips[2]])
        try await settle(model)
        let fresh = WorkspaceModel(documents: documents, support: support)
        fresh.openProject(model.projectURL(saved))
        try await settle(fresh)
        XCTAssertEqual(fresh.sourceAccess?.clips.map(\.filename), [renamed.lastPathComponent, clips[1].filename, clips[2].filename])
        XCTAssertEqual(fresh.sourceAccess?.starts, [nil, .set, .match])
        let reopened = try XCTUnwrap(fresh.project)
        XCTAssertEqual(reopened.draft.reviewedCutIds, draft.reviewedCutIds)
        XCTAssertEqual(try ScoreTracking.fromJSON(reopened.draft.scoreTracking, durationMs: reopened.durationMs), tracking)
        fresh.exportProject()
        try await settle(fresh)
        let exported = try XCTUnwrap(fresh.shareItems.first)
        let restored = try ProjectArchive.importData(Data(contentsOf: exported))
        XCTAssertEqual(restored.feedback?["source"]?["recordings"], source["recordings"])
        XCTAssertEqual(restored.draft.scoreTracking, draft.scoreTracking)
        XCTAssertEqual(restored.draft.fadeScoreOverlay, true)
    }

    @MainActor func testPortableRecordingExchangeWhenProvided() async throws {
        guard let folder = ProcessInfo.processInfo.environment["VOLLEYSPLICE_RECORDING_EXCHANGE"] else {
            throw XCTSkip("Supply a portable project and its original and location-masked recordings")
        }
        let input = URL(fileURLWithPath: folder)
        func settle(_ model: WorkspaceModel) async throws {
            for _ in 0..<500 where model.busy { try await Task.sleep(for: .milliseconds(20)) }
            XCTAssertFalse(model.busy)
            XCTAssertNil(model.error)
        }
        var pairs = [("original", "original"), ("portable", "original"), ("portable", "masked"), ("android", "original")]
        if FileManager.default.fileExists(atPath: input.appendingPathComponent("taildrop.json").path) {
            pairs.append(("taildrop", "original"))
        }
        for (backup, media) in pairs {
            let (root, documents, _) = try folders()
            defer { try? FileManager.default.removeItem(at: root) }
            let support = root.appendingPathComponent("support")
            let url = input.appendingPathComponent(backup + ".json")
            let expected = try ProjectArchive.importData(Data(contentsOf: url))
            let list = try XCTUnwrap(expected.feedback?["source"]?["recordings"]?.array)
            let clips = list.indices.map { SourceVideoAccess(input.appendingPathComponent("\(media)-\($0).mp4")) }
            let model = WorkspaceModel(documents: documents, support: support)
            model.openProject(url)
            try await settle(model)
            XCTAssertEqual(model.reconnectRecordings, list)
            XCTAssertEqual(model.reconnectFileNames, list.compactMap { $0["name"]?.string })
            model.reconnectSource(Array(clips.reversed()))
            try await settle(model)
            let saved = try XCTUnwrap(model.project)
            let fresh = WorkspaceModel(documents: documents, support: support)
            fresh.openProject(model.projectURL(saved))
            try await settle(fresh)
            XCTAssertEqual(fresh.sourceAccess?.clips.map(\.filename), clips.map(\.filename))
            XCTAssertNil(fresh.reconnectRecordings)
            fresh.exportProject()
            try await settle(fresh)
            let output = try Data(contentsOf: XCTUnwrap(fresh.shareItems.first))
            let result = try ProjectArchive.importData(output)
            XCTAssertEqual(result.feedback?["source"]?["recordings"]?.array, list)
            XCTAssertEqual(result.draft.cuts, expected.draft.cuts)
            XCTAssertEqual(result.draft.reviewedCutIds, expected.draft.reviewedCutIds)
            XCTAssertEqual(result.draft.scoreTracking, expected.draft.scoreTracking)
            try output.write(to: input.appendingPathComponent("reexport-\(backup)-\(media).json"))
        }
    }

    private func folders() throws -> (URL, URL, URL) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("source-link-test-" + UUID().uuidString)
        let documents = root.appendingPathComponent("Documents"), external = root.appendingPathComponent("Provider")
        try FileManager.default.createDirectory(at: documents, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: external, withIntermediateDirectories: true)
        return (root, documents, external)
    }
    func testSelectionAndRelaunchReadOriginalWithoutCopyingVideo() async throws {
        let (root, documents, external) = try folders(); defer { try? FileManager.default.removeItem(at: root) }
        let source = external.appendingPathComponent("match.mp4"), bytes = Data(repeating: 73, count: 100_000)
        try bytes.write(to: source)
        let links = root.appendingPathComponent("Links"), access = SourceVideoAccess(source)
        let fingerprint = try SourceVideoLibrary.fingerprint(access)
        let library = SourceVideoLibrary(folder: links, documents: documents)
        await library.remember(access, fingerprint: fingerprint)
        let relaunched = SourceVideoLibrary(folder: links, documents: documents)
        let restored = try await relaunched.resolve(name: "match.mp4", fingerprint: fingerprint)
        XCTAssertEqual(restored.url.resolvingSymlinksInPath(), source.resolvingSymlinksInPath())
        let read = try await CoordinatedSourceRead.perform(restored) { try Data(contentsOf: $0) }
        XCTAssertEqual(read, bytes)
        XCTAssertTrue(try FileManager.default.contentsOfDirectory(atPath: documents.path).isEmpty)
        XCTAssertEqual(try Data(contentsOf: source), bytes)
    }
    func testMissingSourceRequiresRelinkAndSameNamedDifferentFileIsRejected() async throws {
        let (root, documents, external) = try folders(); defer { try? FileManager.default.removeItem(at: root) }
        let source = external.appendingPathComponent("match.mp4"), bytes = Data("original match".utf8)
        try bytes.write(to: source)
        let links = root.appendingPathComponent("Links"), access = SourceVideoAccess(source)
        let fingerprint = try SourceVideoLibrary.fingerprint(access)
        let library = SourceVideoLibrary(folder: links, documents: documents)
        await library.remember(access, fingerprint: fingerprint)
        try FileManager.default.removeItem(at: source)
        let collision = documents.appendingPathComponent("match.mp4")
        try Data("different recording".utf8).write(to: collision)
        let relaunched = SourceVideoLibrary(folder: links, documents: documents)
        do { _ = try await relaunched.resolve(name: "match.mp4", fingerprint: fingerprint); XCTFail("Must ask for re-link") }
        catch { XCTAssertTrue(error is SourceVideoUnavailable) }
        let renamed = external.appendingPathComponent("relocated.mp4")
        try bytes.write(to: renamed)
        await relaunched.remember(SourceVideoAccess(renamed), fingerprint: fingerprint)
        let restored = try await relaunched.resolve(name: "match.mp4", fingerprint: fingerprint)
        XCTAssertEqual(restored.url, renamed)
        XCTAssertEqual(try Data(contentsOf: collision), Data("different recording".utf8))
    }
    func testPhotosRelaunchRefetchesIdentifierWithoutPersistingPrivateURLOrCopying() async throws {
        let (root, documents, external) = try folders(); defer { try? FileManager.default.removeItem(at: root) }
        let original = external.appendingPathComponent("private-original.mov")
        let relocated = external.appendingPathComponent("private-relocated.mov")
        let bytes = Data("same original recording".utf8)
        try bytes.write(to: original)
        let selection = PhotoVideoSelection(assetIdentifier: "photos-local-id", asset: AVURLAsset(url: original), filename: "game.mov")
        let access = SourceVideoAccess(photo: selection)
        let fingerprint = try await SourceVideoLibrary.inspect(access)
        let links = root.appendingPathComponent("Links")
        let library = SourceVideoLibrary(folder: links, documents: documents)
        await library.remember(access, fingerprint: fingerprint)
        let linkURL = try XCTUnwrap(FileManager.default.contentsOfDirectory(at: links, includingPropertiesForKeys: nil).first)
        let data = try Data(contentsOf: linkURL)
        let link = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(Set(link.keys), ["fingerprint", "photoIdentifier"])
        XCTAssertEqual(link["photoIdentifier"] as? String, selection.assetIdentifier)
        XCTAssertFalse(String(decoding: data, as: UTF8.self).contains(original.path))
        try FileManager.default.moveItem(at: original, to: relocated)
        let relaunched = SourceVideoLibrary(folder: links, documents: documents, resolvePhoto: { identifier in
            XCTAssertEqual(identifier, "photos-local-id")
            return PhotoVideoSelection(assetIdentifier: identifier, asset: AVURLAsset(url: relocated), filename: "game.mov")
        })
        let restored = try await relaunched.resolve(name: "game.mov", fingerprint: fingerprint)
        XCTAssertEqual(restored.url, relocated)
        XCTAssertEqual(restored.filename, "game.mov")
        XCTAssertNotNil(restored.photo)
        XCTAssertEqual(try Data(contentsOf: restored.url), bytes)
        XCTAssertTrue(try FileManager.default.contentsOfDirectory(atPath: documents.path).isEmpty)
    }
    func testUnavailablePhotosCanRelinkThroughFilesAndChangedContentIsRejected() async throws {
        let (root, documents, external) = try folders(); defer { try? FileManager.default.removeItem(at: root) }
        let source = external.appendingPathComponent("game.mov")
        let bytes = Data("original recording".utf8); try bytes.write(to: source)
        let access = SourceVideoAccess(photo: .init(assetIdentifier: "photos-id", asset: AVURLAsset(url: source), filename: "game.mov"))
        let fingerprint = try await SourceVideoLibrary.inspect(access)
        let links = root.appendingPathComponent("Links")
        let library = SourceVideoLibrary(folder: links, documents: documents)
        await library.remember(access, fingerprint: fingerprint)
        let denied = SourceVideoLibrary(folder: links, documents: documents, resolvePhoto: { _ in throw PhotoKitVideoSource.Failure.unavailable })
        do { _ = try await denied.resolve(name: "game.mov", fingerprint: fingerprint); XCTFail("Must request re-link") }
        catch PhotoKitVideoSource.Failure.unavailable {}
        let changed = SourceVideoLibrary(folder: links, documents: documents, resolvePhoto: { _ in access.photo! })
        try Data("different recording".utf8).write(to: source)
        do { _ = try await changed.resolve(name: "game.mov", fingerprint: fingerprint); XCTFail("Different content must not open") }
        catch { XCTAssertTrue(error is SourceVideoUnavailable) }
        try bytes.write(to: source)
        await denied.remember(SourceVideoAccess(source), fingerprint: fingerprint)
        let restored = try await denied.resolve(name: "game.mov", fingerprint: fingerprint)
        XCTAssertNil(restored.photo)
        XCTAssertEqual(restored.url, source)
        XCTAssertTrue(try FileManager.default.contentsOfDirectory(atPath: documents.path).isEmpty)
    }
    func testSameBasenameSourcesHaveIndependentBookmarksAndLegacyOwnedFilesStillOpen() async throws {
        let (root, documents, external) = try folders(); defer { try? FileManager.default.removeItem(at: root) }
        let owned = documents.appendingPathComponent("match.mp4"), linked = external.appendingPathComponent("match.mp4")
        try Data("owned".utf8).write(to: owned); try Data("external".utf8).write(to: linked)
        let library = SourceVideoLibrary(folder: root.appendingPathComponent("Links"), documents: documents)
        let ownedID = try SourceVideoLibrary.fingerprint(SourceVideoAccess(owned))
        let linkedID = try SourceVideoLibrary.fingerprint(SourceVideoAccess(linked))
        await library.remember(SourceVideoAccess(linked), fingerprint: linkedID)
        let first = try await library.resolve(name: "match.mp4", fingerprint: ownedID)
        let second = try await library.resolve(name: "match.mp4", fingerprint: linkedID)
        XCTAssertEqual(first.url, owned); XCTAssertEqual(second.url, linked)
    }
    func testCancellationDrainsCoordinatedReaderBeforeReturning() async throws {
        let (root, _, external) = try folders(); defer { try? FileManager.default.removeItem(at: root) }
        let source = external.appendingPathComponent("match.mp4"); try Data("source".utf8).write(to: source)
        let entered = expectation(description: "Reading original"), drained = expectation(description: "Reader drained")
        let task = Task {
            try await CoordinatedSourceRead.perform(SourceVideoAccess(source)) { _ in
                entered.fulfill()
                defer { drained.fulfill() }
                try await Task.sleep(for: .seconds(60))
            }
        }
        await fulfillment(of: [entered], timeout: 5); task.cancel()
        do { try await task.value; XCTFail("Expected cancellation") } catch { XCTAssertTrue(error is CancellationError) }
        await fulfillment(of: [drained], timeout: 1)
        XCTAssertEqual(try Data(contentsOf: source), Data("source".utf8))
    }

    func testPreCancelledResolutionPropagatesCancellationInsteadOfAskingToRelink() async throws {
        let (root, documents, external) = try folders(); defer { try? FileManager.default.removeItem(at: root) }
        let source = external.appendingPathComponent("match.mp4")
        try Data("source".utf8).write(to: source)
        let access = SourceVideoAccess(source)
        let fingerprint = try await SourceVideoLibrary.inspect(access)
        let library = SourceVideoLibrary(folder: root.appendingPathComponent("Links"), documents: documents)
        await library.remember(access, fingerprint: fingerprint)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await library.resolve(name: source.lastPathComponent, fingerprint: fingerprint)
        }
        do { _ = try await task.value; XCTFail("Expected cancellation") }
        catch { XCTAssertTrue(error is CancellationError, String(describing: error)) }
    }

    func testInspectionCancellationDoesNotWaitForConflictingWriter() async throws {
        let (root, _, external) = try folders(); defer { try? FileManager.default.removeItem(at: root) }
        let source = external.appendingPathComponent("match.mp4")
        try Data("source".utf8).write(to: source)
        let entered = expectation(description: "Conflicting writer holds source")
        let released = expectation(description: "Conflicting writer released source")
        let releaseWriter = DispatchSemaphore(value: 0)
        defer { releaseWriter.signal() }
        DispatchQueue.global(qos: .userInitiated).async {
            var error: NSError?
            NSFileCoordinator().coordinate(writingItemAt: source, options: .forReplacing, error: &error) { _ in
                entered.fulfill()
                releaseWriter.wait()
            }
            released.fulfill()
        }
        await fulfillment(of: [entered], timeout: 5)
        let finished = expectation(description: "Inspection cancels before writer releases")
        let task = Task {
            defer { finished.fulfill() }
            return try await SourceVideoLibrary.inspect(SourceVideoAccess(source))
        }
        // Let the read request contend with the known-held writer; cancellation
        // must reach NSFileCoordinator, before the reader accessor can begin.
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()
        await fulfillment(of: [finished], timeout: 3)
        releaseWriter.signal()
        do { _ = try await task.value; XCTFail("Expected cancellation") }
        catch { XCTAssertTrue(error is CancellationError, String(describing: error)) }
        await fulfillment(of: [released], timeout: 3)
    }

    func testCombinedExportCanReadSourceAndWriteItsParentFolder() async throws {
        let (root, _, external) = try folders(); defer { try? FileManager.default.removeItem(at: root) }
        let source = external.appendingPathComponent("match.mp4"), bytes = Data("original recording".utf8)
        try bytes.write(to: source)
        let bookmark = try external.bookmarkData(options: .minimalBookmark, includingResourceValuesForKeys: nil, relativeTo: nil)
        let finished = expectation(description: "Combined same-folder coordination completes")
        let task = Task {
            defer { finished.fulfill() }
            return try await CoordinatedVideoExport.inFolder(bookmark: bookmark, reading: SourceVideoAccess(source)) { recording, folder in
                let read = try Data(contentsOf: recording)
                return try await CoordinatedVideoExport.updateFolder(folder, reading: recording) { destination in
                    let output = destination.appendingPathComponent("export.mp4")
                    try read.write(to: output)
                    return output
                }
            }
        }
        await fulfillment(of: [finished], timeout: 5)
        task.cancel()
        let output = try await task.value
        XCTAssertEqual(try Data(contentsOf: output), bytes)
        XCTAssertEqual(try Data(contentsOf: source), bytes)
        XCTAssertNotEqual(output, source)
    }

    func testCombinedExportCancellationDrainsAccessor() async throws {
        let (root, _, external) = try folders(); defer { try? FileManager.default.removeItem(at: root) }
        let source = external.appendingPathComponent("match.mp4"); try Data("source".utf8).write(to: source)
        let bookmark = try external.bookmarkData(options: .minimalBookmark, includingResourceValuesForKeys: nil, relativeTo: nil)
        let entered = expectation(description: "Combined accessor started"), drained = expectation(description: "Combined accessor drained")
        let task = Task {
            try await CoordinatedVideoExport.inFolder(bookmark: bookmark, reading: SourceVideoAccess(source)) { _, _ in
                entered.fulfill()
                defer { drained.fulfill() }
                try await Task.sleep(for: .seconds(60))
            }
        }
        await fulfillment(of: [entered], timeout: 5); task.cancel()
        do { try await task.value; XCTFail("Expected cancellation") }
        catch { XCTAssertTrue(error is CancellationError, String(describing: error)) }
        await fulfillment(of: [drained], timeout: 1)
        XCTAssertEqual(try Data(contentsOf: source), Data("source".utf8))
    }

    func testSameFolderExportAllowsProviderAndAVAssetReadsBetweenMutations() async throws {
        let (root, _, external) = try folders(); defer { try? FileManager.default.removeItem(at: root) }
        let fixture = try XCTUnwrap(Bundle.main.url(forResource: "overlay-fixture", withExtension: "mp4"))
        let source = external.appendingPathComponent("match.mp4")
        try FileManager.default.copyItem(at: fixture, to: source)
        let bookmark = try external.bookmarkData(options: .minimalBookmark, includingResourceValuesForKeys: nil, relativeTo: nil)
        let completed = expectation(description: "Metadata and provider read finish without a held folder writer")
        let task = Task {
            defer { completed.fulfill() }
            return try await CoordinatedVideoExport.inFolder(bookmark: bookmark, reading: SourceVideoAccess(source)) { recording, folder in
                // A provider may coordinate its directory while AVFoundation opens
                // a movie. The former whole-encode directory writer blocks this.
                try await CoordinatedSourceRead.perform(SourceVideoAccess(folder)) { _ in
                    let asset = AVURLAsset(url: recording)
                    return try await withTaskCancellationHandler {
                        try Task.checkCancellation()
                        let video = try await asset.loadTracks(withMediaType: .video)
                        let duration = try await asset.load(.duration)
                        guard !video.isEmpty, duration.seconds > 0 else { throw ProjectError.invalid("Invalid movie fixture") }
                        return duration.seconds
                    } onCancel: { asset.cancelLoading() }
                }
            }
        }
        await fulfillment(of: [completed], timeout: 10)
        task.cancel()
        let duration = try await task.value
        XCTAssertGreaterThan(duration, 0)
        XCTAssertEqual(try Data(contentsOf: source), try Data(contentsOf: fixture))
    }
}
