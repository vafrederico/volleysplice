@preconcurrency import AVFoundation
import CryptoKit
import Foundation

/// Only ordered identities go on disk. SourceVideoLibrary owns the corresponding
/// bookmarks or Photos identifiers and reacquires every original for queued work.
struct RecordingTimeline: Codable {
    enum Start: String, Codable, Sendable { case set, match }
    struct Choice {
        let clip: SourceVideoAccess
        var startMode: Start?
    }
    struct Entry: Codable {
        let name: String
        let fingerprint: String
        var redactedFingerprint: String?
        var durationMs: Int64?
        var startMode: Start?
    }
    let entries: [Entry]

    @TaskLocal static var current: SourceVideoAccess?

    static func asset(_ url: URL) -> AVAsset {
        if let current, current.url.standardizedFileURL == url.standardizedFileURL,
           let composition = current.composition { return composition }
        return AVURLAsset(url: url)
    }

    static func manifest(_ url: URL) throws -> JSONValue? {
        guard url.pathExtension == "vclist" else { return nil }
        let list = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        guard list.entries.allSatisfy({ $0.durationMs != nil }) else { return nil }
        return .array(list.entries.map { entry in
            var item: [String: JSONValue] = ["name": .string(entry.name), "sampledFingerprint": .string(entry.fingerprint),
                                             "durationMs": .number(Double(entry.durationMs!))]
            if let mode = entry.startMode { item["startMode"] = .string(mode.rawValue) }
            if let masked = entry.redactedFingerprint { item["redactedFingerprint"] = .string(masked) }
            return .object(item)
        })
    }

    private static func matchesFingerprint(_ original: String, _ masked: String?, _ expected: JSONValue) -> Bool {
        guard let saved = expected["sampledFingerprint"]?.string else { return false }
        return original == saved || original == expected["redactedFingerprint"]?.string || masked == saved
    }

    private static func inspect(_ clip: SourceVideoAccess) async throws -> (original: String, redacted: String?) {
        try await CoordinatedSourceRead.perform(clip) { url in
            try Task.checkCancellation()
            return try ProjectArchive.recordingFingerprints(url: url)
        }
    }

    // A cached playlist is usable only if its resolved originals still describe
    // the exported timeline. Filenames may change when the user relinks.
    static func matches(_ access: SourceVideoAccess, recordings: [JSONValue]) throws -> Bool {
        guard access.clips.count == recordings.count,
              let local = try manifest(access.url)?.array, local.count == recordings.count else { return false }
        return zip(local, recordings).allSatisfy { item, expected in
            guard let duration = item["durationMs"]?.double, let saved = expected["durationMs"]?.double,
                  let actual = item["sampledFingerprint"]?.string else { return false }
            return matchesFingerprint(actual, item["redactedFingerprint"]?.string, expected) &&
                item["startMode"] == expected["startMode"] && abs(duration - saved) <= 50
        }
    }

    struct Section {
        let startMs: Int64
        let kind: Start
    }

    static func sections(_ url: URL) throws -> [Section] {
        guard url.pathExtension == "vclist" else { return [] }
        let list = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        var sections: [Section] = []
        var offset: Int64 = 0
        for entry in list.entries {
            if let kind = entry.startMode, offset > 0 { sections.append(Section(startMs: offset, kind: kind)) }
            offset += entry.durationMs ?? 0
        }
        return sections
    }

    // Split before serve inference so both sides have independent rally IDs.
    static func split(_ intervals: [Interval], at sections: [Section]) -> [Interval] {
        guard !sections.isEmpty else { return intervals }
        return intervals.flatMap { interval -> [Interval] in
            var pieces: [Interval] = [], part = interval
            for section in sections where Double(section.startMs) > (part.start * 1000).rounded() &&
                Double(section.startMs) < (part.end * 1000).rounded() {
                var left = part
                left.end = Double(section.startMs) / 1000
                pieces.append(left)
                part.start = left.end
            }
            return pieces + [part]
        }
    }

    static func seed(_ initial: ScoreTracking, sections: [Section], cuts: [EditableCut], window: TimeRange) -> ScoreTracking {
        var tracking = initial
        for (index, section) in sections.enumerated() where section.startMs > window.startMs && section.startMs < window.endMs {
            let end = index + 1 < sections.count ? sections[index + 1].startMs : window.endMs
            let rally = cuts.first { $0.coreStartMs >= section.startMs && $0.coreStartMs < end }
            let at = rally?.coreStartMs ?? section.startMs
            let previous = tracking.context(at: at - 1)
            var change = ScoreChange(id: "recording-\(section.startMs)", at: at,
                                     kind: section.kind == .match ? .match : .set, rallyId: rally?.id)
            switch section.kind {
            case .match:
                change.team1Name = tracking.team1Name
                change.team2Name = tracking.team2Name
                change.style = previous.match.style
            case .set:
                change.winner = 0
                change.nearTeam = previous.nearTeam == 1 ? 2 : 1
            }
            tracking = tracking.replacing(change)
        }
        return tracking
    }

    private static func durationMs(_ clip: SourceVideoAccess) async throws -> Int64 {
        let asset = clip.photo?.asset ?? AVURLAsset(url: clip.url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw ProjectError.invalid("Missing video track") }
        let seconds = try await track.load(.timeRange).duration.seconds
        guard seconds.isFinite, seconds > 0 else { throw ProjectError.invalid("Invalid video duration") }
        return Int64((seconds * 1000).rounded())
    }

    static func relink(_ clips: [SourceVideoAccess], recordings: [JSONValue], library: SourceVideoLibrary) async throws -> SourceVideoAccess {
        guard recordings.count >= 2, clips.count == recordings.count else {
            let names = recordings.compactMap { $0["name"]?.string }.joined(separator: "\n")
            throw ProjectError.invalid("Choose all \(recordings.count) original videos together.\n\n\(names)")
        }
        var remaining: [(SourceVideoAccess, (original: String, redacted: String?))] = []
        for clip in clips { remaining.append((clip, try await inspect(clip))) }
        var ordered: [SourceVideoAccess] = []
        for entry in recordings {
            guard let index = remaining.firstIndex(where: { $0.1.original == entry["sampledFingerprint"]?.string })
                    ?? remaining.firstIndex(where: { matchesFingerprint($0.1.original, $0.1.redacted, entry) }),
                  let ms = entry["durationMs"]?.double,
                  abs(Double(try await durationMs(remaining[index].0)) - ms) <= 50 else {
                throw ProjectError.invalid("Missing or different recording: \(entry["name"]?.string ?? "video")")
            }
            ordered.append(remaining.remove(at: index).0)
        }
        return try await create(ordered, library: library, starts: recordings.map { $0["startMode"]?.string.flatMap(Start.init(rawValue:)) })
    }

    static func create(_ clips: [SourceVideoAccess], library: SourceVideoLibrary, starts: [Start?] = []) async throws -> SourceVideoAccess {
        guard clips.count >= 2 else { throw ProjectError.invalid("Choose at least two videos.") }
        var entries: [Entry] = []
        for (index, clip) in clips.enumerated() {
            let fingerprint = try await inspect(clip)
            await library.remember(clip, fingerprint: fingerprint.original)
            entries.append(Entry(name: clip.filename, fingerprint: fingerprint.original, redactedFingerprint: fingerprint.redacted,
                                 durationMs: try await durationMs(clip),
                                 startMode: index > 0 && starts.indices.contains(index) ? starts[index] : nil))
        }
        let list = RecordingTimeline(entries: entries)
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let bytes = try encoder.encode(list)
        let id = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
        let folder = library.folder.appendingPathComponent("Timelines", isDirectory: true)
        let url = folder.appendingPathComponent(id + ".vclist")
        let access = try await list.build(url, clips: clips)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: url.path) { try bytes.write(to: url, options: .atomic) }
        return access
    }

    static func reopen(_ url: URL, library: SourceVideoLibrary) async throws -> SourceVideoAccess {
        let list = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        guard list.entries.count >= 2 else { throw ProjectError.invalid("Missing recordings") }
        var clips: [SourceVideoAccess] = []
        for entry in list.entries {
            clips.append(try await library.resolve(name: entry.name, fingerprint: entry.fingerprint, allowTimeline: false))
        }
        return try await list.build(url, clips: clips)
    }

    private func build(_ url: URL, clips: [SourceVideoAccess]) async throws -> SourceVideoAccess {
        let composition = AVMutableComposition()
        guard let video = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)
            else { throw ProjectError.invalid("Could not create a video track.") }
        var audio: AVMutableCompositionTrack?
        var cursor = CMTime.zero
        for clip in clips {
            try Task.checkCancellation()
            let asset = clip.photo?.asset ?? AVURLAsset(url: clip.url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
            guard let track = try await asset.loadTracks(withMediaType: .video).first else {
                throw ProjectError.invalid("No video in \(clip.filename).")
            }
            let range = try await track.load(.timeRange)
            guard range.duration.seconds.isFinite, range.duration > .zero else {
                throw ProjectError.invalid("No playable frames in \(clip.filename).")
            }
            if cursor == .zero { video.preferredTransform = try await track.load(.preferredTransform) }
            try video.insertTimeRange(range, of: track, at: cursor)
            if let sound = try await asset.loadTracks(withMediaType: .audio).first {
                let overlap = CMTimeRangeGetIntersection(range, otherRange: try await sound.load(.timeRange))
                if overlap.duration > .zero {
                    if audio == nil {
                        audio = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)
                    }
                    guard let audio else { throw ProjectError.invalid("Could not create an audio track.") }
                    try audio.insertTimeRange(overlap, of: sound, at: cursor + (overlap.start - range.start))
                }
            }
            cursor = cursor + range.duration
        }
        return SourceVideoAccess(url, clips: clips, composition: composition, starts: entries.map(\.startMode))
    }
}

extension ProjectDocument {
    var sourceFileNames: [String] {
        let names = feedback?["source"]?["recordings"]?.array?.compactMap { $0["name"]?.string } ?? []
        return names.isEmpty ? [sourceName] : names
    }
}
