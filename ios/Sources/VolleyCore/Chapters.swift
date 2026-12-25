import Foundation

public struct EditableRallyGroup: Equatable, Sendable {
    public var cuts: [EditableCut]
    public init(cuts: [EditableCut]) { precondition(!cuts.isEmpty); self.cuts = cuts }
    public var id: String { cuts[0].id }
    public var cutIds: Set<String> { Set(cuts.map(\.id)) }
    public var keepStartMs: Int64 { cuts.map(\.keepStartMs).min()! }
    public var keepEndMs: Int64 { cuts.map(\.keepEndMs).max()! }
    public var coreStartMs: Int64 { cuts.map(\.coreStartMs).min()! }
    public var coreEndMs: Int64 { cuts.map(\.coreEndMs).max()! }
    public func asEditableCut() -> EditableCut {
        var cut = cuts[0]
        cut.coreStartMs = coreStartMs; cut.coreEndMs = coreEndMs
        cut.keepStartMs = keepStartMs; cut.keepEndMs = keepEndMs
        cut.confidence = cuts.map(\.confidence).min()!; cut.included = cuts.allSatisfy(\.included)
        cut.origin = cuts.allSatisfy { $0.origin == .manual } ? .manual : .inferred
        return cut
    }
}
extension EditorMath {
    /// A serve on the next cut splits otherwise joined fragments into distinct rallies.
    public static func editableRallyGroups(cuts: [EditableCut], intervals: [FinalCutInterval],
                                          serveMarkers: [ServeMarker], hardBoundaryCutIds: Set<String> = []) -> [EditableRallyGroup] {
        var indexes: [String: Set<Int>] = [:]
        for cut in cuts { indexes[cut.id] = Set(intervals.indices.filter { intervals[$0].cutIds.contains(cut.id) }) }
        var groups: [EditableRallyGroup] = []
        let explicit = Dictionary(grouping: cuts.filter { $0.editableGroupId != nil }, by: { $0.editableGroupId! })
        var emitted = Set<String>()
        for cut in cuts.sorted(by: { ($0.keepStartMs, $0.keepEndMs) < ($1.keepStartMs, $1.keepEndMs) }) {
            if let token = cut.editableGroupId {
                if emitted.insert(token).inserted {
                    groups.append(.init(cuts: explicit[token]!.sorted { ($0.coreStartMs, $0.id) < ($1.coreStartMs, $1.id) }))
                }
                continue
            }
            guard let previous = groups.last else { groups.append(.init(cuts: [cut])); continue }
            let previousIndexes = previous.cutIds.reduce(into: Set<Int>()) { $0.formUnion(indexes[$1] ?? []) }
            let sharesInterval = !previousIndexes.isDisjoint(with: indexes[cut.id] ?? [])
            let separatedByServe = serveMarkers.contains {
                $0.rallyId == cut.id || ($0.rallyId == nil && $0.timestampMs >= cut.keepStartMs && $0.timestampMs < cut.coreEndMs)
            }
            let hardBoundary = hardBoundaryCutIds.contains(cut.id) || !previous.cutIds.isDisjoint(with: hardBoundaryCutIds)
            if previous.cuts.contains(where: { $0.editableGroupId != nil }) || !sharesInterval || separatedByServe || hardBoundary { groups.append(.init(cuts: [cut])) }
            else { groups[groups.count - 1].cuts.append(cut) }
        }
        return groups
    }
    /// A paused player must not reselect an overlapping sibling's padding.
    public static func rallySelectionAtPlayhead(groups: [EditableRallyGroup], selectedId: String?,
                                                positionMs: Int64, playing: Bool) -> EditableRallyGroup? {
        if !playing, let selectedId, let selected = groups.first(where: { $0.cutIds.contains(selectedId) }),
           selected.cuts.contains(where: { $0.editableGroupId != nil }) { return selected }
        return groups.first { $0.keepStartMs <= positionMs && positionMs < $0.coreEndMs } ??
            groups.last { $0.coreStartMs <= positionMs } ?? groups.first
    }
}

public struct YouTubeChapterOptions: Codable, Equatable, Sendable {
    public var includeRallyNumber: Bool
    public var includeServeNumber: Bool
    public var includeScore: Bool
    public var includeServingTeam: Bool
    public var includeSideSwitches: Bool
    public var includeCredit: Bool
    public var includeMatchStarts: Bool
    public var includeSetStarts: Bool
    public var includeMatchSet: Bool
    public init(includeRallyNumber: Bool, includeServeNumber: Bool, includeScore: Bool,
                includeServingTeam: Bool, includeSideSwitches: Bool, includeCredit: Bool = true,
                includeMatchStarts: Bool = false, includeSetStarts: Bool = false, includeMatchSet: Bool = false) {
        self.includeMatchStarts = includeMatchStarts
        self.includeSetStarts = includeSetStarts
        self.includeMatchSet = includeMatchSet
        self.includeCredit = includeCredit
        self.includeRallyNumber = includeRallyNumber; self.includeServeNumber = includeServeNumber
        self.includeScore = includeScore; self.includeServingTeam = includeServingTeam; self.includeSideSwitches = includeSideSwitches
    }
    private enum CodingKeys: String, CodingKey {
        case includeRallyNumber, includeServeNumber, includeScore, includeServingTeam, includeSideSwitches, includeCredit
        case includeMatchStarts, includeSetStarts, includeMatchSet
    }
    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        includeRallyNumber = try values.decode(Bool.self, forKey: .includeRallyNumber)
        includeServeNumber = try values.decode(Bool.self, forKey: .includeServeNumber)
        includeScore = try values.decode(Bool.self, forKey: .includeScore)
        includeServingTeam = try values.decode(Bool.self, forKey: .includeServingTeam)
        includeSideSwitches = try values.decode(Bool.self, forKey: .includeSideSwitches)
        includeCredit = try values.decodeIfPresent(Bool.self, forKey: .includeCredit) ?? true
        includeMatchStarts = try values.decodeIfPresent(Bool.self, forKey: .includeMatchStarts) ?? false
        includeSetStarts = try values.decodeIfPresent(Bool.self, forKey: .includeSetStarts) ?? false
        includeMatchSet = try values.decodeIfPresent(Bool.self, forKey: .includeMatchSet) ?? false
    }
}
public struct YouTubeChapter: Codable, Equatable, Sendable {
    public enum Kind: String, Codable, Sendable {
        case match, set, rally, sideSwitch = "side-switch"
        var order: Int {
            switch self { case .match: return 0; case .set: return 1; case .rally: return 2; case .sideSwitch: return 3 }
        }
    }
    public var kind: Kind
    public var outputMs: Int64
    public var sourceTimestampMs: Int64
    public var title: String
}
/// The first set belongs to a match even when set tracking only starts later.
/// Use source ordinals so removing an entire set or match never renumbers the rest.
struct ChapterSections {
    private var matchNumbers: [Int64: Int] = [0: 1]
    private var matchesWithSets = Set<Int64>()
    var hasMatches: Bool { matchNumbers.count > 1 }
    var hasSets: Bool { !matchesWithSets.isEmpty }

    init(_ tracking: ScoreTracking?) {
        guard let tracking, tracking.enabled else { return }
        var match: Int64 = 0
        for event in tracking.scoreChanges.sorted(by: { $0.timestampMs < $1.timestampMs }) {
            if event.kind == .match {
                match = event.timestampMs
                if match > 0 { matchNumbers[match] = matchNumbers.count + 1 }
            }
            if event.kind == .set || (event.kind == .match && event.trackSets == true) {
                matchesWithSets.insert(match)
            }
        }
    }

    func matchLabel(_ context: ScoreContext) -> String? {
        guard hasMatches, let number = matchNumbers[context.match.timestampMs] else { return nil }
        return "Match \(number)"
    }
    func setLabel(_ context: ScoreContext) -> String? {
        matchesWithSets.contains(context.match.timestampMs) ? "Set \(context.set)" : nil
    }
}

public enum YouTubeChapters {
    public static func defaultOptions(hasScoreTracking: Bool, hasSideSwitches: Bool) -> YouTubeChapterOptions {
        .init(includeRallyNumber: !hasScoreTracking, includeServeNumber: false, includeScore: hasScoreTracking,
              includeServingTeam: hasScoreTracking, includeSideSwitches: hasSideSwitches)
    }
    private struct OutputInterval { var interval: FinalCutInterval; var outputStartMs: Int64 }
    private struct VisibleRally { var rally: EditableRallyGroup; var outputMs: Int64; var sourceTimestampMs: Int64 }
    public static func build(intervals: [FinalCutInterval], cuts: [EditableCut], scoreTracking: ScoreTracking?,
                             options: YouTubeChapterOptions) -> [YouTubeChapter] {
        var outputStartMs: Int64 = 0
        let outputIntervals = intervals.map { interval in
            defer { outputStartMs += max(0, interval.endMs - interval.startMs) }
            return OutputInterval(interval: interval, outputStartMs: outputStartMs)
        }
        let markers = (scoreTracking?.serveMarkers ?? []).sorted(by: ScoreReducer.serveOrder)
        let visible = EditorMath.editableRallyGroups(cuts: cuts, intervals: intervals, serveMarkers: markers).compactMap { rally -> VisibleRally? in
            guard let output = outputIntervals.first(where: { !rally.cutIds.isDisjoint(with: $0.interval.cutIds) }) else { return nil }
            let source = min(max(rally.keepStartMs, output.interval.startMs), output.interval.endMs)
            return VisibleRally(rally: rally, outputMs: output.outputStartMs + source - output.interval.startMs, sourceTimestampMs: source)
        }.sorted { ($0.outputMs, $0.rally.coreStartMs, $0.rally.id) < ($1.outputMs, $1.rally.coreStartMs, $1.rally.id) }
        var serveNumbers: [String: Int] = [:], redo: Set<String> = [], claimed: Set<String> = []
        for (index, marker) in markers.enumerated() {
            serveNumbers[marker.id] = index + 1
            if index + 1 < markers.count && markers[index + 1].ignorePreviousPoint { redo.insert(marker.id) }
        }
        let sections = ChapterSections(scoreTracking)
        let matchStarts = options.includeMatchStarts && sections.hasMatches
        let setStarts = options.includeSetStarts && sections.hasSets
        let pointSections = options.includeMatchSet && (sections.hasMatches || sections.hasSets)
        var chapters: [YouTubeChapter] = []
        var matchSeconds: [Int64: Int64] = [:], setSeconds: [Int64: Int64] = [:]
        if let tracking = scoreTracking, matchStarts || setStarts {
            // Grouped clips can contain a new set without a serve. Resolve each
            // retained cut at its core but put the chapter at its leading padding.
            let retained = cuts.compactMap { cut -> (EditableCut, Int64, Int64)? in
                guard let output = outputIntervals.first(where: { $0.interval.cutIds.contains(cut.id) }) else { return nil }
                let source = max(cut.keepStartMs, output.interval.startMs)
                guard source < output.interval.endMs else { return nil }
                return (cut, source, output.outputStartMs + source - output.interval.startMs)
            }.sorted { ($0.2, $0.0.coreStartMs) < ($1.2, $1.0.coreStartMs) }
            for (cut, source, output) in retained {
                let context = tracking.context(at: cut.coreStartMs)
                let match = context.match
                if matchStarts, let label = sections.matchLabel(context), matchSeconds[match.timestampMs] == nil {
                    matchSeconds[match.timestampMs] = output / 1000
                    chapters.append(.init(kind: .match, outputMs: output, sourceTimestampMs: source,
                        title: "\(label) · \(match.team1Name ?? "Team 1") vs \(match.team2Name ?? "Team 2")"))
                }
                let setStart = context.sides?.timestampMs ?? 0
                if setStarts, let label = sections.setLabel(context), setSeconds[setStart] == nil {
                    setSeconds[setStart] = output / 1000
                    chapters.append(.init(kind: .set, outputMs: output, sourceTimestampMs: source, title: label))
                }
            }
        }
        chapters += visible.enumerated().compactMap { index, visible -> YouTubeChapter? in
            let marker = markerForRally(visible.rally, markers: markers, claimed: claimed)
            if scoreTracking?.enabled == true && marker == nil { return nil }
            if let marker { claimed.insert(marker.id) }
            var prefix: [String] = []
            if pointSections, let marker, let scoreTracking {
                let context = scoreTracking.context(at: marker.timestampMs)
                let second = visible.outputMs / 1000
                if let match = sections.matchLabel(context), matchSeconds[context.match.timestampMs] != second {
                    prefix.append(match)
                }
                if let set = sections.setLabel(context), setSeconds[context.sides?.timestampMs ?? 0] != second {
                    prefix.append(set)
                }
            }
            let title = rallyTitle(number: index + 1, marker: marker, isRedo: marker.map { redo.contains($0.id) } ?? false,
                serveNumbers: serveNumbers, tracking: scoreTracking, options: options,
                prefix: prefix.joined(separator: " · "), fallback: !matchStarts && !setStarts && !pointSections)
            guard !title.isEmpty else { return nil }
            return YouTubeChapter(kind: .rally, outputMs: visible.outputMs, sourceTimestampMs: visible.sourceTimestampMs, title: title)
        }
        if options.includeSideSwitches, let scoreTracking {
            let points = scoreTracking.sideSwitchMarkers.compactMap { marker -> (Int64, Int64)? in
                if let containing = outputIntervals.first(where: { marker.timestampMs >= $0.interval.startMs && marker.timestampMs < $0.interval.endMs }) {
                    return (containing.outputStartMs + marker.timestampMs - containing.interval.startMs, marker.timestampMs)
                }
                guard let next = outputIntervals.first(where: { $0.interval.startMs > marker.timestampMs }) else { return nil }
                return (next.outputStartMs, next.interval.startMs)
            }
            chapters += points.enumerated().map { index, point in
                YouTubeChapter(kind: .sideSwitch, outputMs: point.0, sourceTimestampMs: point.1, title: "Side switch \(index + 1)")
            }
        }
        chapters.sort {
            ($0.outputMs / 1000, $0.kind.order, $0.outputMs) < ($1.outputMs / 1000, $1.kind.order, $1.outputMs)
        }
        var merged: [YouTubeChapter] = []
        for var chapter in chapters {
            let wholeSecondMs = max(0, chapter.outputMs / 1000) * 1000
            if var previous = merged.last, previous.outputMs == wholeSecondMs {
                if !previous.title.components(separatedBy: " / ").contains(chapter.title) {
                    previous.title += " / " + chapter.title
                    merged[merged.count - 1] = previous
                }
            } else { chapter.outputMs = wholeSecondMs; merged.append(chapter) }
        }
        return merged
    }
    private static func markerForRally(_ rally: EditableRallyGroup, markers: [ServeMarker], claimed: Set<String>) -> ServeMarker? {
        let available = markers.filter { !claimed.contains($0.id) }
        func order(_ a: ServeMarker, _ b: ServeMarker) -> Bool {
            (abs(a.timestampMs - rally.coreStartMs), a.timestampMs, a.id) < (abs(b.timestampMs - rally.coreStartMs), b.timestampMs, b.id)
        }
        if let marker = available.filter({ $0.rallyId.map { rally.cutIds.contains($0) } ?? false }).min(by: order) { return marker }
        let core = available.filter { $0.timestampMs >= rally.coreStartMs && $0.timestampMs < rally.coreEndMs }
        let kept = available.filter { $0.timestampMs >= rally.keepStartMs && $0.timestampMs < rally.keepEndMs }
        return (core.isEmpty ? kept : core).min(by: order)
    }
    private static func rallyTitle(number: Int, marker: ServeMarker?, isRedo: Bool, serveNumbers: [String: Int],
                                   tracking: ScoreTracking?, options: YouTubeChapterOptions, prefix: String, fallback: Bool) -> String {
        var parts: [String] = prefix.isEmpty ? [] : [prefix]
        if options.includeRallyNumber { parts.append("Rally \(number)") }
        if options.includeServeNumber, let marker, let serveNumber = serveNumbers[marker.id] { parts.append("Serve \(serveNumber)") }
        if let marker, let tracking, options.includeScore || options.includeServingTeam {
            let score = ScoreReducer.deriveAt(tracking, sourceTimestampMs: marker.timestampMs)
            if options.includeScore { parts.append("\(score.team1Score)–\(score.team2Score)") }
            if options.includeServingTeam, let team = score.servingTeamId {
                let match = tracking.context(at: marker.timestampMs).match
                let name = team == .team1 ? match.team1Name : match.team2Name
                parts.append("\(name ?? "") serving")
            }
        }
        if parts.isEmpty && !fallback { return "" }
        if isRedo { parts.append("Re-do") }
        return (parts.isEmpty ? ["Rally \(number)"] : parts).joined(separator: " - ")
    }
    public static func text(_ chapters: [YouTubeChapter], includeCredit: Bool = true) -> String {
        let text = chapters.map { "\(formatTimestamp($0.outputMs)) \($0.title)" }.joined(separator: "\n")
        return !text.isEmpty && includeCredit ? "Edited with https://volleysplice.com\n\n" + text : text
    }
    public static func filename(_ sourceFilename: String) -> String {
        let base = sourceFilename.lastIndex(of: ".").map { String(sourceFilename[..<$0]) } ?? sourceFilename
        let sanitized = base.replacingOccurrences(of: "[^A-Za-z0-9._-]+", with: "-", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        return "\(sanitized.isEmpty ? "volleysplice" : sanitized)-youtube-chapters.txt"
    }
    public static func formatTimestamp(_ milliseconds: Int64) -> String {
        let seconds = max(0, milliseconds) / 1000, hours = seconds / 3600, minutes = seconds % 3600 / 60
        if hours > 0 { return String(format: "%lld:%02lld:%02lld", hours, minutes, seconds % 60) }
        return String(format: "%lld:%02lld", minutes, seconds % 60)
    }
}
