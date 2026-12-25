import Foundation

enum TimelineFormat: String { case xml, fcpxml }

struct EditorTimeline {
    struct Source {
        let name: String
        let durationMs: Int64
        let fps: Double
        let width: Int
        let height: Int
        let channels: Int
        let sampleRate: Int

        var file: String { name.replacingOccurrences(of: "\\", with: "/").components(separatedBy: "/").last ?? "" }
    }

    let sources: [Source]
    init(sources: [Source]) { self.sources = sources }
    init(name: String, durationMs: Int64, fps: Double, width: Int, height: Int, channels: Int, sampleRate: Int) {
        self.init(sources: [Source(name: name, durationMs: durationMs, fps: fps, width: width, height: height,
                                  channels: channels, sampleRate: sampleRate)])
    }

    private var title: String { ((sources.first?.file ?? "") as NSString).deletingPathExtension + " - Highlights" }
    func filename(_ format: TimelineFormat) -> String { title + "." + format.rawValue }

    private static func escape(_ value: String) -> String {
        value.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;").replacingOccurrences(of: "\"", with: "&quot;")
            .replacingOccurrences(of: "'", with: "&apos;")
    }

    private struct Media {
        let source: Source
        let numerator, denominator: Int64
        let length: Int64
        let escaped, assetId, resource, rate, video, audio, media: String

        func frame(_ seconds: Double) -> Int64 { Int64((seconds * Double(numerator) / Double(denominator)).rounded()) }
        func seconds(_ frames: Int64) -> Double { Double(frames * denominator) / Double(numerator) }
        func time(_ frames: Int64) -> String { frames == 0 ? "0s" : "\(frames * denominator)/\(numerator)s" }
    }

    private static func prepare(_ index: Int, _ source: Source) throws -> Media {
        let file = source.file, durationMs = source.durationMs, fps = source.fps
        let width = source.width, height = source.height, channels = source.channels, sampleRate = source.sampleRate
        guard !file.isEmpty, file.unicodeScalars.allSatisfy({ $0.value >= 32 && $0.value != 65534 && $0.value != 65535 }),
              let encoded = file.addingPercentEncoding(withAllowedCharacters: .alphanumerics.union(CharacterSet(charactersIn: "-._~"))),
              (1...240).contains(fps), width > 0, height > 0, durationMs > 0,
              (0...32).contains(channels), channels == 0 || sampleRate > 0 else {
            throw ProjectError.invalid("Could not read the recording’s timeline metadata.")
        }
        let base = Int(fps.rounded())
        let ntsc = [24, 30, 60, 120, 240].contains(base) && abs(fps - Double(base) * 1000 / 1001) < abs(fps - Double(base))
        let numerator = Int64(ntsc ? base * 1000 : base), denominator: Int64 = ntsc ? 1001 : 1
        func frame(_ ms: Int64) -> Int64 { Int64((Double(ms) * Double(numerator) / (1000 * Double(denominator))).rounded()) }
        let length = frame(durationMs)
        let escaped = escape(file)
        let assetId = "r\(index * 2 + 2)", formatId = "r\(index * 2 + 1)"
        let url = "file://localhost/" + encoded
        let sound = channels > 0 ? " hasAudio=\"1\" audioSources=\"1\" audioChannels=\"\(channels)\" audioRate=\"\(sampleRate)\"" : ""
        let resource = """
        <format id="\(formatId)" frameDuration="\(denominator)/\(numerator)s" width="\(width)" height="\(height)"/>
        <asset id="\(assetId)" name="\(escaped)" start="0s" duration="\(length * denominator)/\(numerator)s" hasVideo="1" format="\(formatId)"\(sound)>
        <media-rep kind="original-media" src="\(url)"/>
        </asset>
        """
        let rate = "<rate><timebase>\(base)</timebase><ntsc>\(ntsc ? "TRUE" : "FALSE")</ntsc></rate>"
        let video = "<samplecharacteristics>\(rate)<width>\(width)</width><height>\(height)</height><anamorphic>FALSE</anamorphic><pixelaspectratio>square</pixelaspectratio><fielddominance>none</fielddominance></samplecharacteristics>"
        let audio = "<samplecharacteristics><samplerate>\(sampleRate)</samplerate></samplecharacteristics>"
        let sourceAudio = channels > 0 ? "<audio>\(audio)<channelcount>\(channels)</channelcount></audio>" : ""
        // OpenShot 4.3 drops later cuts when given ID-only file references.
        let media = """
        <file id="file-\(index + 1)"><name>\(escaped)</name><pathurl>\(url)</pathurl>\(rate)<duration>\(length)</duration>
        <media><video>\(video)</video>\(sourceAudio)</media></file>
        """
        return Media(source: source, numerator: numerator, denominator: denominator, length: length,
                     escaped: escaped, assetId: assetId, resource: resource, rate: rate, video: video, audio: audio, media: media)
    }

    private struct Clip {
        let media: Media
        let first, limit, offset, stop: Int64
        let indices: [Int]
    }

    func render(_ format: TimelineFormat, intervals: [FinalCutInterval]) throws -> String {
        let files = try sources.enumerated().map { try Self.prepare($0.offset, $0.element) }
        guard let sequence = files.first, !intervals.isEmpty else {
            throw ProjectError.invalid("Include at least one clip to export a timeline.")
        }
        guard Set(sources.map { $0.file.lowercased() }).count == sources.count else {
            throw ProjectError.invalid("Give each recording a unique filename and reconnect the originals before exporting a timeline.")
        }
        var clips: [Clip] = []
        var positions = Array(repeating: 0, count: 33)
        var elapsed = 0.0, cursor: Int64 = 0
        // Trim in local source frames, then round cumulative output time at the sequence rate.
        for span in try ExportTimeline(intervals: intervals).spans {
            var origin: Int64 = 0
            let before = cursor
            for file in files {
                let first = file.frame(Double(max(0, span.source.startMs - origin)) / 1000)
                let limit = min(file.length, file.frame(Double(span.source.endMs - origin) / 1000))
                origin += file.source.durationMs
                guard limit > first else { continue }
                elapsed += file.seconds(limit - first)
                let stop = sequence.frame(elapsed)
                guard stop > cursor else { throw ProjectError.invalid("A clip is shorter than one timeline frame.") }
                let indices = (0...file.source.channels).map { i in positions[i] += 1; return positions[i] }
                clips.append(Clip(media: file, first: first, limit: limit, offset: cursor, stop: stop, indices: indices))
                cursor = stop
            }
            guard cursor > before else { throw ProjectError.invalid("A clip is outside the recordings or shorter than one frame.") }
        }
        let header = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        if format == .fcpxml {
            let spine = clips.map {
                "<asset-clip ref=\"\($0.media.assetId)\" name=\"\($0.media.escaped)\" offset=\"\(sequence.time($0.offset))\" start=\"\($0.media.time($0.first))\" duration=\"\(sequence.time($0.stop - $0.offset))\"/>"
            }.joined(separator: "\n")
            return header + """
            <!DOCTYPE fcpxml>
            <fcpxml version="1.9">
            <resources>
            \(files.map(\.resource).joined(separator: "\n"))
            </resources>
            <library><event name="VolleySplice"><project name="\(Self.escape(title))">
            <sequence format="r1" duration="\(sequence.time(cursor))" tcStart="0s" tcFormat="NDF"><spine>
            \(spine)
            </spine></sequence>
            </project></event></library>
            </fcpxml>

            """
        }
        func kind(_ i: Int) -> String {
            "<mediatype>\(i == 0 ? "video" : "audio")</mediatype><trackindex>\(max(i, 1))</trackindex>"
        }
        func track(_ i: Int) -> String {
            let items = clips.enumerated().map { index, clip -> String in
                let file = clip.media, channels = file.source.channels
                guard i <= channels else { return "" }
                func id(_ t: Int) -> String { "clip-\(index + 1)-\(t)" }
                let links = channels == 0 ? "" : (0...channels).map { t in
                    "<link><linkclipref>\(id(t))</linkclipref>\(kind(t))<clipindex>\(clip.indices[t])</clipindex></link>"
                }.joined()
                return """
                <clipitem id="\(id(i))"><name>\(file.escaped)</name><duration>\(file.length)</duration>\(file.rate)
                <start>\(clip.offset)</start><end>\(clip.stop)</end><in>\(clip.first)</in><out>\(clip.limit)</out>
                \(file.media)<sourcetrack>\(kind(i))</sourcetrack>\(links)</clipitem>
                """
            }.joined(separator: "\n")
            return "<track>\n\(items)\n</track>"
        }
        let channels = clips.map { $0.media.source.channels }.max() ?? 0
        let audio = clips.first { $0.media.source.channels > 0 }?.media.audio ?? ""
        let tracks = (0...channels).dropFirst().map(track).joined(separator: "\n")
        let audioTracks = channels > 0 ? "<audio><format>\(audio)</format>\(tracks)</audio>" : ""
        return header + """
        <!DOCTYPE xmeml>
        <xmeml version="4"><sequence><name>\(Self.escape(title))</name><duration>\(cursor)</duration>\(sequence.rate)
        <media><video><format>\(sequence.video)</format>\(track(0))</video>
        \(audioTracks)
        </media></sequence></xmeml>

        """
    }
}
