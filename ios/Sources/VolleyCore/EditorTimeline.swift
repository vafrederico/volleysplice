import Foundation

enum TimelineFormat: String { case xml, fcpxml }

/// One reference to the local recording. All cuts use source time, including
/// projects where the game starts partway through the recording.
struct EditorTimeline {
    let name: String
    let durationMs: Int64
    let fps: Double
    let width: Int
    let height: Int
    let channels: Int
    let sampleRate: Int

    private var file: String { name.replacingOccurrences(of: "\\", with: "/").components(separatedBy: "/").last ?? "" }
    private var title: String { (file as NSString).deletingPathExtension + " - Highlights" }
    func filename(_ format: TimelineFormat) -> String { title + "." + format.rawValue }

    private func escape(_ value: String) -> String {
        value.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;").replacingOccurrences(of: "\"", with: "&quot;")
            .replacingOccurrences(of: "'", with: "&apos;")
    }

    func render(_ format: TimelineFormat, intervals: [FinalCutInterval]) throws -> String {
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
        var cursor: Int64 = 0
        let timeline = try ExportTimeline(intervals: intervals)
        let clips = try timeline.spans.map { span in
            let first = frame(span.source.startMs), limit = min(length, frame(span.source.endMs))
            guard limit > first else { throw ProjectError.invalid("Check for clips shorter than one frame.") }
            let offset = cursor
            cursor += limit - first
            return (first: first, limit: limit, offset: offset, stop: cursor)
        }
        guard !clips.isEmpty else { throw ProjectError.invalid("Include at least one clip to export a timeline.") }
        let url = "file://localhost/" + encoded
        let header = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        let escaped = escape(file)
        if format == .fcpxml {
            func time(_ frames: Int64) -> String { frames == 0 ? "0s" : "\(frames * denominator)/\(numerator)s" }
            let audio = channels > 0 ? " hasAudio=\"1\" audioSources=\"1\" audioChannels=\"\(channels)\" audioRate=\"\(sampleRate)\"" : ""
            let spine = clips.map {
                "<asset-clip ref=\"r2\" name=\"\(escaped)\" offset=\"\(time($0.offset))\" start=\"\(time($0.first))\" duration=\"\(time($0.limit - $0.first))\"/>"
            }.joined(separator: "\n")
            return header + """
            <!DOCTYPE fcpxml>
            <fcpxml version="1.9">
            <resources>
            <format id="r1" frameDuration="\(time(1))" width="\(width)" height="\(height)"/>
            <asset id="r2" name="\(escaped)" start="0s" duration="\(time(length))" hasVideo="1" format="r1"\(audio)>
            <media-rep kind="original-media" src="\(url)"/>
            </asset>
            </resources>
            <library><event name="VolleySplice"><project name="\(escape(title))">
            <sequence format="r1" duration="\(time(cursor))" tcStart="0s" tcFormat="NDF"><spine>
            \(spine)
            </spine></sequence>
            </project></event></library>
            </fcpxml>

            """
        }

        let rate = "<rate><timebase>\(base)</timebase><ntsc>\(ntsc ? "TRUE" : "FALSE")</ntsc></rate>"
        let video = "<samplecharacteristics>\(rate)<width>\(width)</width><height>\(height)</height><anamorphic>FALSE</anamorphic><pixelaspectratio>square</pixelaspectratio><fielddominance>none</fielddominance></samplecharacteristics>"
        let audio = "<samplecharacteristics><samplerate>\(sampleRate)</samplerate></samplecharacteristics>"
        let sourceAudio = channels > 0 ? "<audio>\(audio)<channelcount>\(channels)</channelcount></audio>" : ""
        // OpenShot 4.3 drops later cuts when given ID-only file references.
        let media = """
        <file id="file-1"><name>\(escaped)</name><pathurl>\(url)</pathurl>\(rate)<duration>\(length)</duration>
        <media><video>\(video)</video>\(sourceAudio)</media></file>
        """
        func kind(_ i: Int) -> String {
            "<mediatype>\(i == 0 ? "video" : "audio")</mediatype><trackindex>\(max(i, 1))</trackindex>"
        }
        func track(_ i: Int) -> String {
            let items = clips.enumerated().map { index, clip in
                func id(_ t: Int) -> String { "clip-\(index + 1)-\(t)" }
                let links = channels == 0 ? "" : (0...channels).map { t in
                    "<link><linkclipref>\(id(t))</linkclipref>\(kind(t))<clipindex>\(index + 1)</clipindex></link>"
                }.joined()
                return """
                <clipitem id="\(id(i))"><name>\(escaped)</name><duration>\(length)</duration>\(rate)
                <start>\(clip.offset)</start><end>\(clip.stop)</end><in>\(clip.first)</in><out>\(clip.limit)</out>
                \(media)<sourcetrack>\(kind(i))</sourcetrack>\(links)</clipitem>
                """
            }.joined(separator: "\n")
            return "<track>\n\(items)\n</track>"
        }
        let tracks = (0...channels).dropFirst().map(track).joined(separator: "\n")
        let audioTracks = channels > 0 ? "<audio><format>\(audio)</format>\(tracks)</audio>" : ""
        return header + """
        <!DOCTYPE xmeml>
        <xmeml version="4"><sequence><name>\(escape(title))</name><duration>\(cursor)</duration>\(rate)
        <media><video><format>\(video)</format>\(track(0))</video>
        \(audioTracks)
        </media></sequence></xmeml>

        """
    }
}
