package com.volleycut.nativeanalysis

import java.io.StringReader
import javax.xml.parsers.DocumentBuilderFactory
import org.junit.Assert.*
import org.junit.Test
import org.xml.sax.InputSource

class EditorTimelineTest {
    private val source = EditorTimeline("folder/A & B#.mov", 30000, 29.97, 1080, 1920, 2, 48000)
    private val cuts = listOf(FinalCutInterval(1001, 3003, listOf("a")), FinalCutInterval(5005, 6006, listOf("b")))
    private fun parse(text: String) = DocumentBuilderFactory.newInstance().newDocumentBuilder()
        .parse(InputSource(StringReader(text)))

    @Test fun xmlLinksBothAudioChannelsAndKeepsContiguousOffsets() {
        val xml = source.render(TimelineFormat.XML, cuts)
        val doc = parse(xml)
        assertEquals(6, doc.getElementsByTagName("clipitem").length)
        assertEquals(6, doc.getElementsByTagName("pathurl").length)
        assertEquals("file://localhost/A%20%26%20B%23.mov", doc.getElementsByTagName("pathurl").item(0).textContent)
        assertTrue(xml.contains("<start>60</start><end>90</end><in>150</in><out>180</out>"))
        assertTrue(xml.contains("<linkclipref>clip-2-2</linkclipref>"))
    }

    @Test fun fcpxmlUsesRationalFrameDurationsAndOneAsset() {
        val xml = source.render(TimelineFormat.FCPXML, cuts)
        assertEquals(1, parse(xml).getElementsByTagName("asset").length)
        assertTrue(xml.contains("frameDuration=\"1001/30000s\""))
        assertTrue(xml.contains("A &amp; B#.mov\" offset=\"60060/30000s\" start=\"150150/30000s\" duration=\"30030/30000s\""))
        assertEquals("A & B# - Highlights.fcpxml", source.filename(TimelineFormat.FCPXML))
    }

    @Test fun mixedRatesAndSilentMiddlePreserveSourceFramesAndAudioIndices() {
        val a = EditorTimeline.Source("A.mp4", 5000, 30.0, 1280, 720, 2, 48000)
        val b = EditorTimeline.Source("B.mp4", 5000, 60.0, 720, 1280, 0, 0)
        val c = EditorTimeline.Source("C.mp4", 5000, 25.0, 1280, 720, 1, 44100)
        val timeline = EditorTimeline(listOf(a, b, c))
        val range = listOf(FinalCutInterval(4000, 11000, listOf("a")), FinalCutInterval(12000, 13000, listOf("b")))
        val xml = timeline.render(TimelineFormat.XML, range)
        assertEquals(8, parse(xml).getElementsByTagName("clipitem").length)
        assertTrue(xml.contains("<start>30</start><end>180</end><in>0</in><out>300</out>"))
        assertTrue(xml.contains("<start>210</start><end>240</end><in>50</in><out>75</out>"))
        assertTrue(xml.contains("<linkclipref>clip-3-1</linkclipref><mediatype>audio</mediatype><trackindex>1</trackindex><clipindex>2</clipindex>"))
        assertFalse(xml.contains("clip-2-1"))
        val fcp = timeline.render(TimelineFormat.FCPXML, range)
        assertEquals(3, parse(fcp).getElementsByTagName("asset").length)
        assertTrue(fcp.contains("""ref="r6" name="C.mp4" offset="210/30s" start="50/25s" duration="30/30s""""))
        assertTrue(fcp.contains("""frameDuration="1/60s" width="720" height="1280""""))
        assertThrows(IllegalArgumentException::class.java) { EditorTimeline(listOf(a, a)).render(TimelineFormat.XML, range) }
    }

    @Test fun emptyAndSubframeRangesAreRejected() {
        assertThrows(IllegalArgumentException::class.java) { source.render(TimelineFormat.XML, emptyList()) }
        assertThrows(IllegalArgumentException::class.java) {
            source.render(TimelineFormat.FCPXML, listOf(FinalCutInterval(1, 2, listOf("a"))))
        }
    }
}
