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

    @Test fun emptyAndSubframeRangesAreRejected() {
        assertThrows(IllegalArgumentException::class.java) { source.render(TimelineFormat.XML, emptyList()) }
        assertThrows(IllegalArgumentException::class.java) {
            source.render(TimelineFormat.FCPXML, listOf(FinalCutInterval(1, 2, listOf("a"))))
        }
    }
}
