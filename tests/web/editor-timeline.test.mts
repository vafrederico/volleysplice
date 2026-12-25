import assert from "node:assert/strict";
import test from "node:test";
import { editorTimeline } from "../../prod/src/lib/editor-timeline.ts";

const source = { name: "folder/A & B#.mov", duration: 30, fps: 29.97,
  width: 1080, height: 1920, channels: 2, sampleRate: 48000 };
const cuts = [{ start: 1.001, end: 3.003 }, { start: 5.005, end: 6.006 }];

test("legacy XML uses a single source, absolute trims, and linked video and audio", () => {
  const xml = editorTimeline("xml", source, cuts);
  assert.equal(xml.match(/<pathurl>/g)?.length, 6, "OpenShot needs a media path on every clip");
  assert.deepEqual([...new Set(xml.match(/<file id="[^"]+"/g))], ['<file id="file-1"']);
  assert.ok(xml.includes("<pathurl>file://localhost/A%20%26%20B%23.mov</pathurl>"));
  assert.ok(!xml.includes("folder"));
  assert.equal(xml.match(/<clipitem /g)?.length, 6);
  assert.equal(xml.match(/<start>60<\/start><end>90<\/end><in>150<\/in><out>180<\/out>/g)?.length, 3);
  assert.ok(xml.includes("<linkclipref>clip-2-2</linkclipref>"));
  assert.ok(xml.includes("<timebase>30</timebase><ntsc>TRUE</ntsc>"));
});

test("FCPXML retains fractional rates and escaped Unicode names", () => {
  const xml = editorTimeline("fcpxml", { ...source, name: '試合 "A" & <B>.mov' }, cuts);
  assert.ok(xml.includes('frameDuration="1001/30000s" width="1080" height="1920"'));
  assert.ok(xml.includes('name="試合 &quot;A&quot; &amp; &lt;B&gt;.mov"'));
  assert.ok(xml.includes('offset="60060/30000s" start="150150/30000s" duration="30030/30000s"'));
  assert.ok(xml.includes('sequence format="r1" duration="90090/30000s"'));
  assert.ok(xml.includes('audioChannels="2" audioRate="48000"'));
});

test("silent sources and many short cuts preserve the cumulative frame count", () => {
  const silent = { ...source, duration: 3600, fps: 59.94, channels: 0, sampleRate: 0 };
  const ranges = Array.from({ length: 500 }, (_, i) => ({ start: i * 2, end: i * 2 + 0.21 }));
  const xml = editorTimeline("xml", silent, ranges);
  assert.ok(!xml.includes("<audio>"));
  const start = [...xml.matchAll(/<start>(\d+)<\/start>/g)].map(m => Number(m[1]));
  const end = [...xml.matchAll(/<end>(\d+)<\/end>/g)].map(m => Number(m[1]));
  assert.deepEqual(start, [0, ...end.slice(0, -1)]);
  const fcpxml = editorTimeline("fcpxml", silent, ranges);
  assert.ok(!fcpxml.includes("hasAudio"));
  assert.ok(fcpxml.includes('frameDuration="1001/60000s"'));
  assert.ok(fcpxml.includes('sequence format="r1" duration="' + end.at(-1)! * 1001 + '/60000s"'));
});

test("empty, invalid and sub-frame edits cannot silently drop footage", () => {
  for (const format of ["xml", "fcpxml"] as const) {
    assert.throws(() => editorTimeline(format, source, []));
    assert.throws(() => editorTimeline(format, source, [{ start: 1, end: 1.001 }]));
    assert.throws(() => editorTimeline(format, source, [...cuts, ...cuts]));
    assert.throws(() => editorTimeline(format, { ...source, fps: NaN }, cuts));
    assert.throws(() => editorTimeline(format, { ...source, name: "file\u0000.mp4" }, cuts));
  }
});

test("edits span three originals, preserving local frames and gaps on silent tracks", () => {
  const sources = [
    { ...source, name: "A.mp4", duration: 5, fps: 30 },
    { ...source, name: "B.mp4", duration: 5, fps: 60, channels: 0, sampleRate: 0 },
    { ...source, name: "C.mp4", duration: 5, fps: 25, channels: 1, sampleRate: 44100 },
  ];
  const edits = [{ start: 4, end: 11 }, { start: 12, end: 13 }];
  const xml = editorTimeline("xml", sources, edits);
  assert.equal(xml.match(/<clipitem /g)?.length, 8);
  assert.ok(xml.includes("<start>30</start><end>180</end><in>0</in><out>300</out>"));
  assert.ok(xml.includes("<start>210</start><end>240</end><in>50</in><out>75</out>"));
  assert.ok(xml.includes("<linkclipref>clip-3-1</linkclipref><mediatype>audio</mediatype><trackindex>1</trackindex><clipindex>2</clipindex>"));
  assert.ok(!xml.includes("clip-2-1"));
  const fcp = editorTimeline("fcpxml", sources, edits);
  assert.equal(fcp.match(/<asset /g)?.length, 3);
  assert.deepEqual([...fcp.matchAll(/<asset-clip ref="(r\d+)"/g)].map(m => m[1]), ["r2", "r4", "r6", "r6"]);
  assert.ok(fcp.includes('ref="r6" name="C.mp4" offset="210/30s" start="50/25s" duration="30/30s"'));
  const middleOnly = editorTimeline("xml", sources, [{ start: 5, end: 10 }]);
  assert.equal(middleOnly.match(/<clipitem /g)?.length, 1);
  assert.ok(middleOnly.includes('<file id="file-2"><name>B.mp4</name>'));
  assert.ok(!middleOnly.includes("<audio>"));
  for (const format of ["xml", "fcpxml"] as const) {
    assert.throws(() => editorTimeline(format, [source, { ...source, name: "other/a & b#.MOV" }], edits), /unique filename/);
  }
});
