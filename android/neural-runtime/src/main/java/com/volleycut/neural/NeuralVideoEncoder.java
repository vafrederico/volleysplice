package com.volleycut.neural;

import ai.onnxruntime.*;
import android.content.Context;
import android.graphics.Rect;
import android.media.*;
import android.net.Uri;
import android.os.SystemClock;
import com.volleycut.video.AnalysisVideoDecoder;
import com.volleycut.video.BitstreamFrameClassifier;
import com.volleycut.video.DecodedVideoColor;
import com.volleycut.video.Mp4ContainerSource;
import com.volleycut.video.Mp4SampleReader;
import com.volleycut.video.Mp4TrackIndex;
import com.volleycut.video.NativeYuvArea;
import com.volleycut.video.NearestFrameSelection;
import com.volleycut.video.YuvColorConversion;
import org.json.*;
import java.io.*;
import java.nio.*;
import java.nio.file.Files;
import java.util.*;

/** Independent MediaCodec-to-encoder path for cached AV features and bounded fallbacks.
 * Shares pixel preparation with the production asynchronous decoder consumer. */
public class NeuralVideoEncoder {
    /** Optional companion using the same sampled images. Images are borrowed only for the callback. */
    public interface SampleConsumer {
        void begin(long[] presentationUs);
        void accept(Image image, long pts, YuvColorConversion.Profile color) throws IOException;
    }

    private static final int TOKEN_STREAM_BUFFER_BYTES = 65536;
    private static final int DEFAULT_TOKEN_FLOATS = 3840;

    public static JSONObject run(Context context, OrtSession session, OrtEnvironment env, File video, File root,
                          JSONObject spec) throws Exception {
        return run(context, session, env, video, root, spec, () -> false, (fraction, detail) -> {});
    }
    public static JSONObject run(Context context, OrtSession session, OrtEnvironment env, File video, File root,
                          JSONObject spec, java.util.function.BooleanSupplier cancelled,
                          java.util.function.BiConsumer<Double, String> progress) throws Exception {
        return run(context, session, env, video, root, spec, cancelled, progress, null);
    }

    public static JSONObject run(Context context, OrtSession session, OrtEnvironment env, File video, File root,
                          JSONObject spec, java.util.function.BooleanSupplier cancelled,
                          java.util.function.BiConsumer<Double, String> progress, SampleConsumer companion) throws Exception {
        long started = SystemClock.elapsedRealtimeNanos();
        int size = spec.getInt("imageSize");
        double fps = spec.getDouble("sampleFps");
        double seconds = spec.optDouble("seconds", 120);
        double startSeconds = spec.optDouble("startSeconds", 0);
        JSONArray roi = spec.getJSONArray("roi");
        double[] crop = {roi.getDouble(0), roi.getDouble(1), roi.getDouble(2), roi.getDouble(3)};
        MediaExtractor extractor = new MediaExtractor();
        Mp4ContainerSource mp4Source = null;
        Mp4SampleReader mp4Reader = null;
        MediaCodec codec = null;
        Map<String, OnnxTensor> inputs = new LinkedHashMap<>();
        JSONObject report = new JSONObject();
        JSONArray qualityRows = new JSONArray();
        long preparationNs = 0, inferenceNs = 0, samplePlanNs = 0;
        int decoded = 0, sampled = 0;
        JSONArray timestamps = new JSONArray();
        JSONArray colorProfiles = new JSONArray();
        JSONArray pixelHashes = new JSONArray();
        YuvColorConversion.Profile previousColor = null;
        ByteBuffer rgb = ByteBuffer.allocateDirect(3 * size * size * 4).order(ByteOrder.LITTLE_ENDIAN);
        FloatBuffer pixels = rgb.asFloatBuffer();
        FloatBuffer pooling = null;
        float[] preparedPixels = new float[3 * size * size];
        ByteBuffer tokenBytes = ByteBuffer.allocate(DEFAULT_TOKEN_FLOATS * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        FloatBuffer tokenFloats = tokenBytes.asFloatBuffer();
        try (BufferedOutputStream tokens = new BufferedOutputStream(
                new FileOutputStream(new File(root, spec.getString("id") + "-tokens.f32")),
                TOKEN_STREAM_BUFFER_BYTES)) {
            inputs.put("image", OnnxTensor.createTensor(env, rgb, new long[]{1, 3, size, size}, OnnxJavaType.FLOAT));
            if (spec.has("poolWeights")) {
                String filename = spec.getString("poolWeights");
                if (!new File(filename).getName().equals(filename)) throw new IOException("Invalid pool file");
                byte[] raw = Files.readAllBytes(new File(root, filename).toPath());
                ByteBuffer weights = ByteBuffer.allocateDirect(raw.length).order(ByteOrder.LITTLE_ENDIAN);
                weights.put(raw).rewind();
                pooling = weights.asFloatBuffer();
                inputs.put("pool_weights", OnnxTensor.createTensor(env, weights, new long[]{1, 4, 7, 7}, OnnxJavaType.FLOAT));
            }
            if (spec.has("videoUri")) extractor.setDataSource(context, Uri.parse(spec.getString("videoUri")), null);
            else extractor.setDataSource(video.toString());
            MediaFormat format = null;
            for (int i = 0; i < extractor.getTrackCount(); i++) {
                MediaFormat candidate = extractor.getTrackFormat(i);
                String candidateMime = candidate.getString(MediaFormat.KEY_MIME);
                if (candidateMime != null && candidateMime.startsWith("video/")) {
                    format = candidate;
                    extractor.selectTrack(i);
                    break;
                }
            }
            if (format == null) throw new IOException("No video track");
            String mime = format.getString(MediaFormat.KEY_MIME);
            if (!Double.isFinite(fps) || fps <= 0 || !Double.isFinite(startSeconds)
                    || startSeconds < 0 || !Double.isFinite(seconds) || seconds <= startSeconds) {
                throw new IOException("Invalid benchmark sampling window");
            }
            long planStarted = SystemClock.elapsedRealtimeNanos();
            // Scan real packet PTS before decoding. Keeping only a current image
            // cannot select an earlier (closer) frame once it has been released.
            progress.accept(0.0, "Reading image timestamps for the selected model");
            double[] requested = null;
            if (spec.has("requestedTimes")) {
                JSONArray values = spec.getJSONArray("requestedTimes");
                requested = new double[values.length()];
                for (int i = 0; i < requested.length; i++) {
                    requested[i] = values.getDouble(i);
                    if (!Double.isFinite(requested[i]) || requested[i] < startSeconds || requested[i] >= seconds
                            || (i > 0 && requested[i] <= requested[i - 1])) {
                        throw new IOException("Invalid serving image schedule");
                    }
                }
            }
            Uri videoUri = spec.has("videoUri") ? Uri.parse(spec.getString("videoUri")) : null;
            mp4Source = Mp4ContainerSource.tryOpenVideo(context, videoUri, video, mime);
            EmbeddingSamplePlan plan;
            if (mp4Source != null) {
                plan = buildSamplePlanFromTrackIndex(
                        mp4Source.track(), startSeconds, seconds, fps, requested, cancelled);
            } else {
                plan = buildSamplePlan(extractor, startSeconds, seconds, fps, requested, cancelled, progress);
            }
            if (requested != null) {
                if (plan.targetSeconds().length != requested.length) {
                    throw new IOException("Incomplete serving image schedule");
                }
                for (int i = 0; i < requested.length; i++) {
                    if (Math.abs(plan.selectedPresentationUs()[i] / 1e6 - requested[i]) > .25 + 1e-9) {
                        throw new IOException("Serving-side image timing is too sparse");
                    }
                }
            }
            samplePlanNs = SystemClock.elapsedRealtimeNanos() - planStarted;
            if (plan.selectedPresentationUs().length == 0) throw new IOException("No frames in sampling window");
            if (companion != null) companion.begin(plan.selectedPresentationUs());
            Set<Long> materializedPts = new HashSet<>(Math.max(16, plan.selectedPresentationUs().length * 2));
            for (long pts : plan.selectedPresentationUs()) materializedPts.add(pts);

            if (mp4Source != null) {
                mp4Reader = new Mp4SampleReader(mp4Source.channel(), mp4Source.track());
                mp4Reader.seekToSample(plan.startPacketIdx());
            } else {
                extractor.seekTo((long) (startSeconds * 1e6), MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
            }
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
            format.setInteger(MediaFormat.KEY_OPERATING_RATE, 240);
            format.setInteger(MediaFormat.KEY_PRIORITY, 1);
            codec = AnalysisVideoDecoder.create(format);
            report.put("decoder", codec.getName()).put("hardwareDecoder", codec.getCodecInfo().isHardwareAccelerated());
            report.put("pipeline", "nearest actual PTS; sequential MediaCodec; bilinear YUV-to-RGB ROI letterbox; encoder; token readback");
            report.put("frameSelection", "nearest-media-pts-earlier-tie-v1");
            codec.configure(format, null, null, 0);
            AnalysisVideoDecoder.requireConfiguration(codec, format);
            codec.start();
            progress.accept(.05, "Reading images for the selected model: 0/" + plan.selectedPresentationUs().length);
            long lastProgressNs = SystemClock.elapsedRealtimeNanos();
            boolean inputDone = false, outputDone = false;
            int currentPacketIdx = plan.startPacketIdx();
            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
            long deadline = SystemClock.elapsedRealtime() + Math.max(30 * 60 * 1000L, (long) (seconds * 10000));
            while (!outputDone) {
                if (cancelled.getAsBoolean() || Thread.currentThread().isInterrupted()) {
                    throw new IOException("Analysis cancelled");
                }
                if (SystemClock.elapsedRealtime() > deadline) throw new IOException("Video benchmark timed out");
                if (!inputDone) {
                    int index = codec.dequeueInputBuffer(0);
                    if (index >= 0) {
                        ByteBuffer data = codec.getInputBuffer(index);
                        if (data == null) throw new IOException("Video decoder returned no input buffer");
                        int nextPacketIdx = queueNextInputPacket(
                                codec, index, data, mp4Reader, extractor, mime,
                                currentPacketIdx, plan.endPacketIdx(), materializedPts);
                        if (nextPacketIdx < 0) inputDone = true;
                        else currentPacketIdx = nextPacketIdx;
                    }
                }
                int index = codec.dequeueOutputBuffer(info, 1000);
                if (index < 0) continue;
                try {
                    double timestamp = info.presentationTimeUs / 1e6;
                    if (info.size > 0) {
                        decoded++;
                        if (sampled < plan.selectedPresentationUs().length
                                && info.presentationTimeUs == plan.selectedPresentationUs()[sampled]) {
                            long t = SystemClock.elapsedRealtimeNanos();
                            try (android.media.Image image = codec.getOutputImage(index)) {
                                if (image == null) throw new IOException("Decoder did not provide YUV image");
                                AnalysisVideoDecoder.requireOutput(codec.getOutputFormat(index), format);
                                YuvColorConversion.Profile color = DecodedVideoColor.resolve(
                                        codec.getOutputFormat(index), format);
                                if (companion != null) companion.accept(image, info.presentationTimeUs, color);
                                if (!color.equals(previousColor)) {
                                    colorProfiles.put(new JSONObject().put("firstSampleSeconds", timestamp)
                                            .put("standard", color.standard()).put("range", color.range())
                                            .put("standardSource", color.standardSource())
                                            .put("rangeSource", color.rangeSource()));
                                    previousColor = color;
                                }
                                if (spec.optBoolean("dynamicPoolWeights", false) && pooling != null) {
                                    Rect bounds = image.getCropRect();
                                    pooling.rewind();
                                    pooling.put(RegionalPoolWeights.forGeometry(
                                            bounds.width(), bounds.height(), spec.optInt("rotation", 0), crop));
                                }
                                prepare(image, preparedPixels, size, crop, color.conversion(), spec.optInt("rotation", 0));
                                pixels.rewind();
                                pixels.put(preparedPixels);
                                String pixelHash = spec.optBoolean("capturePixelHashes", false) ? pixelHash(rgb) : null;
                                float[] q = spec.optBoolean("quality", false)
                                        ? quality(preparedPixels, size,
                                                orientedBounds(image.getCropRect(), spec.optInt("rotation", 0)), crop)
                                        : null;
                                preparationNs += SystemClock.elapsedRealtimeNanos() - t;
                                t = SystemClock.elapsedRealtimeNanos();
                                try (OrtSession.Result result = session.run(inputs)) {
                                    OnnxTensor output = (OnnxTensor) result.get(0);
                                    FloatBuffer values = output.getFloatBuffer();
                                    int byteCount = values.remaining() * Float.BYTES;
                                    if (tokenBytes.capacity() < byteCount) {
                                        tokenBytes = ByteBuffer.allocate(byteCount).order(ByteOrder.LITTLE_ENDIAN);
                                        tokenFloats = tokenBytes.asFloatBuffer();
                                    }
                                    tokenFloats.clear();
                                    tokenFloats.put(values);
                                    // If a sparse source repeats a selected frame, reuse
                                    // its pixels and tokens while recording each grid offset.
                                    while (sampled < plan.selectedPresentationUs().length
                                            && info.presentationTimeUs == plan.selectedPresentationUs()[sampled]) {
                                        tokens.write(tokenBytes.array(), 0, byteCount);
                                        if (pixelHash != null) pixelHashes.put(pixelHash);
                                        if (q != null) {
                                            q[5] = (float) (timestamp - plan.targetSeconds()[sampled]);
                                            JSONArray row = new JSONArray();
                                            for (float v : q) row.put(v);
                                            qualityRows.put(row);
                                        }
                                        timestamps.put(timestamp);
                                        sampled++;
                                    }
                                }
                                inferenceNs += SystemClock.elapsedRealtimeNanos() - t;
                                long now = SystemClock.elapsedRealtimeNanos();
                                if (now - lastProgressNs >= 250_000_000L
                                        || sampled == plan.selectedPresentationUs().length) {
                                    progress.accept(.05 + .95 * sampled / plan.selectedPresentationUs().length,
                                            "Reading images for the selected model: " + sampled + "/"
                                                    + plan.selectedPresentationUs().length
                                                    + " (" + Math.round(100.0 * sampled / plan.selectedPresentationUs().length) + "%)");
                                    lastProgressNs = now;
                                }
                            }
                        }
                        if (sampled == plan.selectedPresentationUs().length) outputDone = true;
                    }
                    if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) outputDone = true;
                } finally {
                    codec.releaseOutputBuffer(index, false);
                }
            }
            if (sampled != plan.selectedPresentationUs().length) {
                throw new IOException("Decoder produced " + sampled + " of "
                        + plan.selectedPresentationUs().length + " planned encoder frames");
            }
        } finally {
            if (codec != null) {
                try { codec.stop(); } finally { codec.release(); }
            }
            if (mp4Reader != null) {
                try { mp4Reader.close(); } catch (IOException ignored) {}
            }
            if (mp4Source != null) {
                try { mp4Source.close(); } catch (IOException ignored) {}
            }
            extractor.release();
            for (OnnxTensor input : inputs.values()) input.close();
        }
        double totalMs = (SystemClock.elapsedRealtimeNanos() - started) / 1e6;
        return report.put("sampleCount", sampled).put("decodedFrames", decoded).put("sampleTimestamps", timestamps)
                .put("quality", qualityRows).put("decodedColorProfiles", colorProfiles).put("pixelHashes", pixelHashes)
                .put("seconds", seconds).put("startSeconds", startSeconds).put("sampleFps", fps)
                .put("prepareMs", preparationNs / 1e6).put("samplePlanMs", samplePlanNs / 1e6)
                .put("encoderAndReadbackMs", inferenceNs / 1e6).put("totalMs", totalMs)
                .put("decodeAndOtherMs", totalMs - (preparationNs + inferenceNs) / 1e6)
                .put("tokens", spec.getString("id") + "-tokens.f32")
                .put("parityStatus", "Nearest actual PTS with earlier ties; native pixel conversion requires separate parity evaluation");
    }

    private static int queueNextInputPacket(
            MediaCodec codec,
            int index,
            ByteBuffer data,
            Mp4SampleReader mp4Reader,
            MediaExtractor extractor,
            String mime,
            int currentPacketIdx,
            int endPacketIdx,
            Set<Long> materializedPts
    ) throws IOException {
        while (true) {
            if (currentPacketIdx >= endPacketIdx || (mp4Reader != null && mp4Reader.sampleIndex() < 0)) {
                codec.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                return -1;
            }
            long pts;
            int count;
            boolean needed;
            if (mp4Reader != null) {
                pts = mp4Reader.sampleTimeUs();
                needed = materializedPts.contains(pts);
                if (!needed && !mp4Reader.isSyncSample()
                        && mp4Reader.isCurrentSampleDisposableNonReference(mime)) {
                    mp4Reader.advance();
                    currentPacketIdx++;
                    continue;
                }
                data.clear();
                count = mp4Reader.readSampleData(data, 0);
                if (count < 0) {
                    codec.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                    return -1;
                }
                mp4Reader.advance();
            } else {
                data.clear();
                count = extractor.readSampleData(data, 0);
                if (count < 0) {
                    codec.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                    return -1;
                }
                pts = extractor.getSampleTime();
                int extractorFlags = extractor.getSampleFlags();
                needed = materializedPts.contains(pts);
                extractor.advance();
                if (!needed && (extractorFlags & MediaExtractor.SAMPLE_FLAG_SYNC) == 0
                        && BitstreamFrameClassifier.isNonReferenceAnnexB(mime, data, 0, count)) {
                    currentPacketIdx++;
                    continue;
                }
            }
            codec.queueInputBuffer(index, 0, count, pts, needed ? 0 : MediaCodec.BUFFER_FLAG_DECODE_ONLY);
            return currentPacketIdx + 1;
        }
    }

    record EmbeddingSamplePlan(
            long[] selectedPresentationUs,
            double[] targetSeconds,
            int startPacketIdx,
            int endPacketIdx
    ) {}

    static EmbeddingSamplePlan buildSamplePlanFromTrackIndex(
            Mp4TrackIndex.TrackIndex track,
            double start,
            double end,
            double fps,
            double[] requested,
            java.util.function.BooleanSupplier cancelled
    ) throws IOException {
        if (cancelled.getAsBoolean() || Thread.currentThread().isInterrupted()) {
            throw new IOException("Analysis cancelled");
        }
        long[] allPts = track.presentationUs();
        int startPacketIdx = track.findPreviousSyncIndex((long) (start * 1e6));
        ArrayList<Long> presentationUs = new ArrayList<>();
        int trailingPackets = 0;
        int scanEnd = startPacketIdx;
        double endUs = end * 1e6;
        for (int i = startPacketIdx; i < allPts.length; i++) {
            long pts = allPts[i];
            scanEnd = i + 1;
            if (pts < endUs) presentationUs.add(pts);
            if (trailingPackets > 0 || pts >= endUs) trailingPackets++;
            if (trailingPackets >= 64) break;
        }
        return finalizeEmbeddingPlan(allPts, startPacketIdx, scanEnd, presentationUs, start, end, fps, requested);
    }

    private static EmbeddingSamplePlan buildSamplePlan(
            MediaExtractor extractor, double start, double end, double fps, double[] requested,
            java.util.function.BooleanSupplier cancelled, java.util.function.BiConsumer<Double, String> progress
    ) throws IOException {
        extractor.seekTo((long) (start * 1e6), MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
        ArrayList<Long> presentationUs = new ArrayList<>();
        ArrayList<Long> decodeOrderPts = new ArrayList<>();
        int trailingPackets = 0;
        long lastProgressNs = SystemClock.elapsedRealtimeNanos();
        double furthestSeconds = start;
        while (extractor.getSampleTime() >= 0) {
            if (cancelled.getAsBoolean() || Thread.currentThread().isInterrupted()) {
                throw new IOException("Analysis cancelled");
            }
            long pts = extractor.getSampleTime();
            furthestSeconds = Math.max(furthestSeconds, Math.min(end, pts / 1e6));
            long now = SystemClock.elapsedRealtimeNanos();
            if (now - lastProgressNs >= 250_000_000L) {
                double fraction = (furthestSeconds - start) / (end - start);
                progress.accept(.05 * fraction,
                        "Reading image timestamps for the selected model: " + Math.round(100 * fraction) + "%");
                lastProgressNs = now;
            }
            decodeOrderPts.add(pts);
            if (pts < end * 1e6) presentationUs.add(pts);
            if (trailingPackets > 0 || pts >= end * 1e6) trailingPackets++;
            if (trailingPackets >= 64 || !extractor.advance()) break;
        }
        long[] decodeArr = new long[decodeOrderPts.size()];
        for (int i = 0; i < decodeArr.length; i++) decodeArr[i] = decodeOrderPts.get(i);
        return finalizeEmbeddingPlan(decodeArr, 0, decodeArr.length, presentationUs, start, end, fps, requested);
    }

    private static EmbeddingSamplePlan finalizeEmbeddingPlan(
            long[] decodeOrderPts, int startIdx, int scanEnd, ArrayList<Long> presentationUs,
            double start, double end, double fps, double[] requested
    ) {
        long[] sorted = new long[presentationUs.size()];
        for (int i = 0; i < sorted.length; i++) sorted[i] = presentationUs.get(i);
        Arrays.sort(sorted);
        int count = requested == null ? (int) Math.ceil((end - start) * fps - 1e-9) : requested.length;
        double[] targets = requested == null ? new double[count] : requested;
        if (requested == null) {
            for (int i = 0; i < count; i++) targets[i] = start + i / fps;
        }
        long[] selected = NearestFrameSelection.select(sorted, targets, end);
        int endPacketIdx = scanEnd;
        if (selected.length > 0) {
            HashSet<Long> needed = new HashSet<>(Math.max(16, selected.length * 2));
            for (long pts : selected) needed.add(pts);
            int lastIdx = startIdx;
            for (int i = startIdx; i < scanEnd; i++) {
                if (needed.contains(decodeOrderPts[i])) lastIdx = i + 1;
            }
            if (lastIdx > startIdx) endPacketIdx = lastIdx;
        }
        return new EmbeddingSamplePlan(selected, Arrays.copyOf(targets, selected.length), startIdx, endPacketIdx);
    }

    private record LetterboxRoi(int x0, int y0, int width, int height, int rw, int rh, int left, int top) {
        static LetterboxRoi of(Rect bounds, double[] roi, int size) {
            int x0 = bounds.left + (int) Math.round(roi[0] * bounds.width());
            int y0 = bounds.top + (int) Math.round(roi[1] * bounds.height());
            int width = (int) Math.round(roi[2] * bounds.width());
            int height = (int) Math.round(roi[3] * bounds.height());
            double scale = Math.min((double) size / width, (double) size / height);
            int rw = (int) Math.round(width * scale);
            int rh = (int) Math.round(height * scale);
            return new LetterboxRoi(x0, y0, width, height, rw, rh, (size - rw) / 2, (size - rh) / 2);
        }
    }

    public static float[] quality(float[] chw, int size, Rect bounds, double[] roi) {
        LetterboxRoi box = LetterboxRoi.of(bounds, roi, size);
        if (NativeYuvArea.AVAILABLE && size > 0 && box.rw > 0 && box.rh > 0
                && box.left >= 0 && box.top >= 0 && box.left + box.rw <= size && box.top + box.rh <= size
                && chw != null && chw.length >= 3 * size * size) {
            float[] out = new float[6];
            NativeYuvArea.neuralQuality(chw, size, box.left, box.top, box.rw, box.rh, out);
            return out;
        }
        return qualityJava(chw, size, bounds, roi);
    }

    /** Portable Java fallback and exact parity reference for {@link #quality}. */
    public static float[] qualityJava(float[] chw, int size, Rect bounds, double[] roi) {
        LetterboxRoi box = LetterboxRoi.of(bounds, roi, size);
        int w = box.rw, h = box.rh, left = box.left, top = box.top, n = w * h, plane = size * size;
        float[] gray = new float[n];
        double sum = 0, squares = 0, clipped = 0;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int i = (y + top) * size + x + left;
            int r = Math.round((chw[i] * .229f + .485f) * 255), g = Math.round((chw[plane + i] * .224f + .456f) * 255), b = Math.round((chw[2 * plane + i] * .225f + .406f) * 255);
            float v = Math.round(.299 * r + .587 * g + .114 * b) / 255f;
            gray[y * w + x] = v;
            sum += v;
            squares += v * v;
            if (v <= 2 / 255f || v >= 253 / 255f) clipped++;
        }
        double lapSum = 0, lapSquares = 0;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int xl = x == 0 ? Math.min(1, w - 1) : x - 1, xr = x == w - 1 ? Math.max(0, w - 2) : x + 1;
            int yu = y == 0 ? Math.min(1, h - 1) : y - 1, yd = y == h - 1 ? Math.max(0, h - 2) : y + 1;
            double v = gray[y * w + xl] + gray[y * w + xr] + gray[yu * w + x] + gray[yd * w + x] - 4 * gray[y * w + x];
            lapSum += v;
            lapSquares += v * v;
        }
        return new float[]{(float) n / plane, (float) (sum / n), (float) Math.sqrt(Math.max(0, squares / n - sum * sum / n / n)),
                (float) Math.max(0, lapSquares / n - lapSum * lapSum / n / n), (float) (clipped / n), 0};
    }

    public static Rect orientedBounds(Rect bounds, int rotation) {
        return rotation == 90 || rotation == 270 ? new Rect(0, 0, bounds.height(), bounds.width()) : new Rect(0, 0, bounds.width(), bounds.height());
    }
    public static void prepare(Image image, float[] output, int size, double[] roi, YuvColorConversion color, int rotation) {
        if (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270) throw new IllegalArgumentException("Unsupported rotation");
        if (NativeYuvArea.AVAILABLE) {
            Image.Plane[] sourcePlanes = image.getPlanes();
            if (sourcePlanes.length >= 3) {
                ByteBuffer yBuf = sourcePlanes[0].getBuffer();
                ByteBuffer uBuf = sourcePlanes[1].getBuffer();
                ByteBuffer vBuf = sourcePlanes[2].getBuffer();
                if (yBuf.isDirect() && uBuf.isDirect() && vBuf.isDirect()) {
                    Rect sourceBounds = image.getCropRect();
                    LetterboxRoi box = LetterboxRoi.of(orientedBounds(sourceBounds, rotation), roi, size);
                    int[] geometry = {
                            sourceBounds.left, sourceBounds.top, sourceBounds.width(), sourceBounds.height(),
                            box.x0, box.y0, box.width, box.height, box.rw, box.rh, box.left, box.top, size, rotation
                    };
                    NativeYuvArea.neuralPrepare(
                            yBuf, sourcePlanes[0].getRowStride(), sourcePlanes[0].getPixelStride(),
                            yBuf.position(), yBuf.limit(),
                            uBuf, sourcePlanes[1].getRowStride(), sourcePlanes[1].getPixelStride(),
                            uBuf.position(), uBuf.limit(),
                            vBuf, sourcePlanes[2].getRowStride(), sourcePlanes[2].getPixelStride(),
                            vBuf.position(), vBuf.limit(),
                            geometry, color.nativeTables(), output);
                    return;
                }
            }
        }
        prepareJava(image, output, size, roi, color, rotation);
    }

    /** Portable Java fallback and exact parity reference for {@link #prepare}. */
    public static void prepareJava(Image image, float[] output, int size, double[] roi, YuvColorConversion color, int rotation) {
        if (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270) throw new IllegalArgumentException("Unsupported rotation");
        Rect sourceBounds = image.getCropRect();
        LetterboxRoi box = LetterboxRoi.of(orientedBounds(sourceBounds, rotation), roi, size);
        int x0 = box.x0, y0 = box.y0, width = box.width, height = box.height, rw = box.rw, rh = box.rh, left = box.left, top = box.top;
        Image.Plane[] sourcePlanes = image.getPlanes();
        PlaneData[] planes = new PlaneData[sourcePlanes.length];
        for (int i = 0; i < planes.length; i++) {
            Image.Plane p = sourcePlanes[i];
            ByteBuffer buffer = p.getBuffer().duplicate();
            byte[] bytes = new byte[buffer.remaining()];
            buffer.get(bytes);
            planes[i] = new PlaneData(bytes, p.getRowStride(), p.getPixelStride());
        }
        float[] mean = {.485f, .456f, .406f}, std = {.229f, .224f, .225f};
        for (int y = 0; y < size; y++) for (int x = 0; x < size; x++) {
            boolean inside = x >= left && x < left + rw && y >= top && y < top + rh;
            int a = 0, b = 0, c = 0, d = 0;
            float dx = 0, dy = 0;
            if (inside) {
                double sx = Math.max(0, Math.min(width - 1, (x - left + .5) * width / rw - .5));
                double sy = Math.max(0, Math.min(height - 1, (y - top + .5) * height / rh - .5));
                int ix = (int) sx, iy = (int) sy;
                dx = (float) (sx - ix);
                dy = (float) (sy - iy);
                a = orientedColor(planes, x0 + ix, y0 + iy, color, sourceBounds, rotation);
                b = orientedColor(planes, x0 + Math.min(width - 1, ix + 1), y0 + iy, color, sourceBounds, rotation);
                c = orientedColor(planes, x0 + ix, y0 + Math.min(height - 1, iy + 1), color, sourceBounds, rotation);
                d = orientedColor(planes, x0 + Math.min(width - 1, ix + 1), y0 + Math.min(height - 1, iy + 1), color, sourceBounds, rotation);
            }
            for (int channel = 0; channel < 3; channel++) {
                int shift = 16 - channel * 8;
                float value = inside ? (((a >> shift) & 255) * (1 - dx) * (1 - dy) + ((b >> shift) & 255) * dx * (1 - dy) + ((c >> shift) & 255) * (1 - dx) * dy + ((d >> shift) & 255) * dx * dy) : 0;
                output[channel * size * size + y * size + x] = (value / 255 - mean[channel]) / std[channel];
            }
        }
    }
    private record PlaneData(byte[] values, int rowStride, int pixelStride) {}
    public static String pixelHash(ByteBuffer pixels) throws java.security.NoSuchAlgorithmException {
        java.security.MessageDigest digest = java.security.MessageDigest.getInstance("SHA-256");
        ByteBuffer copy = pixels.duplicate();
        copy.clear();
        digest.update(copy);
        StringBuilder hex = new StringBuilder();
        for (byte value : digest.digest()) hex.append(String.format(java.util.Locale.ROOT, "%02x", value & 255));
        return hex.toString();
    }
    private static int orientedColor(PlaneData[] planes, int x, int y, YuvColorConversion color, Rect bounds, int rotation) {
        int sx = x, sy = y;
        if (rotation == 90) { sx = y; sy = bounds.height() - 1 - x; }
        else if (rotation == 180) { sx = bounds.width() - 1 - x; sy = bounds.height() - 1 - y; }
        else if (rotation == 270) { sx = bounds.width() - 1 - y; sy = x; }
        return color(planes, bounds.left + sx, bounds.top + sy, color);
    }
    private static int color(PlaneData[] planes, int x, int y, YuvColorConversion color) {
        return color.rgb(sample(planes[0], x, y), sample(planes[1], x / 2, y / 2), sample(planes[2], x / 2, y / 2));
    }
    private static int sample(PlaneData p, int x, int y) { return p.values[y * p.rowStride + x * p.pixelStride] & 255; }
}
