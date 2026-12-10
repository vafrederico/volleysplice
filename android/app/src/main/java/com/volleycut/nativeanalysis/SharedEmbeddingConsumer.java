package com.volleycut.nativeanalysis;

import ai.onnxruntime.*;
import android.media.Image;
import com.volleycut.neural.NeuralVideoEncoder;
import com.volleycut.neural.RegionalPoolWeights;
import com.volleycut.video.EmbeddingFrameRequests;
import com.volleycut.video.YuvColorConversion;
import java.io.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.StandardOpenOption;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BooleanSupplier;
import org.json.*;

/** Original YUV -> exact existing neural pixels -> bounded encoder worker. */
final class SharedEmbeddingConsumer implements SharedVideoFrameConsumer {
    private static final int QUEUE_CAPACITY = 8;
    private static final int DEFAULT_TOKEN_FLOATS = 3840;

    private record Job(
            float[] pixels,
            float[] quality,
            long pts,
            int first,
            int end,
            float[] pooling,
            YuvColorConversion.Profile color,
            boolean indexed
    ) {}

    private static final Job END = new Job(null, null, 0, 0, 0, null, null, false);

    private final File root, encoderFile, poolFile;
    private final double startSeconds;
    private final int rotation;
    private final boolean dynamicPoolWeights;
    private final String prefix, id;
    private final double seconds;
    private final double[] roi;
    private final boolean captureHashes;
    private final BooleanSupplier cancelled;
    private final ArrayBlockingQueue<float[]> free = new ArrayBlockingQueue<>(QUEUE_CAPACITY);
    private final ArrayBlockingQueue<Job> jobs = new ArrayBlockingQueue<>(QUEUE_CAPACITY);
    private final AtomicReference<Throwable> failure = new AtomicReference<>();
    private final AtomicLong prepareNs = new AtomicLong();
    private final AtomicLong waitNs = new AtomicLong();
    private final AtomicInteger submitted = new AtomicInteger();
    private final AtomicInteger uniqueImages = new AtomicInteger();
    private final long started = System.nanoTime();
    private long inferenceNs, loadNs, hashNs;
    private EmbeddingFrameRequests.Plan sampling;
    private IndexedAssembler assembler;
    private Set<Long> wanted = Set.of();
    private Thread worker;
    private volatile boolean closing;
    private boolean finished;
    private final JSONObject report = new JSONObject();

    SharedEmbeddingConsumer(File root, String prefix, String id, double seconds,
            double[] roi, boolean captureHashes, BooleanSupplier cancelled) {
        this(root, prefix, id, 0, seconds, roi, 0, captureHashes, cancelled,
                new File(root, prefix + "-encoder-fp32.onnx"),
                new File(root, prefix + "-encoder-pool_weights.f32"), false);
    }

    SharedEmbeddingConsumer(File root, String prefix, String id, double startSeconds, double seconds,
            double[] roi, int rotation, boolean captureHashes, BooleanSupplier cancelled,
            File encoderFile, File poolFile, boolean dynamicPoolWeights) {
        this.root = root;
        this.prefix = prefix;
        this.id = id;
        this.seconds = seconds;
        this.startSeconds = startSeconds;
        this.rotation = rotation;
        this.encoderFile = encoderFile;
        this.poolFile = poolFile;
        this.dynamicPoolWeights = dynamicPoolWeights;
        this.roi = roi.clone();
        this.captureHashes = captureHashes;
        this.cancelled = cancelled;
        for (int i = 0; i < QUEUE_CAPACITY; i++) free.add(new float[3 * 224 * 224]);
    }

    @Override
    public Set<Long> plan(long[] source, String decoderName, boolean hardware) throws IOException {
        if (worker != null) throw new IOException("Shared encoder already planned");
        sampling = EmbeddingFrameRequests.create(source, startSeconds, seconds, 2);
        if (sampling.selectedPresentationUs().length == 0) throw new IOException("No shared encoder frames");
        assembler = new IndexedAssembler(
                sampling.targetSeconds(),
                captureHashes
        );
        Set<Long> selected = new HashSet<>();
        for (long pts : sampling.selectedPresentationUs()) selected.add(pts);
        wanted = Set.copyOf(selected);
        try {
            report.put("decoder", decoderName).put("hardwareDecoder", hardware);
        } catch (JSONException error) {
            throw new IOException(error);
        }
        worker = new Thread(this::encode, "Shared-MobileNet-Encoder");
        worker.start();
        return wanted;
    }

    @Override
    public boolean supportsParallelIndexed() {
        return true;
    }

    @Override
    public long[] plannedPresentationUs() {
        return sampling == null ? null : sampling.selectedPresentationUs();
    }

    @Override
    public boolean wants(long pts) {
        // A codec can emit duplicate PTS. Once all rows for that PTS were
        // submitted, match the standalone sampler and ignore later duplicates.
        int current = submitted.get();
        return sampling != null && current < sampling.selectedPresentationUs().length
                && sampling.selectedPresentationUs()[current] == pts;
    }

    private void check() throws IOException {
        if (failure.get() != null) throw new IOException("Shared encoder failed", failure.get());
        if (closing || cancelled.getAsBoolean()) throw new IOException("Shared encoder cancelled");
    }

    @Override
    public void accept(Image image, long pts, YuvColorConversion.Profile color) throws IOException {
        check();
        int first = submitted.get();
        if (sampling == null || first >= sampling.selectedPresentationUs().length
                || sampling.selectedPresentationUs()[first] != pts) {
            throw new IOException("Unexpected shared frame PTS");
        }
        int end = first + 1;
        while (end < sampling.selectedPresentationUs().length
                && sampling.selectedPresentationUs()[end] == pts) {
            end++;
        }
        submitRange(first, end, image, pts, color, false);
    }

    @Override
    public void acceptIndexed(int first, int end, Image image, long pts,
            YuvColorConversion.Profile color) throws IOException {
        check();
        if (sampling == null || first < 0 || end <= first
                || end > sampling.selectedPresentationUs().length
                || sampling.selectedPresentationUs()[first] != pts
                || sampling.selectedPresentationUs()[end - 1] != pts) {
            throw new IOException("Unexpected indexed shared frame range [" + first + ", " + end + ")");
        }
        submitRange(first, end, image, pts, color, true);
    }

    private void submitRange(int first, int end, Image image, long pts,
            YuvColorConversion.Profile color, boolean indexed) throws IOException {
        float[] pixels = null;
        try {
            long start = System.nanoTime();
            while (pixels == null) {
                check();
                pixels = free.poll(20, TimeUnit.MILLISECONDS);
            }
            waitNs.addAndGet(System.nanoTime() - start);
            start = System.nanoTime();
            NeuralVideoEncoder.prepare(image, pixels, 224, roi, color.conversion(), rotation);
            float[] q = NeuralVideoEncoder.quality(
                    pixels, 224, NeuralVideoEncoder.orientedBounds(image.getCropRect(), rotation), roi);
            prepareNs.addAndGet(System.nanoTime() - start);
            float[] pool = dynamicPoolWeights
                    ? RegionalPoolWeights.forGeometry(
                            image.getCropRect().width(), image.getCropRect().height(), rotation, roi)
                    : null;
            Job job = new Job(pixels, q, pts, first, end, pool, color, indexed);
            while (!jobs.offer(job, 20, TimeUnit.MILLISECONDS)) check();
            pixels = null;
            submitted.addAndGet(end - first);
            uniqueImages.incrementAndGet();
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            throw new IOException(error);
        } finally {
            if (pixels != null) free.offer(pixels);
        }
    }

    private void encode() {
        Map<String, OnnxTensor> inputs = new LinkedHashMap<>();
        // Use 1 intra-op thread during shared decoding so MobileNetV3 runs concurrently in the
        // background without competing with parallel video chunk decoders and speculative audio.
        try (OrtSession.SessionOptions options = NeuralRallyPipeline.createSessionOptions(1)) {
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            long start = System.nanoTime();
            File tokensFile = new File(root, id + "-tokens.f32");
            try (OrtSession encoder = env.createSession(encoderFile.toString(), options);
                 FileChannel tokenChannel = FileChannel.open(
                         tokensFile.toPath(),
                         StandardOpenOption.CREATE,
                         StandardOpenOption.WRITE,
                         StandardOpenOption.TRUNCATE_EXISTING)) {
                ByteBuffer rgb = ByteBuffer.allocateDirect(3 * 224 * 224 * 4).order(ByteOrder.LITTLE_ENDIAN);
                FloatBuffer imageFloats = rgb.asFloatBuffer();
                inputs.put("image", OnnxTensor.createTensor(env, rgb, new long[]{1, 3, 224, 224}, OnnxJavaType.FLOAT));
                byte[] raw = Files.readAllBytes(poolFile.toPath());
                if (raw.length != 196 * 4) throw new IOException("Unexpected pooling shape");
                ByteBuffer weights = ByteBuffer.allocateDirect(raw.length).order(ByteOrder.LITTLE_ENDIAN);
                weights.put(raw).rewind();
                FloatBuffer weightFloats = weights.asFloatBuffer();
                inputs.put("pool_weights", OnnxTensor.createTensor(env, weights, new long[]{1, 4, 7, 7}, OnnxJavaType.FLOAT));
                ByteBuffer tokenBytes = ByteBuffer.allocate(DEFAULT_TOKEN_FLOATS * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
                FloatBuffer tokenFloats = tokenBytes.asFloatBuffer();
                loadNs = System.nanoTime() - start;
                while (true) {
                    check();
                    Job job = jobs.poll(20, TimeUnit.MILLISECONDS);
                    if (job == null) continue;
                    if (job == END) break;
                    try {
                        imageFloats.rewind();
                        imageFloats.put(job.pixels());
                        if (job.pooling() != null) {
                            weightFloats.rewind();
                            weightFloats.put(job.pooling());
                        }
                        String hash = null;
                        if (captureHashes) {
                            start = System.nanoTime();
                            hash = NeuralVideoEncoder.pixelHash(rgb);
                            hashNs += System.nanoTime() - start;
                        }
                        start = System.nanoTime();
                        try (OrtSession.Result result = encoder.run(inputs)) {
                            FloatBuffer values = ((OnnxTensor) result.get(0)).getFloatBuffer();
                            int byteCount = values.remaining() * Float.BYTES;
                            if (tokenBytes.capacity() < byteCount) {
                                tokenBytes = ByteBuffer.allocate(byteCount).order(ByteOrder.LITTLE_ENDIAN);
                                tokenFloats = tokenBytes.asFloatBuffer();
                            }
                            tokenFloats.clear();
                            tokenFloats.put(values);
                            assembler.recordEncoded(
                                    tokenChannel,
                                    tokenBytes,
                                    byteCount,
                                    job.first(),
                                    job.end(),
                                    job.pts(),
                                    job.quality(),
                                    hash,
                                    job.color(),
                                    job.indexed()
                            );
                        }
                        inferenceNs += System.nanoTime() - start;
                    } finally {
                        free.put(job.pixels());
                    }
                }
            }
        } catch (Throwable error) {
            failure.compareAndSet(null, error);
        } finally {
            for (OnnxTensor tensor : inputs.values()) tensor.close();
        }
    }

    @Override
    public void finish() throws IOException {
        if (finished) return;
        if (worker == null) throw new IOException("Shared encoder not planned");
        try {
            while (!jobs.offer(END, 20, TimeUnit.MILLISECONDS)) check();
            while (worker.isAlive()) {
                check();
                worker.join(20);
            }
            check();
            int totalExpected = sampling.selectedPresentationUs().length;
            if (assembler.sampledCount() != totalExpected || submitted.get() != totalExpected) {
                throw new IOException("Incomplete shared embeddings");
            }
            AssembledMetadata metadata = assembler.buildMetadata();
            report.put("sampleCount", assembler.sampledCount())
                    .put("sampleTimestamps", metadata.timestamps())
                    .put("quality", metadata.qualities())
                    .put("pixelHashes", metadata.hashes())
                    .put("decodedColorProfiles", metadata.colorProfiles())
                    .put("seconds", seconds).put("startSeconds", startSeconds).put("sampleFps", 2)
                    .put("prepareMs", prepareNs.get() / 1e6).put("encoderAndReadbackMs", inferenceNs / 1e6)
                    .put("encoderLoadMs", loadNs / 1e6).put("queueBackpressureMs", waitNs.get() / 1e6)
                    .put("pixelHashMs", hashNs / 1e6).put("samplePlanMs", 0)
                    .put("totalMs", (System.nanoTime() - started) / 1e6)
                    .put("uniqueSelectedImages", uniqueImages.get()).put("bufferCount", QUEUE_CAPACITY)
                    .put("preparedBufferBytes", QUEUE_CAPACITY * 3 * 224 * 224 * 4)
                    .put("tokens", id + "-tokens.f32").put("frameSelection", "nearest-media-pts-earlier-tie-v1")
                    .put("sharedDecoding", true)
                    .put("timingScope", "Nested concurrent work inside AV video stage; do not add totalMs again")
                    .put("pipeline", "shared AV timestamp inventory and async decode-only; original YUV -> existing neural letterbox; bounded encoder worker");
            finished = true;
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            throw new IOException(error);
        } catch (JSONException error) {
            throw new IOException(error);
        }
    }

    JSONObject report() throws IOException {
        if (!finished || failure.get() != null) {
            throw new IOException("Shared embeddings not complete", failure.get());
        }
        return report;
    }

    @Override
    public void close() throws IOException {
        closing = true;
        if (worker != null && worker.isAlive()) {
            worker.interrupt();
            boolean interrupted = false;
            while (worker.isAlive()) {
                try {
                    worker.join(100);
                } catch (InterruptedException error) {
                    interrupted = true;
                }
            }
            if (interrupted) Thread.currentThread().interrupt();
        }
        jobs.clear();
        free.clear();
    }

    record AssembledMetadata(
            JSONArray timestamps,
            JSONArray qualities,
            JSONArray hashes,
            JSONArray colorProfiles
    ) {}

    /**
     * Positional token writer and ordered metadata assembler that guarantees byte-exact
     * {@code tokens.f32} and JSON output regardless of chunk arrival order.
     */
    static final class IndexedAssembler {
        private final double[] targetSeconds;
        private final boolean captureHashes;
        private final double[] timestampsArr;
        private final float[][] qualitiesArr;
        private final String[] hashesArr;
        private final YuvColorConversion.Profile[] colorsArr;
        private final boolean[] writtenArr;
        private int sampled;
        private int expectedByteCount = -1;

        IndexedAssembler(double[] targetSeconds, boolean captureHashes) {
            this.targetSeconds = targetSeconds;
            this.captureHashes = captureHashes;
            int n = targetSeconds.length;
            this.timestampsArr = new double[n];
            this.qualitiesArr = new float[n][];
            this.hashesArr = captureHashes ? new String[n] : null;
            this.colorsArr = new YuvColorConversion.Profile[n];
            this.writtenArr = new boolean[n];
        }

        void recordEncoded(
                FileChannel tokenChannel,
                ByteBuffer tokenBytes,
                int byteCount,
                int first,
                int end,
                long pts,
                float[] quality,
                String hash,
                YuvColorConversion.Profile color,
                boolean indexed
        ) throws IOException {
            if (expectedByteCount < 0) {
                expectedByteCount = byteCount;
            } else if (expectedByteCount != byteCount) {
                throw new IOException("Inconsistent shared token byte count: " + byteCount
                        + " vs " + expectedByteCount);
            }
            ByteBuffer slice = tokenBytes.duplicate();
            for (int i = first; i < end; i++) {
                if (!indexed && sampled != i) {
                    throw new IOException("Shared tokens out of order");
                }
                if (i < 0 || i >= targetSeconds.length) {
                    throw new IOException("Shared token index out of range: " + i);
                }
                if (writtenArr[i]) {
                    throw new IOException("Duplicate shared token index " + i);
                }
                slice.position(0);
                slice.limit(byteCount);
                long filePos = (long) i * byteCount;
                while (slice.hasRemaining()) {
                    int written = tokenChannel.write(slice, filePos);
                    if (written <= 0) {
                        throw new IOException("Short write to shared token file at offset " + filePos);
                    }
                    filePos += written;
                }
                float[] q = quality.clone();
                q[5] = (float) (pts / 1e6 - targetSeconds[i]);
                qualitiesArr[i] = q;
                timestampsArr[i] = pts / 1e6;
                if (captureHashes && hash != null) {
                    hashesArr[i] = hash;
                }
                colorsArr[i] = color;
                writtenArr[i] = true;
                sampled++;
            }
        }

        int sampledCount() {
            return sampled;
        }

        AssembledMetadata buildMetadata() throws IOException, JSONException {
            int n = targetSeconds.length;
            if (sampled != n) {
                throw new IOException("Incomplete shared embeddings: " + sampled + " of " + n);
            }
            JSONArray timestamps = new JSONArray();
            JSONArray qualities = new JSONArray();
            JSONArray hashes = new JSONArray();
            JSONArray colorProfiles = new JSONArray();
            YuvColorConversion.Profile previousColor = null;
            for (int i = 0; i < n; i++) {
                if (!writtenArr[i]) {
                    throw new IOException("Missing shared embedding at index " + i);
                }
                timestamps.put(timestampsArr[i]);
                JSONArray quality = new JSONArray();
                for (float v : qualitiesArr[i]) quality.put(v);
                qualities.put(quality);
                if (captureHashes && hashesArr[i] != null) {
                    hashes.put(hashesArr[i]);
                }
                YuvColorConversion.Profile color = colorsArr[i];
                if (color != null && !color.equals(previousColor)) {
                    colorProfiles.put(new JSONObject()
                            .put("firstSampleSeconds", timestampsArr[i])
                            .put("standard", color.standard())
                            .put("range", color.range())
                            .put("standardSource", color.standardSource())
                            .put("rangeSource", color.rangeSource()));
                    previousColor = color;
                }
            }
            return new AssembledMetadata(timestamps, qualities, hashes, colorProfiles);
        }
    }
}
