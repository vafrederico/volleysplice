import java.security.MessageDigest
import groovy.json.JsonSlurper

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

val targetAbis = providers.gradleProperty("volleycut.abis")
    .orElse("arm64-v8a")
    .get()
    .split(',')
    .map(String::trim)
    .distinct()
check(targetAbis.isNotEmpty() && targetAbis.all { it in setOf("arm64-v8a", "x86_64") }) {
    "volleycut.abis must be a comma-separated list containing only arm64-v8a or x86_64"
}

// Resolve generated ProGuard inputs against the redirected directory too.
// getDefaultProguardFile captures this location while configuring android below.
providers.environmentVariable("VOLLEYCUT_BENCH_BUILD_DIR").orNull?.let {
    layout.buildDirectory.set(file(it).resolveSibling("pipeline-build"))
}

android {
    namespace = "com.volleycut.nativeanalysis"
    compileSdk = providers.gradleProperty("volleycut.compileSdk").orElse("37").get().toInt()
    ndkVersion = "29.0.14206865"

    externalNativeBuild {
        ndkBuild {
            path = file("src/main/jni/Android.mk")
            providers.environmentVariable("VOLLEYCUT_BENCH_BUILD_DIR").orNull?.let {
                buildStagingDirectory = file(it).resolveSibling("native-staging")
            }
        }
    }

    defaultConfig {
        applicationId = "com.volleycut.nativeanalysis"
        // Media processing uses the modern foreground-service timeout callback.
        // Android 14 is the minimum supported platform for the release build.
        minSdk = 34
        targetSdk = providers.gradleProperty("volleycut.targetSdk").orElse("37").get().toInt()
        versionCode = 57
        versionName = "0.10.43"

        buildConfigField("boolean", "BLACK_VIDEO_PREVIEW", "false")

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // Keep phone builds compact by default. Emulator measurements explicitly
        // opt in with -Pvolleycut.abis=x86_64.
        ndk {
            abiFilters += targetAbis
        }
    }

    buildTypes {
        debug {
            applicationIdSuffix = if (providers.gradleProperty("pipelineBenchmark").isPresent) ".pipelinebenchmark" else ".debug"
            versionNameSuffix = "-debug"
        }
        release {
            isMinifyEnabled = true
            ndk.debugSymbolLevel = "SYMBOL_TABLE"
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
        create("screenshot") {
            // Android will not install the unsigned release APK on an emulator.
            // This release-equivalent build stays non-debuggable/minified while
            // using the standard debug certificate only for repeatable captures.
            initWith(getByName("release"))
            applicationIdSuffix = ".screenshot"
            signingConfig = signingConfigs.getByName("debug")
            matchingFallbacks += listOf("release")
            buildConfigField("boolean", "BLACK_VIDEO_PREVIEW", "true")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    sourceSets.getByName("main").java.directories += "../video-common/src/main/java"
    sourceSets.getByName("main").java.directories += "../neural-runtime/src/main/java"
    sourceSets.getByName("test").kotlin.directories += "src/testSupport/kotlin"
    sourceSets.getByName("androidTest").kotlin.directories += "src/testSupport/kotlin"
    sourceSets.getByName("androidTest").assets.directories += "src/test/resources"
    sourceSets.getByName("androidTest").assets.directories += rootProject.file("../ios/Tests/Fixtures").path

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        jniLibs.useLegacyPackaging = false
    }
}

if (providers.gradleProperty("pipelineBenchmark").isPresent) {
    android.sourceSets.getByName("debug").java.directories += "src/pipelineBenchmark/java"
    android.sourceSets.getByName("debug").manifest.srcFile("src/pipelineBenchmark/AndroidManifest.xml")
    android.sourceSets.getByName("debug").java.directories += "../neuralbenchmark/src/main/java"
    dependencies {
        add("debugImplementation", "com.google.ai.edge.litert:litert:1.4.2")
        add("debugImplementation", "com.google.ai.edge.litert:litert-gpu:1.4.2")
        add("debugImplementation", "com.google.ai.edge.litert:litert-gpu-api:1.4.2")
    }
}

val generatedNeuralAssets = layout.buildDirectory.dir("generated/neural-assets")
android.sourceSets.getByName("main").assets.directories += generatedNeuralAssets.get().asFile.path
val prepareNeuralAssets by tasks.registering {
    val manifest = rootProject.file("../models/distilled-large/android-manifest.json")
    val bundleRoot = providers.environmentVariable("VOLLEYCUT_NEURAL_ASSETS_DIR")
    inputs.file(manifest)
    inputs.dir(rootProject.file("../models/distilled-large/licenses"))
    inputs.property("bundleRoot", bundleRoot.orElse(""))
    bundleRoot.orNull?.let { inputs.dir(file(it).resolve("android/rally-models")) }
    outputs.dir(generatedNeuralAssets)
    doLast {
        val source = bundleRoot.orNull?.let { file(it).resolve("android/rally-models") }
            ?: error("Set VOLLEYCUT_NEURAL_ASSETS_DIR to the prepared, verified neural bundle root")
        val expected = JsonSlurper().parse(manifest) as Map<*, *>
        val actual = JsonSlurper().parse(source.resolve("manifest.json")) as Map<*, *>
        check(expected == actual) { "Neural bundle manifest does not match the pinned production manifest" }
        val target = generatedNeuralAssets.get().asFile.resolve("rally-models")
        target.mkdirs()
        val variants = expected["variants"] as Map<*, *>
        for (rawVariant in variants.values) {
            val variant = rawVariant as Map<*, *>
            val directory = variant["directory"] as String
            check(directory.matches(Regex("[a-z0-9-]+"))) { "Invalid variant directory" }
            for (rawFile in (variant["files"] as Map<*, *>).values) {
                val metadata = rawFile as Map<*, *>
                val name = metadata["name"] as String
                check(name.matches(Regex("[a-z0-9.-]+"))) { "Invalid model filename" }
                val input = source.resolve(directory).resolve(name)
                val digest = MessageDigest.getInstance("SHA-256").digest(input.readBytes())
                    .joinToString("") { "%02x".format(it.toInt() and 0xff) }
                check(input.length() == (metadata["sizeBytes"] as Number).toLong() && digest == metadata["sha256"]) {
                    "Neural asset integrity mismatch: $directory/$name"
                }
                val output = target.resolve(directory).resolve(name)
                output.parentFile.mkdirs()
                input.copyTo(output, overwrite = true)
            }
        }
        manifest.copyTo(target.resolve("manifest.json"), overwrite = true)
        rootProject.file("../models/distilled-large/licenses").copyRecursively(
            target.resolve("licenses"), overwrite = true,
        )
    }
}

val generatedServingAssets = layout.buildDirectory.dir("generated/serving-assets")
android.sourceSets.getByName("main").assets.directories += generatedServingAssets.get().asFile.path
val prepareServingAssets by tasks.registering {
    val manifest = rootProject.file("../models/serving-side/android-manifest.json")
    val graphs = rootProject.file("../prod/public/runtime/serving-models")
    val jointSource = rootProject.file("../models/serving-side/joint-v1")
    val rallyManifest = rootProject.file("../models/distilled-large/android-manifest.json")
    inputs.files(manifest, rallyManifest)
    inputs.dir(graphs)
    inputs.dir(jointSource)
    outputs.dir(generatedServingAssets)
    doLast {
        fun sha256(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes)
            .joinToString("") { "%02x".format(it.toInt() and 255) }
        val canonical = manifest.readText(Charsets.UTF_8).replace("\r\n", "\n").toByteArray(Charsets.UTF_8)
        check(sha256(canonical) ==
            "ffc0aaf5a46344e51702bf4e4a8c4fbfa02cc8c2240c23e8ea94b3929122aada") { "Serving catalog integrity mismatch" }
        val catalog = JsonSlurper().parse(manifest) as Map<*, *>
        val rally = (JsonSlurper().parse(rallyManifest) as Map<*, *>)["variants"] as Map<*, *>
        val target = generatedServingAssets.get().asFile.resolve("serving-models")
        for ((selection, rawVariant) in catalog["variants"] as Map<*, *>) {
            val variant = rawVariant as Map<*, *>
            val paired = rally[selection] as Map<*, *>
            val encoder = (paired["files"] as Map<*, *>)["encoder"] as Map<*, *>
            check(variant["rallyModelId"] == paired["id"] && variant["encoderSha256"] == encoder["sha256"] &&
                variant["encoderWeightsSha256"] == paired["encoderWeightsSha256"]) { "Serving head does not match the Android rally encoder" }
            val directory = variant["directory"] as String
            check(directory in setOf("f1", "recall"))
            val metadata = variant["file"] as Map<*, *>
            check(metadata["name"] == "head.onnx")
            val source = graphs.resolve(directory).resolve("head.onnx")
            val digest = sha256(source.readBytes())
            check(source.length() == (metadata["sizeBytes"] as Number).toLong() && digest == metadata["sha256"]) { "Serving head integrity mismatch" }
            val output = target.resolve(directory).resolve("head.onnx")
            output.parentFile.mkdirs(); source.copyTo(output, overwrite = true)
        }
        manifest.copyTo(target.resolve("manifest.json"), overwrite = true)

        // The joint heads share the player graph already pinned by verifySideSwitchAsset.
        val jointManifest = jointSource.resolve("manifest.json").readText(Charsets.UTF_8).replace("\r\n", "\n")
        check(sha256(jointManifest.toByteArray(Charsets.UTF_8)) ==
            "262ec12c495dbb41e811f0fc7f668e9c74447bacbf4f754387d25728fe4dd141") { "Joint serving manifest integrity mismatch" }
        val joint = JsonSlurper().parseText(jointManifest) as Map<*, *>
        val jointTarget = target.resolve("joint-v1")
        jointTarget.mkdirs()
        for (rawFile in (joint["files"] as Map<*, *>).values) {
            val metadata = rawFile as Map<*, *>
            val name = metadata["name"] as String
            check(name in setOf("primary.bin", "shift-primary-late.bin", "ball.onnx"))
            val bytes = jointSource.resolve(name).readBytes()
            check(bytes.size == (metadata["sizeBytes"] as Number).toInt() && sha256(bytes) == metadata["sha256"]) {
                "Joint serving asset integrity mismatch: $name"
            }
            jointTarget.resolve(name).writeBytes(bytes)
        }
        jointTarget.resolve("manifest.json").writeText(jointManifest, Charsets.UTF_8)
    }
}

val verifySuppressionAsset by tasks.registering {
    val asset = layout.projectDirectory.file(
        "src/main/assets/suppression-overlap-exclusion-retrained.json",
    )
    inputs.file(asset)
    doLast {
        val expected = "02274d0f17b89cd54ea24da7d1665a6475e48dc0f554d06092e9ef892332d4f1"
        val actual = MessageDigest.getInstance("SHA-256")
            .digest(asset.asFile.readBytes())
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        check(actual == expected) {
            "Frozen suppression asset hash mismatch: expected $expected, got $actual"
        }
    }
}

val verifyServingSideAsset by tasks.registering {
    val asset = layout.projectDirectory.file(
        "src/main/assets/serving-side-85bc3325fbd4.json",
    )
    inputs.file(asset)
    doLast {
        val expected = "14f18bf0b0f326ccd7ef4b3d614a96a53dd9675df61813fd375677489d0e5a7c"
        // Git may materialize CRLF in an existing Windows checkout. The runtime
        // identity is the canonical LF JSON payload used to build the model.
        val canonical = asset.asFile.readText(Charsets.UTF_8)
            .replace("\r\n", "\n")
            .toByteArray(Charsets.UTF_8)
        val actual = MessageDigest.getInstance("SHA-256")
            .digest(canonical)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        check(actual == expected) {
            "Frozen serving-side asset hash mismatch: expected $expected, got $actual"
        }
    }
}

val verifySideSwitchAsset by tasks.registering {
    val detector = layout.projectDirectory.file("src/main/assets/player-appearance-fp32.onnx")
    inputs.file(detector)
    val asset = layout.projectDirectory.file(
        "src/main/assets/side-switch-c2570481c30d.json",
    )
    inputs.file(asset)
    doLast {
        val expected = "ab4197545fb916a37ee6ac1d69e74ddfc0123c09039cdfa88c4ef378dd3e27fc"
        val canonical = asset.asFile.readText(Charsets.UTF_8)
            .replace("\r\n", "\n")
            .toByteArray(Charsets.UTF_8)
        val actual = MessageDigest.getInstance("SHA-256")
            .digest(canonical)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        check(actual == expected) {
            "Frozen team-switch asset hash mismatch: expected $expected, got $actual"
        }
        val detectorDigest = MessageDigest.getInstance("SHA-256")
            .digest(detector.asFile.readBytes()).joinToString("") { "%02x".format(it.toInt() and 255) }
        check(detectorDigest == "fc8a0a4291c0e4726504cf94a56b81dc5a25ccd006a80b56fb4e8a350e19cbef") {
            "Player appearance detector integrity mismatch"
        }
    }
}

tasks.named("preBuild").configure {
    dependsOn(verifySuppressionAsset, verifyServingSideAsset, verifySideSwitchAsset, prepareNeuralAssets, prepareServingAssets)
}

dependencies {
    implementation("org.opencv:opencv:4.12.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.30.0")

    val composeBom = platform("androidx.compose:compose-bom:2026.06.00")
    implementation(composeBom)
    androidTestImplementation(composeBom)
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui-tooling-preview")
    debugImplementation("androidx.compose.ui:ui-tooling")
    debugImplementation("androidx.compose.ui:ui-test-manifest")

    val media3Version = "1.10.1"
    implementation("androidx.media3:media3-common:$media3Version")
    implementation("androidx.media3:media3-exoplayer:$media3Version")
    implementation("androidx.media3:media3-ui-compose:$media3Version")
    implementation("androidx.media3:media3-effect:$media3Version")
    implementation("androidx.media3:media3-transformer:$media3Version")
    implementation("androidx.media3:media3-muxer:$media3Version")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250517")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.7.0")
    androidTestImplementation("androidx.test.uiautomator:uiautomator:2.4.0")
    androidTestImplementation("androidx.compose.ui:ui-test-junit4")
}
