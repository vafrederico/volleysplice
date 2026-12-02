# Offline Android cache replay

Diagnostic Java tools that run VolleySplice's compiled Android Java math and frozen JSON models directly on saved device feature caches—no video decoding, device connection, or Gradle rebuilds. Keep all inputs and outputs outside Git (e.g. `${VOLLEYCUT_IOS_LAB_ROOT}/artifacts`).

- **`CacheInference`:** Reads a complete `native-features-v1` cache (`visual-complete.bin` schema 2, `audio.bin`, `context.bin`) plus exact `analyzedDurationSeconds` from its manifest, and writes `android-analysis.json` (104 base, 520 contextual, both models' 3 heads and intervals) and `identity-schema.txt`. Verify `regeneratedContextDifferences=0` (and verify the cache key and source fingerprint separately before claiming same-source parity).
- **`AudioAttribution`:** Also takes an iPad raw analysis JSON (`times`, `base`, `contextual`, `allLabels`, `previous`, `intervals`) and swaps visual/temporal vs. audio feature blocks—plus running Android JVM inference directly on iPad context—to isolate which block drives boundary differences.

Resolve the private iPad analysis via ledger `private-reference-0224` into `VOLLEYCUT_IOS_REFERENCE_ANALYSIS`, then run from the repo root in PowerShell after an Android debug build has compiled the Java classes:

```powershell
$replayRoot = '${VOLLEYCUT_IOS_LAB_ROOT}/artifacts/android-reference'
$replayCache = Join-Path $replayRoot 'files/native-features-v1/EXACT-CACHE-KEY'
$replayDuration = '1105.817' # Read the matching manifest, do not infer from filename.
$replayRepo = (Get-Location).Path
$replayJava = 'C:/Program Files/Android/Android Studio/jbr/bin'
$replayCompiled = Join-Path $replayRepo 'android/app/build/intermediates/javac/debug/compileDebugJavaWithJavac/classes'
$replayJSON = (Get-ChildItem "$env:GRADLE_USER_HOME/caches/modules-2/files-2.1/org.json/json" -Recurse -Filter '*.jar' | Select-Object -First 1).FullName
$replayAndroid = "$env:ANDROID_HOME/platforms/android-37.0/android.jar"
$replayCP = "$replayRoot/classes;$replayCompiled;$replayJSON;$replayAndroid"
& "$replayJava/javac.exe" -cp $replayCP -d "$replayRoot/classes" ios/scripts/android-reference/CacheInference.java ios/scripts/android-reference/AudioAttribution.java
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic compilation failed' }
& "$replayJava/java.exe" -cp $replayCP com.volleycut.nativeanalysis.CacheInference $replayRepo $replayCache $replayDuration
if ($LASTEXITCODE -ne 0) { throw 'Cache replay failed' }
& "$replayJava/java.exe" -cp $replayCP com.volleycut.nativeanalysis.AudioAttribution $replayRepo "$replayCache/android-analysis.json" $env:VOLLEYCUT_IOS_REFERENCE_ANALYSIS "$replayRoot/audio-attribution.json"
if ($LASTEXITCODE -ne 0) { throw 'Audio attribution failed' }
```

Results and provenance live in [PARITY.md](../../PARITY.md).
