"""Generate an explicit deterministic Xcode source/resource manifest, no XcodeGen needed."""
import argparse
import hashlib
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--local-onnxruntime', action='store_true',
                    help='Use the package staged by prepare-onnxruntime.py')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
def ident(value): return hashlib.sha256(value.encode()).hexdigest()[:24].upper()
def quote(value): return '"' + str(value).replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n') + '"'
objects = []
def obj(key, body):
    value = ident(key)
    objects.append(f'{value} = {{ {body} }};')
    return value
sources = sorted((root / 'Sources/VolleyCore').glob('*.swift')) + sorted((root / 'App').glob('*.swift')) + sorted((root / 'App').glob('*.mm'))
refs, builds = [], []
for path in sources:
    rel = path.relative_to(root).as_posix()
    ref = obj('ref:' + rel, f'isa = PBXFileReference; path = {quote(rel)}; sourceTree = "<group>"; lastKnownFileType = {"sourcecode.cpp.objcpp" if path.suffix == ".mm" else "sourcecode.swift"};')
    refs.append(ref)
    builds.append(obj('build:' + rel, f'isa = PBXBuildFile; fileRef = {ref};'))
resources = []
neural_golden = obj('resource:neural-golden', 'isa = PBXFileReference; path = "Fixtures/neural-runtime-golden.json"; sourceTree = "<group>";')
refs.append(neural_golden)
resources.append(obj('resource-build:neural-golden', f'isa = PBXBuildFile; fileRef = {neural_golden};'))
serving_golden = obj('resource:serving-golden', 'isa = PBXFileReference; path = "Fixtures/neural-serving-golden.json"; sourceTree = "<group>";')
refs.append(serving_golden)
resources.append(obj('resource-build:serving-golden', f'isa = PBXBuildFile; fileRef = {serving_golden};'))
privacy = obj('resource:privacy', 'isa = PBXFileReference; path = "App/PrivacyInfo.xcprivacy"; sourceTree = "<group>"; lastKnownFileType = text.xml;')
refs.append(privacy)
resources.append(obj('resource-build:privacy', f'isa = PBXBuildFile; fileRef = {privacy};'))
assets = root / 'App/Assets.xcassets'
if assets.exists():
    ref = obj('resource:assets', 'isa = PBXFileReference; path = "App/Assets.xcassets"; sourceTree = "<group>"; lastKnownFileType = folder.assetcatalog;')
    refs.append(ref)
    resources.append(obj('resource-build:assets', f'isa = PBXBuildFile; fileRef = {ref};'))
brand = obj('resource:volleysplice_logo.png', 'isa = PBXFileReference; path = "Fixtures/volleysplice_logo.png"; sourceTree = "<group>";')
refs.append(brand)
resources.append(obj('resource-build:volleysplice_logo.png', f'isa = PBXBuildFile; fileRef = {brand};'))
for name in ['model-1ca43e38eefc.json', 'model-9c92b8e9333f.json', 'suppression-overlap-exclusion-retrained.json', 'serving-side-85bc3325fbd4.json', 'side-switch-c2570481c30d.json', 'golden.json', 'base.bin', 'ios-editor-fixture.mp4', 'ios-export-fixture.mp4', 'overlay-fixture.mp4', 'overlay-fixture-90.mp4', 'overlay-fixture-180.mp4', 'overlay-fixture-270.mp4']:
    ref = obj('resource:' + name, f'isa = PBXFileReference; path = "Fixtures/{name}"; sourceTree = "<group>";')
    refs.append(ref)
    resources.append(obj('resource-build:' + name, f'isa = PBXBuildFile; fileRef = {ref};'))
framework = obj('opencv', 'isa = PBXFileReference; path = "$(VOLLEYCUT_IOS_OPENCV_FRAMEWORK_ROOT)/opencv2.framework"; sourceTree = "<absolute>"; lastKnownFileType = wrapper.framework;')
refs.append(framework)
frameworkBuild = obj('opencv-build', f'isa = PBXBuildFile; fileRef = {framework};')
neural_resource = obj('resource:neural', 'isa = PBXFileReference; path = "Fixtures/rally-models"; sourceTree = "<group>"; lastKnownFileType = folder;')
refs.append(neural_resource)
resources.append(obj('resource-build:neural', f'isa = PBXBuildFile; fileRef = {neural_resource};'))
serving_resource = obj('resource:serving', 'isa = PBXFileReference; path = "Fixtures/serving-models"; sourceTree = "<group>"; lastKnownFileType = folder;')
refs.append(serving_resource)
resources.append(obj('resource-build:serving', f'isa = PBXBuildFile; fileRef = {serving_resource};'))
notices = obj('resource:notices', 'isa = PBXFileReference; path = "Fixtures/THIRD_PARTY_NOTICES.md"; sourceTree = "<group>";')
refs.append(notices)
resources.append(obj('resource-build:notices', f'isa = PBXBuildFile; fileRef = {notices};'))
licenses = obj('resource:licenses', 'isa = PBXFileReference; path = "Fixtures/licenses"; sourceTree = "<group>"; lastKnownFileType = folder;')
refs.append(licenses)
resources.append(obj('resource-build:licenses', f'isa = PBXBuildFile; fileRef = {licenses};'))
if args.local_onnxruntime:
    ort_package = obj('ort-package', 'isa = XCLocalSwiftPackageReference; relativePath = Dependencies/ONNXRuntime;')
else:
    ort_package = obj('ort-package', 'isa = XCRemoteSwiftPackageReference; repositoryURL = "https://github.com/microsoft/onnxruntime-swift-package-manager"; requirement = {kind = exactVersion; version = 1.24.2;};')
ort_product = obj('ort-product', f'isa = XCSwiftPackageProductDependency; package = {ort_package}; productName = onnxruntime;')
ort_build = obj('ort-build', f'isa = PBXBuildFile; productRef = {ort_product};')
product = obj('product', 'isa = PBXFileReference; path = VolleySplice.app; sourceTree = BUILT_PRODUCTS_DIR; explicitFileType = wrapper.application;')
group = obj('group', f'isa = PBXGroup; children = ({",".join(refs + [product])}); sourceTree = "<group>";')
sourcePhase = obj('source-phase', f'isa = PBXSourcesBuildPhase; buildActionMask = 2147483647; files = ({",".join(builds)}); runOnlyForDeploymentPostprocessing = 0;')
resourcePhase = obj('resource-phase', f'isa = PBXResourcesBuildPhase; buildActionMask = 2147483647; files = ({",".join(resources)}); runOnlyForDeploymentPostprocessing = 0;')
frameworkPhase = obj('framework-phase', f'isa = PBXFrameworksBuildPhase; buildActionMask = 2147483647; files = ({frameworkBuild},{ort_build}); runOnlyForDeploymentPostprocessing = 0;')
# Xcode embeds the static ORT framework as a codeless bundle, injecting a stub
# built for our deployment target but retaining the upstream framework plist.
# Inputs force this phase after the implicit SPM copy/stub task. Re-sign the
# framework when signing is enabled; Xcode signs the containing app afterwards.
ort_fix = 'set -eu\npython3 "$SRCROOT/scripts/fix-onnx-framework-minimum.py" --framework "$TARGET_BUILD_DIR/$FRAMEWORKS_FOLDER_PATH/onnxruntime.framework" --deployment-target "$IPHONEOS_DEPLOYMENT_TARGET" --platform "$PLATFORM_NAME"\n'
ort_fix_inputs = [
    '$(TARGET_BUILD_DIR)/$(FRAMEWORKS_FOLDER_PATH)/onnxruntime.framework/Info.plist',
    '$(TARGET_BUILD_DIR)/$(FRAMEWORKS_FOLDER_PATH)/onnxruntime.framework/onnxruntime',
    '$(SRCROOT)/scripts/fix-onnx-framework-minimum.py', '$(SRCROOT)/scripts/macho_versions.py',
]
ortFixPhase = obj('ort-minimum-os-phase', 'isa = PBXShellScriptBuildPhase; name = "Validate ONNX Runtime minimum OS"; buildActionMask = 2147483647; files = (); inputPaths = (' + ','.join(quote(v) for v in ort_fix_inputs) + '); outputPaths = (); alwaysOutOfDate = 1; runOnlyForDeploymentPostprocessing = 0; shellPath = /bin/sh; shellScript = ' + quote(ort_fix) + ';')
configs = []
for name in ['Debug', 'Release']:
    settings = {
        'PRODUCT_NAME': 'VolleySplice', 'PRODUCT_BUNDLE_IDENTIFIER': 'com.volleysplice.VolleySplice',
        'CODE_SIGN_STYLE': 'Automatic', 'CODE_SIGN_IDENTITY': 'Apple Development',
        'CURRENT_PROJECT_VERSION': '4', 'MARKETING_VERSION': '1.0.0', 'IPHONEOS_DEPLOYMENT_TARGET': '17.0',
        'SDKROOT': 'iphoneos', 'TARGETED_DEVICE_FAMILY': '1,2', 'SUPPORTED_PLATFORMS': 'iphoneos iphonesimulator',
        'ASSETCATALOG_COMPILER_APPICON_NAME': 'AppIconDebug' if name == 'Debug' else 'AppIcon',
        'SWIFT_VERSION': '5.0', 'SWIFT_OPTIMIZATION_LEVEL': '-O', 'ENABLE_TESTABILITY': 'YES' if name == 'Debug' else 'NO',
        'SWIFT_ACTIVE_COMPILATION_CONDITIONS': 'DEBUG' if name == 'Debug' else '',
        'CLANG_CXX_LANGUAGE_STANDARD': 'c++17', 'CLANG_ENABLE_MODULES': 'YES',
        'SWIFT_OBJC_BRIDGING_HEADER': 'App/OpenCVBridge.h',
        'FRAMEWORK_SEARCH_PATHS': '$(inherited) $(VOLLEYCUT_IOS_OPENCV_FRAMEWORK_ROOT)',
        'OTHER_LDFLAGS': '-lc++ -framework Accelerate -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework CoreGraphics -framework UIKit -framework Foundation -framework ImageIO -framework QuartzCore -framework VideoToolbox',
        'GENERATE_INFOPLIST_FILE': 'YES', 'INFOPLIST_FILE': 'App/Info.plist', 'INFOPLIST_KEY_CFBundleDisplayName': 'VolleySplice',
        'INFOPLIST_KEY_UILaunchScreen_Generation': 'YES', 'INFOPLIST_KEY_UIFileSharingEnabled': 'YES',
        'INFOPLIST_KEY_LSSupportsOpeningDocumentsInPlace': 'YES',
        # Device-specific orientations and full-screen compatibility live in
        # App/Info.plist, so project regeneration cannot override the iPad policy.
        'INFOPLIST_KEY_UIApplicationSceneManifest_Generation': 'YES',
    }
    if name == 'Release':
        # This filter applies to Copy Bundle Resources as well as compilation.
        # Keep the production models; diagnostic input data belongs only in Debug.
        settings['EXCLUDED_SOURCE_FILE_NAMES'] = '$(inherited) golden.json base.bin *fixture* *golden*'
    configs.append(obj('config:' + name, 'isa = XCBuildConfiguration; name = '+name+'; buildSettings = {'+''.join(f'{k} = {quote(v)};' for k,v in settings.items())+'};'))
configList = obj('config-list', f'isa = XCConfigurationList; buildConfigurations = ({",".join(configs)}); defaultConfigurationIsVisible = 0; defaultConfigurationName = Release;')
target = obj('target', f'isa = PBXNativeTarget; name = VolleySplice; productName = VolleySplice; productType = "com.apple.product-type.application"; productReference = {product}; buildConfigurationList = {configList}; buildPhases = ({sourcePhase},{frameworkPhase},{resourcePhase},{ortFixPhase}); packageProductDependencies = ({ort_product}); dependencies = (); buildRules = ();')
test_targets = []
test_references = []
for test_name, folder, ui_test in [('VolleySpliceTests', 'Tests/AppIntegrationTests', False), ('VolleySpliceUITests', 'Tests/AppUITests', True)]:
    files = sorted((root / folder).glob('*.swift'))
    if not files: continue
    test_builds = []
    for file in files:
        relative = file.relative_to(root).as_posix()
        reference_id = obj('ref:' + relative, f'isa = PBXFileReference; path = {quote(relative)}; sourceTree = "<group>"; lastKnownFileType = sourcecode.swift;')
        test_builds.append(obj('build:' + relative, f'isa = PBXBuildFile; fileRef = {reference_id};'))
    test_product = obj(test_name + ':product', f'isa = PBXFileReference; path = {test_name}.xctest; sourceTree = BUILT_PRODUCTS_DIR; explicitFileType = wrapper.cfbundle;')
    phase = obj(test_name + ':sources', f'isa = PBXSourcesBuildPhase; buildActionMask = 2147483647; files = ({",".join(test_builds)}); runOnlyForDeploymentPostprocessing = 0;')
    proxy = obj(test_name + ':proxy', f'isa = PBXContainerItemProxy; containerPortal = {ident("project")}; proxyType = 1; remoteGlobalIDString = {target}; remoteInfo = VolleySplice;')
    dependency = obj(test_name + ':dependency', f'isa = PBXTargetDependency; target = {target}; targetProxy = {proxy};')
    test_configs = []
    for config in ['Debug', 'Release']:
        values = {'PRODUCT_NAME': test_name, 'PRODUCT_BUNDLE_IDENTIFIER': 'com.volleysplice.' + test_name,
                  'SDKROOT': 'iphoneos', 'SUPPORTED_PLATFORMS': 'iphoneos iphonesimulator',
                  'TARGETED_DEVICE_FAMILY': '1,2', 'IPHONEOS_DEPLOYMENT_TARGET': '17.0',
                  'SWIFT_VERSION': '5.0', 'GENERATE_INFOPLIST_FILE': 'YES', 'CODE_SIGNING_ALLOWED': 'NO'}
        if ui_test: values['TEST_TARGET_NAME'] = 'VolleySplice'
        else:
            if config == 'Debug': values['SWIFT_ACTIVE_COMPILATION_CONDITIONS'] = 'DEBUG'
            values['TEST_HOST'] = '$(BUILT_PRODUCTS_DIR)/VolleySplice.app/VolleySplice'
            values['BUNDLE_LOADER'] = '$(TEST_HOST)'
        test_configs.append(obj(test_name + ':' + config, 'isa = XCBuildConfiguration; name = ' + config + '; buildSettings = {' + ''.join(f'{k} = {quote(v)};' for k,v in values.items()) + '};'))
    config_list = obj(test_name + ':configs', f'isa = XCConfigurationList; buildConfigurations = ({",".join(test_configs)}); defaultConfigurationIsVisible = 0; defaultConfigurationName = Debug;')
    product_type = 'com.apple.product-type.bundle.ui-testing' if ui_test else 'com.apple.product-type.bundle.unit-test'
    test_target = obj(test_name + ':target', f'isa = PBXNativeTarget; name = {test_name}; productName = {test_name}; productType = "{product_type}"; productReference = {test_product}; buildConfigurationList = {config_list}; buildPhases = ({phase}); dependencies = ({dependency}); buildRules = ();')
    test_targets.append(test_target)
    test_references.append(f'<BuildableReference BuildableIdentifier="primary" BlueprintIdentifier="{test_target}" BuildableName="{test_name}.xctest" BlueprintName="{test_name}" ReferencedContainer="container:VolleySplice.xcodeproj"/>')
# Native macOS benchmark hosts the unchanged analysis code and the same tests.
# Keep UIKit, storage/UI entry points and export code out of this target.
mac_app_files = [
    'AnalysisPipeline', 'AnalysisVideoColor', 'MediaDecoder', 'NeuralRallyRuntime',
    'NeuralServingRuntime', 'ProjectSession', 'ScoreAnalysis', 'ServingSideFeatureExtractor',
    'JointVideo', 'JointScoreRuntime',
    'SideSwitchFeatureExtractor', 'SpecialistFrameDecoder', 'SpecialistFrameReader',
    'VideoToolboxDecoder', 'VisualFeatureExtractor',
]
mac_sources = sorted((root / 'Sources/VolleyCore').glob('*.swift'))
mac_sources += [root / 'App' / (name + '.swift') for name in mac_app_files]
mac_sources += [root / 'App' / (name + '.mm') for name in
                ['OpenCVBridge', 'ServingSideBridge', 'SideSwitchBridge', 'VideoPreprocessingBridge', 'JointVideoBridge']]
mac_sources += [root / 'Tests/MacBenchmark/BenchmarkHost.swift']
mac_builds = []
for file in mac_sources:
    relative = file.relative_to(root).as_posix()
    # Separate references avoid changing the existing iOS target's membership.
    ref = obj('mac-ref:' + relative, f'isa = PBXFileReference; path = {quote(relative)}; sourceTree = "<group>"; lastKnownFileType = {"sourcecode.cpp.objcpp" if file.suffix == ".mm" else "sourcecode.swift"};')
    mac_builds.append(obj('mac-build:' + relative, f'isa = PBXBuildFile; fileRef = {ref};'))
mac_product = obj('mac-product', 'isa = PBXFileReference; path = VolleySpliceBenchmark.app; sourceTree = BUILT_PRODUCTS_DIR; explicitFileType = wrapper.application;')
mac_source_phase = obj('mac-sources', f'isa = PBXSourcesBuildPhase; buildActionMask = 2147483647; files = ({",".join(mac_builds)}); runOnlyForDeploymentPostprocessing = 0;')
mac_resource_phase = obj('mac-resources', f'isa = PBXResourcesBuildPhase; buildActionMask = 2147483647; files = ({",".join(resources)}); runOnlyForDeploymentPostprocessing = 0;')
mac_ort = obj('mac-ort-product', f'isa = XCSwiftPackageProductDependency; package = {ort_package}; productName = onnxruntime;')
mac_ort_build = obj('mac-ort-build', f'isa = PBXBuildFile; productRef = {mac_ort};')
mac_framework_phase = obj('mac-frameworks', f'isa = PBXFrameworksBuildPhase; buildActionMask = 2147483647; files = ({mac_ort_build}); runOnlyForDeploymentPostprocessing = 0;')
mac_configs, mac_test_configs = [], []
for config in ['Debug', 'Release']:
    common = {'SDKROOT': 'macosx', 'SUPPORTED_PLATFORMS': 'macosx',
        'MACOSX_DEPLOYMENT_TARGET': '14.0', 'SWIFT_VERSION': '5.0',
        'SWIFT_OPTIMIZATION_LEVEL': '-O', 'ENABLE_TESTABILITY': 'YES',
        'SWIFT_ACTIVE_COMPILATION_CONDITIONS': 'DEBUG', 'CODE_SIGNING_ALLOWED': 'NO',
        'GENERATE_INFOPLIST_FILE': 'YES', 'INFOPLIST_FILE': '',
        'SWIFT_OBJC_BRIDGING_HEADER': '', 'OTHER_LDFLAGS': '', 'CLANG_CXX_LANGUAGE_STANDARD': 'c++17',
        'CLANG_ENABLE_MODULES': 'YES'}
    values = dict(common, PRODUCT_NAME='VolleySpliceBenchmark', PRODUCT_MODULE_NAME='VolleySplice',
        PRODUCT_BUNDLE_IDENTIFIER='com.volleysplice.benchmark', INFOPLIST_KEY_LSUIElement='YES',
        SWIFT_OBJC_BRIDGING_HEADER='App/OpenCVBridge.h',
        HEADER_SEARCH_PATHS='$(inherited) $(VOLLEYCUT_MACOS_OPENCV_ROOT)/include/opencv4',
        LIBRARY_SEARCH_PATHS='$(inherited) $(VOLLEYCUT_MACOS_OPENCV_ROOT)/lib',
        OTHER_LDFLAGS='-lc++ -lz -lopencv_video -lopencv_imgproc -lopencv_core -framework Accelerate -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework CoreGraphics -framework AppKit -framework Foundation -framework ImageIO -framework QuartzCore -framework VideoToolbox')
    mac_configs.append(obj('mac-config:' + config, 'isa = XCBuildConfiguration; name = '+config+'; buildSettings = {'+''.join(f'{k} = {quote(v)};' for k,v in values.items())+'};'))
    values = dict(common, PRODUCT_NAME='VolleySpliceMacTests', PRODUCT_BUNDLE_IDENTIFIER='com.volleysplice.benchmark.tests',
        TEST_HOST='$(BUILT_PRODUCTS_DIR)/VolleySpliceBenchmark.app/Contents/MacOS/VolleySpliceBenchmark',
        BUNDLE_LOADER='$(TEST_HOST)')
    mac_test_configs.append(obj('mac-test-config:' + config, 'isa = XCBuildConfiguration; name = '+config+'; buildSettings = {'+''.join(f'{k} = {quote(v)};' for k,v in values.items())+'};'))
mac_config_list = obj('mac-configs', f'isa = XCConfigurationList; buildConfigurations = ({",".join(mac_configs)}); defaultConfigurationIsVisible = 0; defaultConfigurationName = Debug;')
mac_target = obj('mac-target', f'isa = PBXNativeTarget; name = VolleySpliceBenchmark; productName = VolleySpliceBenchmark; productType = "com.apple.product-type.application"; productReference = {mac_product}; buildConfigurationList = {mac_config_list}; buildPhases = ({mac_source_phase},{mac_framework_phase},{mac_resource_phase}); packageProductDependencies = ({mac_ort}); dependencies = (); buildRules = ();')
mac_test_builds = []
for name in ['NeuralPipelineIntegrationTests', 'NeuralRuntimeGoldenTests', 'FeatureExtractionIntegrationTests', 'VideoToolboxParityTests']:
    relative = 'Tests/AppIntegrationTests/' + name + '.swift'
    ref = obj('mac-test-ref:' + relative, f'isa = PBXFileReference; path = {quote(relative)}; sourceTree = "<group>"; lastKnownFileType = sourcecode.swift;')
    mac_test_builds.append(obj('mac-test-build:' + relative, f'isa = PBXBuildFile; fileRef = {ref};'))
mac_test_product = obj('mac-test-product', 'isa = PBXFileReference; path = VolleySpliceMacTests.xctest; sourceTree = BUILT_PRODUCTS_DIR; explicitFileType = wrapper.cfbundle;')
mac_test_phase = obj('mac-test-sources', f'isa = PBXSourcesBuildPhase; buildActionMask = 2147483647; files = ({",".join(mac_test_builds)}); runOnlyForDeploymentPostprocessing = 0;')
mac_proxy = obj('mac-test-proxy', f'isa = PBXContainerItemProxy; containerPortal = {ident("project")}; proxyType = 1; remoteGlobalIDString = {mac_target}; remoteInfo = VolleySpliceBenchmark;')
mac_dependency = obj('mac-test-dependency', f'isa = PBXTargetDependency; target = {mac_target}; targetProxy = {mac_proxy};')
mac_test_config_list = obj('mac-test-configs', f'isa = XCConfigurationList; buildConfigurations = ({",".join(mac_test_configs)}); defaultConfigurationIsVisible = 0; defaultConfigurationName = Debug;')
mac_test_target = obj('mac-test-target', f'isa = PBXNativeTarget; name = VolleySpliceMacTests; productName = VolleySpliceMacTests; productType = "com.apple.product-type.bundle.unit-test"; productReference = {mac_test_product}; buildConfigurationList = {mac_test_config_list}; buildPhases = ({mac_test_phase}); dependencies = ({mac_dependency}); buildRules = ();')
project = obj('project', f'isa = PBXProject; mainGroup = {group}; buildConfigurationList = {configList}; compatibilityVersion = "Xcode 14.0"; developmentRegion = en; knownRegions = (en,Base); projectDirPath = ""; projectRoot = ""; targets = ({",".join([target] + test_targets + [mac_target, mac_test_target])}); packageReferences = ({ort_package}); attributes = {{LastUpgradeCheck = 2630;}};')
path = root / 'VolleySplice.xcodeproj'
path.mkdir(exist_ok=True)
(path / 'project.pbxproj').write_text('// !$*UTF8*$!\n{archiveVersion = 1; classes = {}; objectVersion = 56; objects = {\n'+'\n'.join(objects)+f'\n}}; rootObject = {project};}}\n')
scheme = path / 'xcshareddata/xcschemes'
scheme.mkdir(parents=True, exist_ok=True)
reference = f'<BuildableReference BuildableIdentifier="primary" BlueprintIdentifier="{target}" BuildableName="VolleySplice.app" BlueprintName="VolleySplice" ReferencedContainer="container:VolleySplice.xcodeproj"/>'
test_action = '<TestAction buildConfiguration="Debug" selectedDebuggerIdentifier="Xcode.DebuggerFoundation.Debugger.LLDB" selectedLauncherIdentifier="Xcode.IDEFoundation.Launcher.LLDB"><Testables>' + ''.join('<TestableReference skipped="NO">' + ref + '</TestableReference>' for ref in test_references) + '</Testables></TestAction>'
(scheme / 'VolleySplice.xcscheme').write_text(f'''<?xml version="1.0" encoding="UTF-8"?>
<Scheme LastUpgradeVersion="2630" version="1.3"><BuildAction parallelizeBuildables="YES" buildImplicitDependencies="YES"><BuildActionEntries><BuildActionEntry buildForRunning="YES" buildForTesting="YES" buildForProfiling="YES" buildForArchiving="YES" buildForAnalyzing="YES">{reference}</BuildActionEntry></BuildActionEntries></BuildAction>{test_action}<LaunchAction buildConfiguration="Debug" selectedDebuggerIdentifier="Xcode.DebuggerFoundation.Debugger.LLDB" selectedLauncherIdentifier="Xcode.IDEFoundation.Launcher.LLDB"><BuildableProductRunnable runnableDebuggingMode="0">{reference}</BuildableProductRunnable></LaunchAction><ArchiveAction buildConfiguration="Release" revealArchiveInOrganizer="YES"/></Scheme>''')
print(f'{len(sources)} sources in {path}')

mac_reference = f'<BuildableReference BuildableIdentifier="primary" BlueprintIdentifier="{mac_target}" BuildableName="VolleySpliceBenchmark.app" BlueprintName="VolleySpliceBenchmark" ReferencedContainer="container:VolleySplice.xcodeproj"/>'
mac_test_reference = f'<BuildableReference BuildableIdentifier="primary" BlueprintIdentifier="{mac_test_target}" BuildableName="VolleySpliceMacTests.xctest" BlueprintName="VolleySpliceMacTests" ReferencedContainer="container:VolleySplice.xcodeproj"/>'
(scheme / 'VolleySpliceBenchmark.xcscheme').write_text(f'''<?xml version="1.0" encoding="UTF-8"?>
<Scheme LastUpgradeVersion="2630" version="1.3"><BuildAction parallelizeBuildables="NO" buildImplicitDependencies="YES"><BuildActionEntries><BuildActionEntry buildForRunning="YES" buildForTesting="YES" buildForProfiling="YES" buildForArchiving="NO" buildForAnalyzing="YES">{mac_reference}</BuildActionEntry></BuildActionEntries></BuildAction><TestAction buildConfiguration="Debug" selectedDebuggerIdentifier="Xcode.DebuggerFoundation.Debugger.LLDB" selectedLauncherIdentifier="Xcode.IDEFoundation.Launcher.LLDB"><Testables><TestableReference skipped="NO">{mac_test_reference}</TestableReference></Testables></TestAction></Scheme>''')
