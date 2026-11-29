import XCTest

/// Verifies folded (phone UI) and unfolded (iPad UI) layouts on foldable
/// displays such as iPhone Duo without assuming device-side orientation APIs
/// can change the simulator hinge posture in-process.
final class IPhoneDuoUITests: XCTestCase {
    override func setUpWithError() throws { continueAfterFailure = false }

    @MainActor private func launchFixture(stage: String, openSettings: Bool = false) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments += ["--parity-editor", "--parity-skip-tour", "--parity-stage=\(stage)"]
        if openSettings { app.launchArguments.append("--parity-settings") }
        app.launch()
        if !openSettings {
            XCTAssertTrue(app.buttons["editorSettings"].waitForExistence(timeout: 30), app.debugDescription)
        } else {
            XCTAssertTrue(app.navigationBars["Editor settings"].waitForExistence(timeout: 30), app.debugDescription)
        }
        return app
    }

    @MainActor private func capture(_ name: String, app: XCUIApplication) {
        let attachment = XCTAttachment(screenshot: app.screenshot())
        attachment.name = "iphone-duo-" + name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    @MainActor private func assertScalePercent(_ expected: String, app: XCUIApplication) {
        let percent = app.staticTexts["uiScalePercent"]
        for _ in 0..<4 where !percent.exists {
            if app.collectionViews.firstMatch.exists { app.collectionViews.firstMatch.swipeUp() }
            else if app.tables.firstMatch.exists { app.tables.firstMatch.swipeUp() }
            else { app.swipeUp() }
        }
        XCTAssertTrue(percent.waitForExistence(timeout: 10), app.debugDescription)
        XCTAssertEqual(percent.label, expected, app.debugDescription)
    }

    /// On rotated foldable displays (e.g. iPhone Duo inner screen in rot90),
    /// XCUIApplication.frame can report the unrotated panel bounds (669x951)
    /// while the live UIKit window is landscape (951x669). Prefer the app's
    /// reported UIKit window dimensions when present.
    @MainActor private func viewportSize(of app: XCUIApplication) -> (size: CGSize, description: String) {
        let raw = (app.buttons["editorSettings"].value as? String) ?? ""
        if let first = raw.split(separator: "|").first {
            let parts = first.split(separator: "x")
            if parts.count == 2, let w = Double(parts[0]), let h = Double(parts[1]), w > 0, h > 0 {
                return (CGSize(width: w, height: h), "window=\(raw), appFrame=\(Int(app.frame.width))x\(Int(app.frame.height))")
            }
        }
        return (app.frame.size, "appFrame=\(Int(app.frame.width))x\(Int(app.frame.height))")
    }

    @MainActor func testFoldedPortraitUsesPhoneInterface() throws {
        let rallies = launchFixture(stage: "rallies"); defer { rallies.terminate() }
        let (viewport, desc) = viewportSize(of: rallies)
        try XCTSkipUnless(viewport.width < 560 && viewport.height > viewport.width,
                          "Folded portrait phone viewport required; got \(desc)")
        XCTAssertTrue(rallies.staticTexts["deckReviewCount"].waitForExistence(timeout: 15))
        XCTAssertFalse(rallies.descendants(matching: .any)["deckVideoDivider"].exists)
        XCTAssertFalse(rallies.descendants(matching: .any)["deckEditingToolsDisclosure"].exists)
        capture("folded-portrait-rallies", app: rallies)
        rallies.terminate()

        let editor = launchFixture(stage: "editor"); defer { editor.terminate() }
        let summary = editor.descendants(matching: .any).matching(identifier: "exportSummary").firstMatch
        XCTAssertTrue(summary.waitForExistence(timeout: 15), editor.debugDescription)
        XCTAssertEqual(summary.value as? String, "Compact workspace")
        XCTAssertFalse(editor.descendants(matching: .any)["eventsSidebar"].exists)
        XCTAssertFalse(editor.descendants(matching: .any)["awardedCount"].exists)
        XCTAssertFalse(editor.descendants(matching: .any)["markerCount"].exists)
        XCTAssertFalse(editor.buttons["nudgeStartEarlier"].exists)
        capture("folded-portrait-editor", app: editor)
        editor.terminate()

        let settings = launchFixture(stage: "editor", openSettings: true); defer { settings.terminate() }
        assertScalePercent("100%", app: settings)
    }

    @MainActor func testFoldedLandscapeUsesPhoneLandscapeInterface() throws {
        let rallies = launchFixture(stage: "rallies"); defer { rallies.terminate() }
        let (viewport, desc) = viewportSize(of: rallies)
        try XCTSkipUnless(viewport.width > viewport.height && viewport.height < 560,
                          "Folded landscape phone viewport required; got \(desc)")
        XCTAssertTrue(rallies.staticTexts["deckReviewCount"].waitForExistence(timeout: 15))
        XCTAssertFalse(rallies.descendants(matching: .any)["deckVideoDivider"].exists)
        XCTAssertFalse(rallies.descendants(matching: .any)["deckEditingToolsDisclosure"].exists)
        capture("folded-landscape-rallies", app: rallies)
        rallies.terminate()

        let editor = launchFixture(stage: "editor"); defer { editor.terminate() }
        let summary = editor.descendants(matching: .any).matching(identifier: "exportSummary").firstMatch
        XCTAssertTrue(summary.waitForExistence(timeout: 15), editor.debugDescription)
        XCTAssertEqual(summary.value as? String, "Wide workspace")
        XCTAssertTrue(editor.descendants(matching: .any)["eventsSidebar"].exists)
        XCTAssertTrue(editor.descendants(matching: .any)["rallySidebar"].exists)
        XCTAssertFalse(editor.sliders["sourceSeek"].exists, "Phone landscape keeps the inline resize bar instead of sourceSeek")
        XCTAssertFalse(editor.descendants(matching: .any)["awardedCount"].exists)
        XCTAssertFalse(editor.descendants(matching: .any)["markerCount"].exists)
        capture("folded-landscape-editor", app: editor)
        editor.terminate()

        let settings = launchFixture(stage: "editor", openSettings: true); defer { settings.terminate() }
        assertScalePercent("75%", app: settings)
    }

    @MainActor func testUnfoldedLandscapeUsesIPadInterface() throws {
        let rallies = launchFixture(stage: "rallies"); defer { rallies.terminate() }
        let (viewport, desc) = viewportSize(of: rallies)
        try XCTSkipUnless(viewport.width >= 840 && viewport.height >= 560,
                          "Unfolded landscape / iPad viewport required; got \(desc)")
        XCTAssertTrue(rallies.staticTexts["deckReviewCount"].waitForExistence(timeout: 15))
        XCTAssertTrue(rallies.descendants(matching: .any)["deckVideoDivider"].waitForExistence(timeout: 10), rallies.debugDescription)
        XCTAssertTrue(rallies.descendants(matching: .any)["deckEditingToolsDisclosure"].exists, rallies.debugDescription)
        XCTAssertFalse(rallies.descendants(matching: .any)["deckEditingTools"].exists)
        capture("unfolded-landscape-rallies", app: rallies)
        rallies.terminate()

        let editor = launchFixture(stage: "editor"); defer { editor.terminate() }
        let summary = editor.descendants(matching: .any).matching(identifier: "exportSummary").firstMatch
        XCTAssertTrue(summary.waitForExistence(timeout: 15), editor.debugDescription)
        XCTAssertEqual(summary.value as? String, "Wide workspace")
        XCTAssertTrue(editor.descendants(matching: .any)["eventsSidebar"].exists)
        XCTAssertTrue(editor.descendants(matching: .any)["rallySidebar"].exists)
        XCTAssertTrue(editor.descendants(matching: .any)["resizeLeftSidebar"].exists)
        XCTAssertTrue(editor.descendants(matching: .any)["resizeRightSidebar"].exists)
        XCTAssertTrue(editor.sliders["sourceSeek"].exists, "Unfolded iPhone Duo uses iPad transport with sourceSeek")
        XCTAssertTrue(editor.descendants(matching: .any)["awardedCount"].exists)
        XCTAssertTrue(editor.descendants(matching: .any)["markerCount"].exists)
        capture("unfolded-landscape-editor", app: editor)
        editor.terminate()

        let export = launchFixture(stage: "export"); defer { export.terminate() }
        let exportSummary = export.descendants(matching: .any).matching(identifier: "exportSummary").firstMatch
        XCTAssertTrue(exportSummary.waitForExistence(timeout: 15), export.debugDescription)
        XCTAssertEqual(exportSummary.value as? String, "Wide workspace")
        let video = export.buttons["exportVideo"]
        let project = export.buttons["exportProject"]
        XCTAssertTrue(video.waitForExistence(timeout: 15), export.debugDescription)
        XCTAssertTrue(project.exists, export.debugDescription)
        XCTAssertTrue(export.buttons["exportChapters"].exists, export.debugDescription)
        if export.frame.width >= export.frame.height {
            XCTAssertLessThan(video.frame.midX, project.frame.midX, "Unfolded iPhone Duo export uses multi-column iPad layout")
        } else {
            XCTAssertGreaterThan(abs(video.frame.midY - project.frame.midY), 150,
                                 "Unfolded iPhone Duo export uses multi-column iPad layout (rot90 panel coordinates)")
        }
        capture("unfolded-landscape-export", app: export)
        export.terminate()

        let settings = launchFixture(stage: "editor", openSettings: true); defer { settings.terminate() }
        assertScalePercent("100%", app: settings)
    }

    @MainActor func testUnfoldedPortraitUsesIPadPortraitInterface() throws {
        let editor = launchFixture(stage: "editor"); defer { editor.terminate() }
        let (viewport, desc) = viewportSize(of: editor)
        try XCTSkipUnless(viewport.height > viewport.width && viewport.width >= 560 && viewport.width < 840,
                          "Unfolded portrait tablet viewport required; got \(desc)")
        let summary = editor.descendants(matching: .any).matching(identifier: "exportSummary").firstMatch
        XCTAssertTrue(summary.waitForExistence(timeout: 15), editor.debugDescription)
        XCTAssertEqual(summary.value as? String, "Compact workspace")
        XCTAssertTrue(editor.descendants(matching: .any)["awardedCount"].exists)
        XCTAssertTrue(editor.descendants(matching: .any)["markerCount"].exists)
        XCTAssertTrue(editor.buttons["nudgeStartEarlier"].exists)
        capture("unfolded-portrait-editor", app: editor)
        editor.terminate()

        let settings = launchFixture(stage: "editor", openSettings: true); defer { settings.terminate() }
        assertScalePercent("100%", app: settings)
    }
}
