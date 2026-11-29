import XCTest

/// Verifies folded (phone UI) and unfolded (iPad UI) layouts on foldable
/// displays such as iPhone Duo without assuming device-side orientation APIs
/// can change the simulator hinge posture in-process.
final class IPhoneDuoUITests: XCTestCase {
    override func setUpWithError() throws { continueAfterFailure = false }

    @MainActor private func launchFixture(stage: String) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments += ["--parity-editor", "--parity-skip-tour", "--parity-stage=\(stage)"]
        app.launch()
        XCTAssertTrue(app.buttons["editorSettings"].waitForExistence(timeout: 30), app.debugDescription)
        return app
    }

    @MainActor private func selectStage(_ stage: String, in app: XCUIApplication) {
        let tab = app.buttons["workspace-\(stage)-tab"]
        XCTAssertTrue(tab.waitForExistence(timeout: 15), app.debugDescription)
        tab.tap()
    }

    @MainActor private func openSettingsAndAssertScale(_ expected: String, in app: XCUIApplication) {
        let button = app.buttons["editorSettings"]
        XCTAssertTrue(button.waitForExistence(timeout: 15), app.debugDescription)
        button.tap()
        XCTAssertTrue(app.navigationBars["Editor settings"].waitForExistence(timeout: 30), app.debugDescription)
        assertScalePercent(expected, app: app)
    }

    @MainActor private func capture(_ name: String, app: XCUIApplication) {
        let attachment = XCTAttachment(screenshot: app.screenshot())
        attachment.name = "iphone-duo-" + name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    @MainActor private func assertScalePercent(_ expected: String, app: XCUIApplication) {
        let percent = app.staticTexts["uiScalePercent"]
        for _ in 0..<4 {
            if percent.exists { break }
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
        // Keep a single app launch per posture test: on iOS 27.2 beta rotated Duo displays,
        // repeated XCUIApplication.terminate() calls can time out in testmanagerd after PID exit.
        let app = launchFixture(stage: "rallies")
        let (viewport, desc) = viewportSize(of: app)
        try XCTSkipUnless(viewport.width < 560 && viewport.height > viewport.width,
                          "Folded portrait phone viewport required; got \(desc)")
        XCTAssertTrue(app.staticTexts["deckReviewCount"].waitForExistence(timeout: 15))
        XCTAssertFalse(app.descendants(matching: .any)["deckVideoDivider"].exists)
        XCTAssertFalse(app.descendants(matching: .any)["deckEditingToolsDisclosure"].exists)
        capture("folded-portrait-rallies", app: app)

        selectStage("editor", in: app)
        let summary = app.descendants(matching: .any).matching(identifier: "exportSummary").firstMatch
        XCTAssertTrue(summary.waitForExistence(timeout: 15), app.debugDescription)
        XCTAssertEqual(summary.value as? String, "Compact workspace")
        XCTAssertFalse(app.descendants(matching: .any)["eventsSidebar"].exists)
        XCTAssertFalse(app.descendants(matching: .any)["awardedCount"].exists)
        XCTAssertFalse(app.descendants(matching: .any)["markerCount"].exists)
        XCTAssertFalse(app.buttons["nudgeStartEarlier"].exists)
        capture("folded-portrait-editor", app: app)

        openSettingsAndAssertScale("100%", in: app)
    }

    @MainActor func testFoldedLandscapeUsesPhoneLandscapeInterface() throws {
        let app = launchFixture(stage: "rallies")
        let (viewport, desc) = viewportSize(of: app)
        try XCTSkipUnless(viewport.width > viewport.height && viewport.height < 560,
                          "Folded landscape phone viewport required; got \(desc)")
        XCTAssertTrue(app.staticTexts["deckReviewCount"].waitForExistence(timeout: 15))
        XCTAssertFalse(app.descendants(matching: .any)["deckVideoDivider"].exists)
        XCTAssertFalse(app.descendants(matching: .any)["deckEditingToolsDisclosure"].exists)
        capture("folded-landscape-rallies", app: app)

        selectStage("editor", in: app)
        let summary = app.descendants(matching: .any).matching(identifier: "exportSummary").firstMatch
        XCTAssertTrue(summary.waitForExistence(timeout: 15), app.debugDescription)
        XCTAssertEqual(summary.value as? String, "Wide workspace")
        XCTAssertTrue(app.descendants(matching: .any)["eventsSidebar"].waitForExistence(timeout: 10), app.debugDescription)
        XCTAssertTrue(app.descendants(matching: .any)["rallySidebar"].exists)
        XCTAssertFalse(app.sliders["sourceSeek"].exists, "Phone landscape keeps the inline resize bar instead of sourceSeek")
        XCTAssertFalse(app.descendants(matching: .any)["awardedCount"].exists)
        XCTAssertFalse(app.descendants(matching: .any)["markerCount"].exists)
        capture("folded-landscape-editor", app: app)

        openSettingsAndAssertScale("75%", in: app)
    }

    @MainActor func testUnfoldedLandscapeUsesIPadInterface() throws {
        let app = launchFixture(stage: "rallies")
        let (viewport, desc) = viewportSize(of: app)
        try XCTSkipUnless(viewport.width >= 840 && viewport.height >= 560,
                          "Unfolded landscape / iPad viewport required; got \(desc)")
        XCTAssertTrue(app.staticTexts["deckReviewCount"].waitForExistence(timeout: 15))
        XCTAssertTrue(app.descendants(matching: .any)["deckVideoDivider"].waitForExistence(timeout: 10), app.debugDescription)
        XCTAssertTrue(app.descendants(matching: .any)["deckEditingToolsDisclosure"].exists, app.debugDescription)
        XCTAssertFalse(app.descendants(matching: .any)["deckEditingTools"].exists)
        capture("unfolded-landscape-rallies", app: app)

        selectStage("editor", in: app)
        let summary = app.descendants(matching: .any).matching(identifier: "exportSummary").firstMatch
        XCTAssertTrue(summary.waitForExistence(timeout: 15), app.debugDescription)
        XCTAssertEqual(summary.value as? String, "Wide workspace")
        XCTAssertTrue(app.descendants(matching: .any)["eventsSidebar"].waitForExistence(timeout: 10), app.debugDescription)
        XCTAssertTrue(app.descendants(matching: .any)["rallySidebar"].exists)
        XCTAssertTrue(app.descendants(matching: .any)["resizeLeftSidebar"].exists)
        XCTAssertTrue(app.descendants(matching: .any)["resizeRightSidebar"].exists)
        XCTAssertTrue(app.sliders["sourceSeek"].exists, "Unfolded iPhone Duo uses iPad transport with sourceSeek")
        XCTAssertTrue(app.descendants(matching: .any)["awardedCount"].exists)
        XCTAssertTrue(app.descendants(matching: .any)["markerCount"].exists)
        capture("unfolded-landscape-editor", app: app)

        selectStage("export", in: app)
        let exportSummary = app.descendants(matching: .any).matching(identifier: "exportSummary").firstMatch
        XCTAssertTrue(exportSummary.waitForExistence(timeout: 15), app.debugDescription)
        XCTAssertEqual(exportSummary.value as? String, "Wide workspace")
        let video = app.buttons["exportVideo"]
        let project = app.buttons["exportProject"]
        XCTAssertTrue(video.waitForExistence(timeout: 15), app.debugDescription)
        XCTAssertTrue(project.exists, app.debugDescription)
        XCTAssertTrue(app.buttons["exportChapters"].exists, app.debugDescription)
        XCTAssertLessThan(video.frame.midX, project.frame.midX,
                          "Unfolded iPhone Duo export uses multi-column iPad layout (video=\(video.frame), project=\(project.frame))")
        capture("unfolded-landscape-export", app: app)

        openSettingsAndAssertScale("100%", in: app)
    }

    @MainActor func testUnfoldedPortraitUsesIPadPortraitInterface() throws {
        let app = launchFixture(stage: "editor")
        let (viewport, desc) = viewportSize(of: app)
        try XCTSkipUnless(viewport.height > viewport.width && viewport.width >= 560 && viewport.width < 840,
                          "Unfolded portrait tablet viewport required; got \(desc)")
        let summary = app.descendants(matching: .any).matching(identifier: "exportSummary").firstMatch
        XCTAssertTrue(summary.waitForExistence(timeout: 15), app.debugDescription)
        XCTAssertEqual(summary.value as? String, "Compact workspace")
        XCTAssertTrue(app.descendants(matching: .any)["awardedCount"].exists)
        XCTAssertTrue(app.descendants(matching: .any)["markerCount"].exists)
        XCTAssertTrue(app.buttons["nudgeStartEarlier"].exists)
        capture("unfolded-portrait-editor", app: app)

        openSettingsAndAssertScale("100%", in: app)
    }
}
