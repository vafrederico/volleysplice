import XCTest
import UIKit

/// Apple-runtime checks to run when available. The Windows compatible preview
/// cannot execute these tests or validate native media/VoiceOver behavior.
final class CourtsideDeckUITests: XCTestCase {
    override func setUpWithError() throws { continueAfterFailure = false }
    @MainActor private func launch() -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments = ["--parity-editor"]
        app.launch()
        if app.buttons["tutorialSkip"].waitForExistence(timeout: 5) { app.buttons["tutorialSkip"].tap() }
        XCTAssertTrue(app.buttons["workspace-rallies-tab"].waitForExistence(timeout: 30))
        return app
    }
    @MainActor func testKeepSelectionSurvivesPreviousAndNextRally() {
        let app = launch(); defer { app.terminate() }
        let keep = app.buttons.matching(NSPredicate(format: "label == %@", "Keep")).firstMatch
        let remove = app.buttons.matching(NSPredicate(format: "label == %@", "Remove")).firstMatch
        // Rally 2 needs clip review. Rally 1 is kept automatically.
        XCTAssertTrue(app.staticTexts["Rally 2"].waitForExistence(timeout: 10))
        XCTAssertTrue(keep.exists && remove.exists)
        XCTAssertFalse(keep.isSelected || remove.isSelected)
        keep.tap()
        XCTAssertTrue(keep.isSelected)
        app.buttons["Previous rally"].tap()
        XCTAssertTrue(app.staticTexts["Rally 1"].waitForExistence(timeout: 5))
        XCTAssertTrue(keep.isSelected)
        app.buttons["Next rally"].tap()
        XCTAssertTrue(app.staticTexts["Rally 2"].waitForExistence(timeout: 5))
        XCTAssertTrue(keep.isSelected)
    }
    @MainActor func testPreviousRallyReturnsToRemovedRallyAfterNextReview() {
        let app = launch(); defer { app.terminate() }
        let remove = app.buttons.matching(NSPredicate(format: "label == %@", "Remove")).firstMatch
        XCTAssertTrue(app.staticTexts["Rally 2"].waitForExistence(timeout: 10))
        remove.tap()
        XCTAssertTrue(remove.isSelected)
        let next = app.buttons["Next review"]
        XCTAssertEqual(next.label, "Next review")
        XCTAssertFalse((next.value as? String ?? "").contains("Rally"))
        next.tap()
        XCTAssertTrue(app.staticTexts["Rally 3"].waitForExistence(timeout: 5))
        app.buttons["Previous rally"].tap()
        XCTAssertTrue(app.staticTexts["Rally 2"].waitForExistence(timeout: 5))
        XCTAssertTrue(remove.isSelected)
        app.buttons["Previous rally"].tap()
        XCTAssertTrue(app.staticTexts["Rally 1"].waitForExistence(timeout: 5))
        app.buttons["Next rally"].tap()
        XCTAssertTrue(app.staticTexts["Rally 2"].waitForExistence(timeout: 5))
        XCTAssertTrue(remove.isSelected)
    }
    @MainActor func testRalliesIsDefaultAndTeamEditsAreSharedWithFullEditor() {
        let app = launch(); defer { app.terminate() }
        XCTAssertTrue(app.buttons["workspace-rallies-tab"].isSelected)
        XCTAssertFalse(app.buttons["Edit Synthetic A"].exists)
        func checkScoreboardMenu() -> XCUIElement {
            let menus = app.buttons.matching(identifier: "scoreboardMenu")
            let menu = menus.firstMatch
            XCTAssertTrue(menu.waitForExistence(timeout: 10))
            XCTAssertEqual(menus.count, 1)
            XCTAssertTrue(menu.isHittable)
            XCTAssertEqual(menu.label, "Scoreboard menu")
            XCTAssertGreaterThanOrEqual(menu.frame.height, 44)
            return menu
        }
        checkScoreboardMenu().tap()
        app.buttons["Team names & appearance"].tap()
        let input = app.textFields["scoreTeam1Name"]
        XCTAssertTrue(input.waitForExistence(timeout: 10))
        XCTAssertFalse(app.buttons["projectOptions"].exists)
        input.tap(); input.press(forDuration: 1)
        // Replace through the text field's selection rather than relying on
        // keyboard deletion counts or the current team name's length.
        if app.menuItems["Select All"].exists { app.menuItems["Select All"].tap() }
        else { input.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: (input.value as? String ?? "").count)) }
        input.typeText("Practice A")
        let apply = app.buttons["Apply to match"]
        for _ in 0..<6 where !apply.isHittable { app.swipeUp() }
        apply.tap()
        app.buttons["workspace-editor-tab"].tap()
        _ = checkScoreboardMenu()
        let name = app.staticTexts["team1Name"]
        for _ in 0..<3 where !name.exists { app.swipeUp() }
        XCTAssertTrue(name.waitForExistence(timeout: 10))
        XCTAssertEqual(name.label, "Practice A")
        XCTAssertFalse(app.buttons["Edit score"].exists)
        XCTAssertFalse(app.buttons["Fix score"].exists)
        XCTAssertFalse(app.buttons["Score changes"].exists)
        app.buttons["workspace-export-tab"].tap()
        XCTAssertTrue(app.buttons["exportVideo"].waitForExistence(timeout: 10))
        app.buttons["workspace-rallies-tab"].tap()
        XCTAssertFalse(app.buttons["Edit Practice A"].exists)
        app.buttons["scoreboardMenu"].tap()
        app.buttons["Team names & appearance"].tap()
        XCTAssertEqual(app.textFields["scoreTeam1Name"].value as? String, "Practice A")
    }
    @MainActor func testReplayToggleUpdatesAllRallies() {
        let previousOrientation = XCUIDevice.shared.orientation
        XCUIDevice.shared.orientation = .portrait
        defer {
            if previousOrientation.isValidInterfaceOrientation { XCUIDevice.shared.orientation = previousOrientation }
        }
        let app = launch(); defer { app.terminate() }
        app.buttons["deckBrowse"].tap()
        seekSource(app, fraction: 0.225)
        app.buttons["deckEditSelected"].tap()

        let tools = app.descendants(matching: .any)["deckEditingTools"].firstMatch
        XCTAssertTrue(tools.waitForExistence(timeout: 10))
        XCTAssertFalse(app.descendants(matching: .any)["deckEditingToolsDisclosure"].firstMatch.exists)
        if !tools.isHittable { app.scrollViews.firstMatch.swipeUp() }
        tools.tap()
        for title in ["Set start to playhead", "Set end to playhead", "Split at playhead"] {
            XCTAssertTrue(app.buttons[title].exists)
        }
        let replay = app.descendants(matching: .any).matching(NSPredicate(
            format: "identifier == %@ OR label == %@", "deckReplayPreviousRally", "Replaying previous rally"
        )).firstMatch
        XCTAssertTrue(replay.exists)
        if !replay.isHittable { app.scrollViews.firstMatch.swipeUp() }
        replay.tap()

        app.buttons["deckBrowse"].tap()
        let row = app.buttons["deckRallyRow-R002"]
        XCTAssertTrue(row.waitForExistence(timeout: 10))
        XCTAssertTrue(row.label.contains("Replay of rally 1") || row.staticTexts["Replay of rally 1"].exists)
    }

    @MainActor func testServeWarningClearsWhenSideIsChosen() {
        let app = launch(); defer { app.terminate() }
        let warning = app.descendants(matching: .any)["deckBoundsServe-S09"].firstMatch
        XCTAssertTrue(app.staticTexts["Rally 2"].waitForExistence(timeout: 10))
        XCTAssertFalse(warning.exists)
        for number in 3...5 {
            app.buttons["Next rally"].tap()
            XCTAssertTrue(app.staticTexts["Rally \(number)"].waitForExistence(timeout: 5))
        }
        XCTAssertTrue(warning.waitForExistence(timeout: 5))
        XCTAssertFalse(app.descendants(matching: .any)["deckBoundsServe-S10"].exists)
        app.buttons.matching(NSPredicate(format: "label == %@", "Near")).firstMatch.tap()
        XCTAssertTrue(warning.waitForNonExistence(timeout: 5))
    }

    @MainActor func testAddAndRemoveSideSwitchFromRallies() {
        let app = launch(); defer { app.terminate() }
        app.buttons["deckBrowse"].tap()
        seekSource(app, fraction: 0.225)
        app.buttons["deckEditSelected"].tap()

        let tools = app.descendants(matching: .any)["deckEditingTools"].firstMatch
        XCTAssertTrue(tools.waitForExistence(timeout: 10))
        tools.tap()
        app.buttons["Add team switch before this rally"].tap()
        let focusedSwitch = app.descendants(matching: .any)["deckBoundsSwitch-X001"].firstMatch
        XCTAssertTrue(focusedSwitch.waitForExistence(timeout: 10))
        XCTAssertEqual(focusedSwitch.label, "Side switch at 0:03.4")
        tools.tap()
        app.buttons["Remove team switch before this rally"].tap()
        XCTAssertFalse(focusedSwitch.exists)
        tools.tap()
        app.buttons["Add team switch before this rally"].tap()

        app.buttons["deckBrowse"].tap()
        let added = app.buttons["deckSourceSwitch-X001"]
        let existing = app.buttons["deckSourceSwitch-W01"]
        let rally = app.buttons["deckRallyRow-R002"]
        XCTAssertTrue(added.waitForExistence(timeout: 10))
        XCTAssertTrue(existing.exists)
        XCTAssertTrue(rally.label.contains("0 : 2"), "The first serve in the leading padding uses the switched sides")
        added.tap()
        app.buttons["deckRemoveSideSwitch"].tap()
        XCTAssertFalse(added.exists)
        XCTAssertTrue(existing.exists)
        XCTAssertTrue(rally.label.contains("1 : 1"))
    }

    @MainActor private func seekSource(_ app: XCUIApplication, fraction: Double) {
        let position = min(2, max(0, fraction * 2))
        let index = min(1, Int(position))
        let column = app.otherElements["deckSourceTimelineColumn-\(index)"]
        XCTAssertTrue(column.waitForExistence(timeout: 10))
        let scale = column.frame.width / 44
        let height = max(1, column.frame.height)
        let y = (8 * scale + (height - 16 * scale) * CGFloat(position - Double(index))) / height
        column.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: y)).tap()
    }
    @MainActor private func seekMissing(_ app: XCUIApplication, fraction: Double) {
        let position = min(3, max(0, fraction * 3))
        let index = min(2, Int(position))
        let row = app.otherElements["deckAddTimelineRow-\(index)"]
        XCTAssertTrue(row.waitForExistence(timeout: 10))
        row.coordinate(withNormalizedOffset: CGVector(dx: position - Double(index), dy: 0.5)).tap()
    }
    @MainActor func testAddStaysInlineAndCancellationDoesNotCreateARally() {
        let app = launch(); defer { app.terminate() }
        XCTAssertTrue(app.staticTexts["deckReviewCount"].label.hasPrefix("Reviewing "))
        XCTAssertEqual(app.buttons["deckBrowse"].label, "All rallies (6)")
        XCTAssertFalse(app.progressIndicators.firstMatch.exists)
        app.buttons["deckBrowse"].tap()
        seekSource(app, fraction: 0.22)
        app.buttons["deckAddMissing"].tap()
        let mark = app.buttons["deckAddMark"]
        XCTAssertTrue(mark.waitForExistence(timeout: 10))
        XCTAssertTrue(mark.label.hasPrefix("Mark start at "))
        XCTAssertFalse(mark.isEnabled)
        XCTAssertFalse(app.buttons["deckAddReset"].isEnabled)
        XCTAssertTrue(app.buttons["deckPlay"].isHittable, "The original player stays available above the inline picker")
        XCTAssertFalse(app.navigationBars["Add missing rally"].exists)
        XCTAssertFalse(app.sliders["deckAddSourceSeek"].exists)
        seekMissing(app, fraction: 0.675)
        let enabled = XCTNSPredicateExpectation(predicate: NSPredicate(format: "enabled == true"), object: mark)
        XCTAssertEqual(XCTWaiter.wait(for: [enabled], timeout: 10), .completed)
        mark.tap()
        XCTAssertEqual(mark.label, "Mark end & add rally")
        XCTAssertFalse(mark.isEnabled)
        app.buttons["deckAddCancel"].tap()
        XCTAssertEqual(app.staticTexts["deckReviewCount"].label, "All rallies")
        app.buttons["deckBrowse"].tap()
        XCTAssertEqual(app.buttons["deckBrowse"].label, "All rallies (6)", "Marking and cancellation must not create a rally")
        app.buttons["deckBrowse"].tap()
        app.buttons["deckAddMissing"].tap()
        XCTAssertTrue(app.buttons["deckAddMark"].label.hasPrefix("Mark start at "), "Reopening starts a fresh selection")
    }
    @MainActor func testMarkStartThenEndAddsAndImmediatelyOpensRallyEditing() {
        let app = launch(); defer { app.terminate() }
        app.buttons["deckBrowse"].tap()
        app.buttons["deckAddMissing"].tap()
        XCTAssertFalse(app.sliders["deckAddSourceSeek"].exists)
        seekMissing(app, fraction: 0.675)
        let mark = app.buttons["deckAddMark"]
        mark.tap()
        let start = app.staticTexts["deckAddStartTime"].label
        seekMissing(app, fraction: 0.22)
        XCTAssertFalse(mark.isEnabled, "An end before the start cannot add a rally")
        XCTAssertEqual(app.staticTexts["deckAddStartTime"].label, start)
        seekMissing(app, fraction: 0.71)
        XCTAssertTrue(mark.isEnabled)
        mark.tap()
        XCTAssertTrue(app.otherElements["deckTrimStart"].waitForExistence(timeout: 10) || app.buttons["deckTrimStart"].exists)
        XCTAssertFalse(app.buttons["deckAddMark"].exists)
        XCTAssertTrue(app.staticTexts["deckReviewCount"].label.hasPrefix("Editing rally "))
        XCTAssertEqual(app.buttons["deckBrowse"].label, "Review rallies")
        app.buttons["deckBrowse"].tap()
        XCTAssertEqual(app.buttons["deckBrowse"].label, "All rallies (7)")
        app.buttons["deckBrowse"].tap()
        XCTAssertEqual(app.staticTexts["deckReviewCount"].label, "All rallies")
    }
    @MainActor func testTwoColumnSourceSeekingAndReviewModeForPendingRallies() {
        let app = launch(); defer { app.terminate() }
        app.buttons["deckBrowse"].tap()
        XCTAssertEqual(app.staticTexts["deckReviewCount"].label, "All rallies")
        XCTAssertFalse(app.sliders["deckSourceSeek"].exists)
        seekSource(app, fraction: 0.775)
        XCTAssertTrue(app.buttons["deckRallyRow-R005"].isSelected)
        XCTAssertEqual(app.buttons["deckRallyRow-R005"].value as? String, "List center")
        XCTAssertEqual(app.buttons["deckEditSelected"].label, "Edit rally 5")
        app.buttons["deckEditSelected"].tap()
        XCTAssertTrue(app.staticTexts["deckReviewCount"].label.hasPrefix("Reviewing "))
        XCTAssertEqual(app.buttons["deckBrowse"].label, "All rallies (6)")
        app.buttons["deckBrowse"].tap()
        app.buttons["deckToggleSourceTimeline"].tap()
        XCTAssertFalse(app.otherElements["deckSourceTimelineColumn-0"].exists)
        XCTAssertFalse(app.otherElements["deckSourceTimelineColumn-1"].exists)
        app.buttons["deckToggleSourceTimeline"].tap()
        seekSource(app, fraction: 0.075)
        XCTAssertTrue(app.buttons["deckRallyRow-R001"].isSelected)
        app.buttons["deckEditSelected"].tap()
        XCTAssertEqual(app.staticTexts["deckReviewCount"].label, "Editing rally 1")
        XCTAssertEqual(app.buttons["deckBrowse"].label, "Review rallies")
    }

    @MainActor func testManualListScrollingMovesOneDiamondWithoutSeekingTheVideo() {
        let app = launch(); defer { app.terminate() }
        app.buttons["deckBrowse"].tap()
        seekSource(app, fraction: 0)
        let playhead = app.staticTexts["deckPlayhead"].label
        let marked = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH %@ AND value == %@", "deckRallyRow-", "List center"))
        XCTAssertEqual(marked.count, 1)
        let before = marked.firstMatch.identifier
        app.scrollViews.firstMatch.swipeUp()
        XCTAssertEqual(app.staticTexts["deckPlayhead"].label, playhead)
        XCTAssertEqual(marked.count, 1)
        XCTAssertNotEqual(marked.firstMatch.identifier, before)
        let center = marked.firstMatch.identifier
        app.buttons["workspace-editor-tab"].tap()
        app.buttons["workspace-rallies-tab"].tap()
        XCTAssertEqual(marked.firstMatch.identifier, center)
        XCTAssertEqual(app.staticTexts["deckPlayhead"].label, playhead)
        seekSource(app, fraction: 0.775)
        XCTAssertEqual(app.buttons["deckRallyRow-R005"].value as? String, "List center")
        XCTAssertTrue(app.buttons["deckRallyRow-R005"].isSelected)
    }

    @MainActor func testOrdinaryTapOpensTheCurrentlySelectedRally() {
        let app = launch(); defer { app.terminate() }
        app.buttons["deckBrowse"].tap()
        let first = app.buttons["deckRallyRow-R001"]
        first.tap()
        XCTAssertTrue(first.isSelected)
        XCTAssertEqual(app.staticTexts["deckReviewCount"].label, "All rallies")
        first.tap()
        XCTAssertEqual(app.staticTexts["deckReviewCount"].label, "Editing rally 1")
        app.buttons["deckBrowse"].tap()
        XCTAssertEqual(app.buttons["deckBrowse"].label, "All rallies (6)")
        app.buttons["deckBrowse"].tap()
        first.doubleTap()
        XCTAssertEqual(app.staticTexts["deckReviewCount"].label, "Editing rally 1")
        app.buttons["deckBrowse"].tap()
        app.buttons["deckBrowse"].tap()
        seekSource(app, fraction: 0.775)
        app.buttons["deckRallyRow-R005"].tap()
        XCTAssertTrue(app.staticTexts["deckReviewCount"].label.hasPrefix("Reviewing "))
        XCTAssertEqual(app.buttons["deckBrowse"].label, "All rallies (6)", "Opening cannot make a review decision")
    }

}
