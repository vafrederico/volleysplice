import Foundation
import XCTest

/// Verify the processed host application's plist, including Xcode generation
/// and device-qualified keys, rather than duplicating a Swift layout decision.
final class AppOrientationDeclarationTests: XCTestCase {
    func testIPadSupportsAllOrientationsAndIPhoneRetainsPortraitAndLandscape() throws {
        // Bundle.infoDictionary resolves device-qualified keys for the current
        // phone, hiding the iPad declaration. Inspect the processed plist bytes.
        let data = try Data(contentsOf: Bundle.main.bundleURL.appendingPathComponent("Info.plist"))
        let info = try XCTUnwrap(PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any])
        XCTAssertEqual(info["CFBundleIdentifier"] as? String, "com.volleysplice.VolleySplice")
        let landscapes = Set(["UIInterfaceOrientationLandscapeLeft", "UIInterfaceOrientationLandscapeRight"])
        let allOrientations = landscapes.union(["UIInterfaceOrientationPortrait", "UIInterfaceOrientationPortraitUpsideDown"])
        let tablet = try XCTUnwrap(info["UISupportedInterfaceOrientations~ipad"] as? [String])
        XCTAssertEqual(Set(tablet), allOrientations)
        XCTAssertEqual(tablet.count, 4)
        let phone = try XCTUnwrap((info["UISupportedInterfaceOrientations~iphone"] ?? info["UISupportedInterfaceOrientations"]) as? [String])
        XCTAssertEqual(Set(phone), landscapes.union(["UIInterfaceOrientationPortrait"]))
        XCTAssertEqual(phone.count, 3)
        XCTAssertNil(info["UIRequiresFullScreen"],
                     "iPad supports both portrait and landscape without legacy full-screen lock")
        XCTAssertNil(info["UIRequiresFullScreenIgnoredStartingWithVersion"])
    }
}
