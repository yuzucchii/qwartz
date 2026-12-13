import AppKit
import SwiftUI
import Testing

@testable import Qwartz

/// Renders each screen in a hosting view so view code actually runs (no worker, no clicks). This catches
/// crashes and runaway layouts in bodies; it doesn't check how anything looks.
@MainActor
struct ViewSmokeTests {
    private func render(_ app: AppModel) {
        let host = NSHostingView(rootView: ContentView().environment(app))
        host.frame = NSRect(x: 0, y: 0, width: 1200, height: 800)
        host.layoutSubtreeIfNeeded()
        host.display()
    }

    private func makeApp() throws -> AppModel {
        let defaults = try TestSupport.defaults()
        let settings = AppSettings(
            defaults: defaults,
            environment: ["QWARTZ_NO_AUTOSTART": "1", "QWARTZ_MODELS_DIR": "/nonexistent/models"])
        // History imports from the output folder when it appears: never the real ~/Pictures/Qwartz.
        settings.outputFolderPath = try TestSupport.temporaryDirectory().path
        return AppModel(settings: settings)
    }

    @Test func everySectionRenders() throws {
        let app = try makeApp()
        for section in AppSection.allCases {
            app.section = section
            render(app)
        }
    }

    @Test func settingsRenders() throws {
        let app = try makeApp()
        let host = NSHostingView(rootView: SettingsView().environment(app))
        host.frame = NSRect(x: 0, y: 0, width: 540, height: 900)
        host.layoutSubtreeIfNeeded()
        host.display()
    }

    @Test func historyRendersItsRows() async throws {
        let app = try makeApp()
        let folder = try TestSupport.temporaryDirectory()
        let image = folder.appending(path: "gen.png")
        try TestSupport.writePNG(width: 64, height: 64, to: image)
        try JSONSerialization.data(withJSONObject: ["prompt": "a fox", "seed": 1]).write(to: folder.appending(path: "gen.metadata.json"))
        app.settings.outputFolderPath = folder.path
        app.section = .history
        render(app)
        #expect(await TestSupport.eventually { app.history.items().count == 1 })
    }

    /// Tests run inside the app, which must not open its own window over the user's work.
    @Test func theTestHostShowsNoWindow() {
        let shown = NSApp.windows.filter { window in
            window.isVisible && NSScreen.screens.contains { $0.frame.intersects(window.frame) }
        }
        #expect(shown.isEmpty, "on a display: \(shown.map { "\($0.title) \($0.frame)" })")
    }

    @Test func moveToTrashAsksFirst() async throws {
        let app = try makeApp()
        let image = try TestSupport.temporaryDirectory().appending(path: "gen.png")
        try TestSupport.writePNG(width: 64, height: 64, to: image)
        try JSONSerialization.data(withJSONObject: ["prompt": "a fox", "seed": 1])
            .write(to: image.deletingPathExtension().appendingPathExtension("metadata.json"))
        app.settings.outputFolderPath = image.deletingLastPathComponent().path
        app.section = .history
        // An off-screen window: a confirmation dialog presents as a sheet on it.
        let window = TestSupport.OffscreenWindow(size: NSSize(width: 1200, height: 800))
        window.contentView = NSHostingView(rootView: ContentView().environment(app))
        window.orderFrontRegardless()
        defer { window.close() }
        #expect(await TestSupport.eventually { app.history.items().count == 1 })
        app.requestTrash(app.history.items()[0])
        #expect(await TestSupport.eventually(within: .seconds(5)) { window.attachedSheet != nil })
        TestSupport.expectOffscreen(window)
        app.cancelTrash()
        #expect(await TestSupport.eventually(within: .seconds(5)) { window.attachedSheet == nil })
        #expect(app.history.items().count == 1)
    }

    @Test func editRendersWithAReferenceAndAMask() throws {
        let app = try makeApp()
        let folder = try TestSupport.temporaryDirectory()
        let image = folder.appending(path: "photo.png")
        try TestSupport.writePNG(width: 300, height: 200, to: image)
        app.useAsReference(image)
        app.edit.beginStroke(at: CGPoint(x: 0.2, y: 0.2))
        app.edit.extendStroke(to: CGPoint(x: 0.8, y: 0.8))
        app.edit.tool = .eraser
        app.edit.beginStroke(at: CGPoint(x: 0.5, y: 0.5))
        render(app)
        #expect(app.section == .edit)
    }
}
