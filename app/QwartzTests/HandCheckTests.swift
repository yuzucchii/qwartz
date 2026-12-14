import AppKit
import SwiftUI
import Testing

@testable import Qwartz

/// The plan's hand checks (Task 5 step 3, Task 10 step 1), as far as they can run inside the test process:
/// the real screens in an off-screen window (it never appears on a display), driven through the right-click menu path, the dialog's buttons and
/// Settings' switches. SwiftUI only takes clicks and drags in an active key window, which would take the user's
/// focus, so selecting a grid cell, the detail pane's More menu and Reuse Settings button, the Settings pickers
/// and painting a mask with the mouse were checked on screen (docs/RECON.md §16). Nothing here touches the user's screen,
/// Trash or folders: files go to temporary folders, and "Trash" is one of them.
@MainActor
struct HandCheckTests {
    // MARK: Harness

    private func makeApp(defaults: UserDefaults? = nil, history: HistoryStore? = nil, output: URL) throws -> AppModel {
        let defaults = try defaults ?? TestSupport.defaults()
        let settings = AppSettings(
            defaults: defaults,
            environment: [
                "QWARTZ_WORKER_DIR": TestSupport.workerDirectory.path,
                "QWARTZ_ENGINE": "fake",
                "QWARTZ_NO_AUTOSTART": "1",
                "QWARTZ_LOG_FILE": output.appending(path: "worker.log").path,
                "QWARTZ_CHAT_LOG_FILE": output.appending(path: "chat-worker.log").path,
                "QWARTZ_MODELS_DIR": "/nonexistent/models",
            ],
            physicalMemoryGB: 16, tokenStore: MemoryTokenStore())
        settings.outputFolderPath = output.path
        return AppModel(settings: settings, history: history)
    }

    /// An in-memory History whose Trash is a temporary folder.
    private func history() throws -> (HistoryStore, trash: URL) {
        let trash = try TestSupport.temporaryDirectory()
        let store = HistoryStore(container: try HistoryStore.makeContainer(inMemory: true)) { url in
            try FileManager.default.moveItem(at: url, to: trash.appending(path: url.lastPathComponent))
        }
        return (store, trash)
    }

    /// An off-screen window showing `view`. Close it when done.
    private func window(_ view: some View, app: AppModel, size: NSSize = NSSize(width: 1200, height: 800)) -> NSWindow {
        let window = TestSupport.OffscreenWindow(size: size)
        window.contentView = NSHostingView(rootView: view.environment(app).modelContainer(app.history.container))
        window.orderFrontRegardless()
        window.layoutIfNeeded()
        #expect(window.frame.maxX < 0 && window.frame.maxY < 0, "the window stays off every screen: \(window.frame)")
        return window
    }

    private func allViews(_ root: NSView) -> [NSView] { [root] + root.subviews.flatMap(allViews) }

    private func mouse(_ type: NSEvent.EventType, at point: NSPoint, in window: NSWindow) -> NSEvent {
        NSEvent.mouseEvent(
            with: type, location: point, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
            windowNumber: window.windowNumber, context: nil, eventNumber: 0, clickCount: 1,
            pressure: type == .leftMouseUp ? 0 : 1)!
    }

    /// The grid cells: each point where a right-click opens History's context menu, one per cell, left to right
    /// and top to bottom (newest first). SwiftUI only takes clicks in an active key window, which would take
    /// the user's focus, but a right-click asks the view for its menu, and that works off-screen.
    private func cells(in window: NSWindow) -> [(point: NSPoint, menu: NSMenu)] {
        let host = window.contentView!
        var found: [(point: NSPoint, menu: NSMenu)] = []
        for y in stride(from: host.bounds.maxY - 10, to: 0, by: -20) {
            for x in stride(from: 10.0, to: host.bounds.maxX, by: 20) {
                let point = NSPoint(x: x, y: y)
                // A right-click goes up from the view under the pointer until one offers a menu.
                let event = mouse(.rightMouseDown, at: point, in: window)
                guard let view = host.hitTest(point),
                    let menu = sequence(first: view, next: \.superview).lazy.compactMap({ $0.menu(for: event) }).first,
                    menu.items.contains(where: { $0.title == "Move to Trash…" })
                else { continue }
                // One point per cell: cells are 150 wide and at least 150 tall.
                if !found.contains(where: { abs($0.point.x - x) < 150 && abs($0.point.y - y) < 150 }) {
                    found.append((point, menu))
                }
            }
        }
        return found
    }

    /// The Edit screen's reference thumbnails, left to right, each with its right-click menu.
    private func referenceMenus(in window: NSWindow) -> [NSMenu] {
        let host = window.contentView!
        let event = { (point: NSPoint) in self.mouse(.rightMouseDown, at: point, in: window) }
        func referenceMenu(at point: NSPoint) -> NSMenu? {
            guard let view = host.hitTest(point),
                let menu = sequence(first: view, next: \.superview).lazy.compactMap({ $0.menu(for: event(point)) }).first,
                menu.items.contains(where: { $0.title == "Make First (Image to Edit)" })
            else { return nil }
            return menu
        }
        // A coarse scan finds the strip's row; thumbnails are 64 points, far bigger than the 8-point grid.
        var row: CGFloat?
        search: for y in stride(from: 4.0, to: host.bounds.maxY, by: 8) {
            for x in stride(from: 4.0, to: host.bounds.maxX, by: 8) where referenceMenu(at: NSPoint(x: x, y: y)) != nil {
                row = y
                break search
            }
        }
        guard let row else { return [] }
        // Then every point along that row: a point with no thumbnail ends one, so any spacing between them works.
        var menus: [NSMenu] = []
        var inThumbnail = false
        for x in stride(from: 0.5, to: host.bounds.maxX, by: 1) {
            let menu = referenceMenu(at: NSPoint(x: x, y: row))
            if let menu, !inThumbnail { menus.append(menu) }
            inThumbnail = menu != nil
        }
        return menus
    }

    /// Presses the item titled `title` in `menu` the way choosing it would. False if there's no such item or
    /// it's disabled.
    private func choose(_ title: String, in menu: NSMenu) -> Bool {
        guard let index = enabledIndex(of: title, in: menu) else { return false }
        menu.performActionForItem(at: index)
        return true
    }

    /// Whether `menu` has an item titled `title` that can be chosen.
    private func isEnabled(_ title: String, in menu: NSMenu) -> Bool {
        enabledIndex(of: title, in: menu) != nil
    }

    private func enabledIndex(of title: String, in menu: NSMenu) -> Int? {
        menu.update()
        guard let index = menu.items.firstIndex(where: { $0.title == title }), menu.items[index].isEnabled else { return nil }
        return index
    }

    private func press(_ title: String, inSheetOf window: NSWindow) throws {
        let sheet = try #require(window.attachedSheet)
        let buttons = allViews(sheet.contentView!).compactMap { $0 as? NSButton }
        let button = try #require(buttons.first { $0.title == title }, "sheet buttons: \(buttons.map(\.title))")
        button.performClick(nil)
    }

    private func sidecar(_ fields: [String: Any], for image: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: fields)
        try data.write(to: image.deletingPathExtension().appendingPathExtension("metadata.json"))
    }

    // MARK: Task 10, step 1

    /// History shows this session's and older images; Reuse Settings and Move to Trash work from the grid's
    /// context menu; the confirmation's buttons do what they say.
    @Test func historyActionsWorkThroughTheContextMenu() async throws {
        let output = try TestSupport.temporaryDirectory()
        let (history, trash) = try history()
        let app = try makeApp(history: history, output: output)
        // An older image, with a sidecar as mflux writes it.
        let older = output.appending(path: "older/test-older-image.png")
        try FileManager.default.createDirectory(at: older.deletingLastPathComponent(), withIntermediateDirectories: true)
        try TestSupport.writePNG(width: 96, height: 64, to: older)
        try sidecar(
            [
                "prompt": "an older lighthouse", "seed": 1_172_793_957, "steps": 9, "model": "Tongyi-MAI/Z-Image-Turbo",
                "created_at": "2026-12-13T05:33:53.123456", "width": 96, "height": 64,
            ], for: older)
        // This session's image, from the fake worker.
        await app.startWorker()
        let model = try #require(app.model("z-image-turbo"))
        app.generate.prompt = "a new lighthouse"
        app.generate.seedMode = .fixed
        app.generate.fixedSeed = 4242
        app.generate.stepsOverride = 3
        app.generate.useCustomSize = true
        app.generate.customWidth = 256
        app.generate.customHeight = 192
        app.queue.enqueue(app.generate.makeJobs(model: model, lowRam: true, outputFolder: app.settings.outputFolder))
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        await app.stopWorker()

        app.section = .history
        let window = window(ContentView(), app: app)
        defer { window.close() }
        #expect(await TestSupport.eventually { app.history.items().count == 2 })
        #expect(Set(app.history.items().map(\.prompt)) == ["an older lighthouse", "a new lighthouse"])

        let grid = await TestSupport.eventuallyValue { let found = cells(in: window); return found.count == 2 ? found : nil }
        let shown = try #require(grid, "the grid shows \(cells(in: window).map(\.point)) in \(window.contentView!.bounds)")

        // Reuse Settings from this session's image (newest, first).
        app.generate.prompt = ""
        app.generate.fixedSeed = 1
        app.generate.customWidth = 512
        #expect(choose("Reuse Settings", in: shown[0].menu))
        #expect(await TestSupport.eventually { app.section == .generate })
        #expect(app.generate.prompt == "a new lighthouse" && app.generate.fixedSeed == 4242)
        #expect(app.generate.customWidth == 256 && app.generate.customHeight == 192)

        // Move to Trash on the older image: the dialog appears, and Cancel keeps it.
        app.section = .history
        let olderCell = try #require(await TestSupport.eventuallyValue { cells(in: window).count == 2 ? cells(in: window)[1] : nil })
        #expect(choose("Move to Trash…", in: olderCell.menu))
        #expect(app.pendingTrash?.prompt == "an older lighthouse")
        #expect(await TestSupport.eventually { window.attachedSheet != nil }, "no confirmation dialog")
        TestSupport.expectOffscreen(window)
        try press("Cancel", inSheetOf: window)
        #expect(await TestSupport.eventually { window.attachedSheet == nil && app.pendingTrash == nil })
        #expect(FileManager.default.fileExists(atPath: older.path) && app.history.items().count == 2)

        // Again, and confirm: the image and its sidecar go to the Trash and the row leaves History.
        let again = try #require(cells(in: window).last)
        #expect(choose("Move to Trash…", in: again.menu))
        #expect(await TestSupport.eventually { window.attachedSheet != nil })
        try press("Move to Trash", inSheetOf: window)
        #expect(await TestSupport.eventually { app.history.items().map(\.prompt) == ["a new lighthouse"] })
        #expect(!FileManager.default.fileExists(atPath: older.path))
        #expect(!FileManager.default.fileExists(atPath: older.deletingPathExtension().appendingPathExtension("metadata.json").path))
        let trashed = try FileManager.default.contentsOfDirectory(atPath: trash.path).sorted()
        #expect(trashed == ["test-older-image.metadata.json", "test-older-image.png"])
        #expect(app.queue.message == nil)
    }

    /// Settings changed with their own switches, and History, are still there after a relaunch (a new app
    /// model on the same settings and History file).
    @Test func settingsAndHistorySurviveARelaunch() async throws {
        let output = try TestSupport.temporaryDirectory()
        let support = try TestSupport.temporaryDirectory()
        let suite = try TestSupport.temporaryDirectory().appending(path: "settings").path
        do {
            let app = try makeApp(
                defaults: try TestSupport.defaults(suite),
                history: .forApp(environment: [:], folder: support), output: output)
            #expect(app.history.problem == nil)
            #expect(!app.settings.previewsByDefault && app.settings.lowRam, "16 GB defaults")
            let window = window(SettingsView(), app: app, size: NSSize(width: 540, height: 900))
            defer { window.close() }
            let switches = allViews(window.contentView!).compactMap { $0 as? NSControl }.filter { "\(type(of: $0))".contains("Switch") }
            #expect(switches.count == 2, "Live preview and Low-RAM mode")
            for control in switches { control.performClick(nil) }
            #expect(await TestSupport.eventually { app.settings.previewsByDefault && !app.settings.lowRam })
            app.settings.idleUnloadMinutes = 30

            await app.startWorker()
            let model = try #require(app.model("z-image-turbo"))
            app.generate.prompt = "kept across launches"
            app.generate.stepsOverride = 2
            app.generate.useCustomSize = true
            app.generate.customWidth = 256
            app.generate.customHeight = 256
            app.queue.enqueue(app.generate.makeJobs(model: model, lowRam: true, outputFolder: app.settings.outputFolder))
            #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
            await app.stopWorker()
        }

        let relaunched = try makeApp(
            defaults: try TestSupport.defaults(suite),
            history: .forApp(environment: [:], folder: support), output: output)
        #expect(relaunched.settings.previewsByDefault && !relaunched.settings.lowRam)
        #expect(relaunched.settings.idleUnloadMinutes == 30)
        #expect(relaunched.generate.showPreviews, "the form starts from the saved default")
        let rows = relaunched.history.items()
        #expect(rows.map(\.prompt) == ["kept across launches"])
        let row = try #require(rows.first)
        relaunched.reuse(row)
        #expect(relaunched.generate.prompt == "kept across launches" && relaunched.generate.customWidth == 256)
    }

    // MARK: Task 5, step 3

    /// Task 5's reference strip: its right-click menu reorders and removes references, and offers only the
    /// moves that make sense for each thumbnail.
    @Test func theReferenceStripMenuReordersAndRemoves() async throws {
        let output = try TestSupport.temporaryDirectory()
        let app = try makeApp(output: output)
        let refs = try ["a", "b", "c"].map { name in
            let url = output.appending(path: "\(name).png")
            try TestSupport.writePNG(width: 64, height: 48, to: url)
            return url
        }
        app.edit.add(refs)
        app.section = .edit
        let window = window(ContentView(), app: app)
        defer { window.close() }
        func menus() async throws -> [NSMenu] {
            try #require(await TestSupport.eventuallyValue {
                let menus = referenceMenus(in: window)
                return menus.count == app.edit.references.count ? menus : nil
            })
        }
        let first = try await menus()
        #expect(!isEnabled("Make First (Image to Edit)", in: first[0]) && !isEnabled("Move Left", in: first[0]))
        #expect(isEnabled("Move Right", in: first[0]) && isEnabled("Remove", in: first[0]))
        #expect(!isEnabled("Move Right", in: first[2]) && isEnabled("Move Left", in: first[2]))
        #expect(choose("Make First (Image to Edit)", in: first[2]))
        #expect(app.edit.references == [refs[2], refs[0], refs[1]])
        #expect(choose("Move Right", in: try await menus()[0]))
        #expect(app.edit.references == [refs[0], refs[2], refs[1]])
        #expect(choose("Remove", in: try await menus()[2]))
        #expect(app.edit.references == [refs[0], refs[2]])
    }

    /// A painted mask reaches the worker: `<stem>.mask.png` is written, the result appears, and History keeps
    /// the mask. (The strokes are added through the form, as the canvas does: SwiftUI only takes drags in an
    /// active key window.)
    @Test func aMaskedEditRunsAndKeepsItsMask() async throws {
        let output = try TestSupport.temporaryDirectory()
        let app = try makeApp(history: try history().0, output: output)
        let photo = output.appending(path: "photo.png")
        try TestSupport.writePNG(width: 320, height: 240, to: photo)
        app.edit.add([photo])
        app.edit.prompt = "replace the lighthouse with an oak tree"
        app.edit.outputResolution = 512
        app.edit.stepsOverride = 2
        app.edit.beginStroke(at: CGPoint(x: 0.45, y: 0.2))
        app.edit.extendStroke(to: CGPoint(x: 0.55, y: 0.8))
        app.section = .edit
        let window = window(ContentView(), app: app)
        defer { window.close() }

        await app.startWorker()
        let model = try #require(app.model("qwen-image-2.1-turbo"))
        #expect(app.edit.problem(for: model) == nil)
        app.queue.enqueue(try app.edit.makeJobs(model: model, lowRam: true, outputFolder: app.settings.outputFolder))
        #expect(await TestSupport.eventually { app.queue.results.count == 1 && !app.queue.isWorking })
        await app.stopWorker()
        #expect(app.queue.message == nil)

        let result = try #require(app.queue.results.first)
        let mask = try #require(result.job.editParams?.maskPath)
        #expect(FileManager.default.fileExists(atPath: mask) && FileManager.default.fileExists(atPath: result.url.path))
        #expect(mask == result.url.deletingPathExtension().path + ".mask.png")
        let ratio = Double(try #require(result.width)) / Double(try #require(result.height))
        #expect(abs(ratio - 4.0 / 3.0) < 0.1, "the output keeps the photo's 4:3 shape (sizes round to multiples of 32)")
        let row = try #require(app.history.items().first)
        #expect(row.isEdit && row.maskPath == mask)
        window.contentView?.layoutSubtreeIfNeeded()
        window.contentView?.display()
    }
}
