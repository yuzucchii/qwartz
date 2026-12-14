import AppKit
import SwiftUI

@main
struct QwartzApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        Window("Qwartz", id: "main") {
            ContentView()
                .environment(delegate.app)
        }
        .defaultSize(width: 1200, height: 800)
        // Tests run hosted in the app (QWARTZ_NO_AUTOSTART=1); its window would sit over the user's work.
        .defaultLaunchBehavior(ProcessInfo.processInfo.environment["QWARTZ_NO_AUTOSTART"] == "1" ? .suppressed : .automatic)
        .commands {
            WorkerCommands(app: delegate.app)
        }

        Window("Image Worker Log", id: WorkerLogView.windowID) {
            WorkerLogView(role: .image)
                .environment(delegate.app)
        }
        .defaultSize(width: 800, height: 500)

        Window("Chat Worker Log", id: WorkerLogView.chatWindowID) {
            WorkerLogView(role: .chat)
                .environment(delegate.app)
        }
        .defaultSize(width: 800, height: 500)

        Settings {
            SettingsView()
                .environment(delegate.app)
        }
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let app: AppModel = {
        let settings = AppSettings()
        return AppModel(
            settings: settings, history: .forApp(environment: settings.environment),
            chats: .forApp(environment: settings.environment))
    }()

    func applicationDidFinishLaunching(_ notification: Notification) {
        app.startSampling()
        guard app.autostartAllowed else { return }
        Task { await app.startWorker() }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        app.autostartAllowed  // hosting tests, there's no main window and test windows come and go
    }

    /// Asks before quitting during an install (it pauses, and Resume picks it up), then gives both workers a chance to
    /// finish cleanly (each cancels running work and frees its model). The chat's turn stops first.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        var pauseInstall = false
        if let install = app.library.runningInstall {
            let alert = NSAlert()
            alert.messageText = "An install is running (\(Self.progress(of: install))). Quit and pause it?"
            alert.informativeText = "Resume it from the Models screen. Files already downloaded are kept."
            alert.addButton(withTitle: "Quit")
            alert.addButton(withTitle: "Cancel")
            guard alert.runModal() == .alertFirstButtonReturn else { return .terminateCancel }
            pauseInstall = true
        }
        guard pauseInstall || app.client != nil || app.chatClient != nil else { return .terminateNow }
        Task {
            if pauseInstall { await app.library.pauseAll() }
            await app.stopWorkers()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    /// "4.1 of 6.0 GB".
    private static func progress(of install: ModelLibrary.Install) -> String {
        if case .running(let done, let total, _) = install.state, total > 0 {
            return MemoryText.disk(done, of: total)
        }
        return MemoryText.disk(0, of: install.expectedBytes)
    }
}

struct WorkerCommands: Commands {
    let app: AppModel
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        CommandMenu("Worker") {
            Button("Restart Image Worker") {
                Task { await app.restartWorker() }
            }
            .keyboardShortcut("r", modifiers: [.command, .shift])
            Button("Unload Image Model") {
                Task { await app.unload() }
            }
            .disabled(!app.canUnload)
            Button("Show Image Worker Log") {
                openWindow(id: WorkerLogView.windowID)
            }
            .keyboardShortcut("l", modifiers: [.command, .option])
            Divider()
            Button("Restart Chat Worker") {
                Task { await app.restartChatWorkerByUser() }
            }
            Button("Unload Chat Model") {
                Task { await app.unloadChatModel() }
            }
            .disabled(!app.canUnloadChat)
            Button("Show Chat Worker Log") {
                openWindow(id: WorkerLogView.chatWindowID)
            }
            #if DEBUG
                Divider()
                Button("Simulate Image Worker Crash (SIGKILL)") {
                    Task { await app.simulateCrash() }
                }
                .disabled(!app.workerState.isRunning)
                Button("Simulate Chat Worker Crash (SIGKILL)") {
                    Task { await app.simulateChatCrash() }
                }
                .disabled(!app.chatWorkerState.isRunning)
            #endif
        }
    }
}
