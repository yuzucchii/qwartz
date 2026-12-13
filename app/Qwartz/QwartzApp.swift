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
        .commands {
            WorkerCommands(app: delegate.app)
        }

        Window("Worker Log", id: WorkerLogView.windowID) {
            WorkerLogView()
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
        return AppModel(settings: settings, history: .forApp(environment: settings.environment))
    }()

    func applicationDidFinishLaunching(_ notification: Notification) {
        app.startSampling()
        guard app.autostartAllowed else { return }
        Task { await app.startWorker() }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    /// Give the worker a chance to finish cleanly (it cancels running work and frees the model).
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard app.client != nil else { return .terminateNow }
        Task {
            await app.stopWorker()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }
}

struct WorkerCommands: Commands {
    let app: AppModel
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        CommandMenu("Worker") {
            Button("Restart Worker") {
                Task { await app.restartWorker() }
            }
            .keyboardShortcut("r", modifiers: [.command, .shift])
            Button("Unload Model") {
                Task { await app.unload() }
            }
            .disabled(app.loaded == nil || app.workerState != .idle)
            Divider()
            Button("Show Worker Log") {
                openWindow(id: WorkerLogView.windowID)
            }
            .keyboardShortcut("l", modifiers: [.command, .option])
            #if DEBUG
                Divider()
                Button("Simulate Worker Crash (SIGKILL)") {
                    Task { await app.simulateCrash() }
                }
                .disabled(!app.workerState.isRunning)
            #endif
        }
    }
}
