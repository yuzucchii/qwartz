import SwiftUI

struct ContentView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        NavigationSplitView {
            List(AppSection.allCases, selection: sectionBinding) { section in
                Label(section.title, systemImage: section.icon).tag(section)
            }
            .navigationSplitViewColumnWidth(min: 150, ideal: 170, max: 220)
        } detail: {
            VStack(spacing: 0) {
                WorkerBanner()
                switch app.section {
                case .generate:
                    GenerateView()
                case .edit:
                    EditView()
                case .history:
                    HistoryView()
                        .modelContainer(app.history.container)
                case .chat:
                    ChatView()
                case .models:
                    ModelsView()
                }
                Divider()
                StatusBar()
            }
        }
    }
}

extension ContentView {
    /// The sidebar list's selection is optional; the app model's section isn't.
    private var sectionBinding: Binding<AppSection?> {
        Binding(get: { app.section }, set: { if let section = $0 { app.section = section } })
    }
}

/// Problems with either worker (image, then chat), with the action that fixes each one.
struct WorkerBanner: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(spacing: 0) {
            imageBanner
            chatBanner
        }
    }

    @ViewBuilder private var imageBanner: some View {
        if case .crashed(let exit) = app.workerState {
            banner(
                color: .red, symbol: "exclamationmark.octagon.fill", title: summary(exit, worker: "The image worker"),
                detail: lastLines(exit.logTail)
            ) {
                Button("Show Image Log") { openWindow(id: WorkerLogView.windowID) }
                Button("Restart Image Worker") { Task { await app.restartWorker() } }
            }
        } else if let problem = app.launchProblem {
            banner(color: .orange, symbol: "exclamationmark.triangle.fill", title: "The image worker couldn't start.", detail: problem) {
                SettingsLink { Text("Open Settings…") }
                Button("Try Again") { Task { await app.startWorker() } }
            }
        } else if app.workerState == .stopped, app.client == nil, !app.autostartAllowed {
            banner(color: .secondary, symbol: "pause.circle", title: "The image worker isn't running.", detail: nil) {
                Button("Start Image Worker") { Task { await app.startWorker() } }
            }
        } else if let message = app.queue.message {
            banner(color: .orange, symbol: "exclamationmark.circle.fill", title: message, detail: nil) {
                Button("Dismiss") { app.queue.message = nil }
            }
        }
    }

    /// The chat worker's own: a crash (a message restarts it once by itself; this is for the rest) or a failed start.
    @ViewBuilder private var chatBanner: some View {
        if case .crashed(let exit) = app.chatWorkerState {
            banner(
                color: .red, symbol: "exclamationmark.octagon.fill", title: summary(exit, worker: "The chat worker"),
                detail: lastLines(exit.logTail)
            ) {
                Button("Show Chat Log") { openWindow(id: WorkerLogView.chatWindowID) }
                Button("Restart Chat Worker") { Task { await app.restartChatWorkerByUser() } }
            }
        } else if let problem = app.chatLaunchProblem {
            banner(color: .orange, symbol: "exclamationmark.triangle.fill", title: "The chat worker couldn't start.", detail: problem) {
                Button("Show Chat Log") { openWindow(id: WorkerLogView.chatWindowID) }
                Button("Try Again") { Task { await app.startChatWorker() } }
            }
        }
    }

    /// The exit's summary, naming which worker it was.
    private func summary(_ exit: WorkerExit, worker: String) -> String {
        exit.summary.replacingOccurrences(of: "The worker", with: worker)
    }

    private func lastLines(_ lines: [String]) -> String? {
        let useful = lines.filter { !$0.hasPrefix("---") }.suffix(3)
        return useful.isEmpty ? nil : useful.joined(separator: "\n")
    }

    private func banner(
        color: Color, symbol: String, title: String, detail: String?,
        @ViewBuilder actions: () -> some View
    ) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: symbol).foregroundStyle(color).font(.title3)
            VStack(alignment: .leading, spacing: 4) {
                Text(title).fontWeight(.medium)
                if let detail {
                    Text(detail).font(.caption.monospaced()).foregroundStyle(.secondary).lineLimit(4).textSelection(.enabled)
                }
            }
            Spacer()
            actions()
        }
        .padding(10)
        .background(color.opacity(0.12))
    }
}

/// Each worker (Image and Chat) with its state, its model and its memory, then the Mac's resources.
struct StatusBar: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        HStack(spacing: 14) {
            imageStatus
            Divider().frame(height: 12)
            chatStatus
            Spacer(minLength: 8)
            if let system = app.system {
                Text("Memory \(MemoryText.bytes(Double(system.memoryUsed))) of \(MemoryText.bytes(Double(system.memoryTotal)))")
                    .foregroundStyle(pressureColor(system.pressure))
                    .help("Memory pressure: \(system.pressure.rawValue)")
                Text("Swap \(MemoryText.bytes(Double(system.swapUsed)))")
                if let cpu = system.cpuUsage {
                    Text("CPU \(Int((cpu * 100).rounded()))%")
                }
                if system.thermal != .nominal {
                    Text("Thermal \(system.thermal.label)").foregroundStyle(.orange)
                }
            }
        }
        .lineLimit(1)
        .font(.caption)
        .monospacedDigit()
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
    }

    private var imageStatus: some View {
        HStack(spacing: 6) {
            Circle().fill(Self.color(app.workerState)).frame(width: 8, height: 8)
            Text("Image").fontWeight(.medium)
            Text(Self.stateText(app.workerState, loaded: app.loaded != nil))
            if let loaded = app.loaded {
                Text(modelText(loaded)).foregroundStyle(.secondary)
                Button("Unload") { Task { await app.unload() } }
                    .buttonStyle(.link)
                    .disabled(!app.canUnload)
            } else if let note = app.statusNote {
                Text(note).foregroundStyle(.secondary).help(note)
            }
            if let active = app.workerStats?.mlxActiveGb {
                Text("MLX \(MemoryText.worker(gb: active))").help("Memory MLX holds for the image model (active), from the worker")
            }
            if let footprint = app.system?.workerFootprint {
                Text(MemoryText.bytes(Double(footprint))).help("The image worker process's memory footprint")
            }
        }
    }

    private var chatStatus: some View {
        HStack(spacing: 6) {
            Circle().fill(Self.color(app.chatWorkerState)).frame(width: 8, height: 8)
            Text("Chat").fontWeight(.medium)
            Text(Self.stateText(app.chatWorkerState, loaded: app.chatLoaded != nil))
            if let loaded = app.chatLoaded {
                Text(loaded.bits.map { "\(loaded.label) (\($0)-bit)" } ?? loaded.label).foregroundStyle(.secondary)
                Button("Unload") { Task { await app.unloadChatModel() } }
                    .buttonStyle(.link)
                    .disabled(!app.canUnloadChat)
            } else if let note = app.chatStatusNote {
                Text(note).foregroundStyle(.secondary).help(note)
            }
            if let footprint = app.system?.chatFootprint {
                Text(MemoryText.bytes(Double(footprint))).help("The chat worker process's memory footprint")
            }
        }
    }

    private static func stateText(_ state: WorkerState, loaded: Bool) -> String {
        switch state {
        case .stopped: "Stopped"
        case .starting: "Starting…"
        case .idle: loaded ? "Ready" : "Ready (no model loaded)"
        case .loading: "Loading model…"
        case .busy: "Working…"
        case .crashed: "Crashed"
        }
    }

    private static func color(_ state: WorkerState) -> Color {
        switch state {
        case .stopped: .gray
        case .starting, .loading: .yellow
        case .idle: .green
        case .busy: .blue
        case .crashed: .red
        }
    }

    private func modelText(_ loaded: AppModel.LoadedModel) -> String {
        let label = app.model(loaded.key)?.label ?? loaded.key
        var details: [String] = []
        if let bits = loaded.bits { details.append("\(bits)-bit") }
        if loaded.lowRam { details.append("low RAM") }
        return details.isEmpty ? label : "\(label) (\(details.joined(separator: ", ")))"
    }

    private func pressureColor(_ pressure: SystemSnapshot.Pressure) -> Color {
        switch pressure {
        case .normal: .primary
        case .warning: .orange
        case .critical: .red
        }
    }
}
