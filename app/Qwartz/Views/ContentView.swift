import SwiftUI

struct ContentView: View {
    enum Section: String, CaseIterable, Identifiable {
        case generate, edit, history
        var id: String { rawValue }

        var title: String {
            switch self {
            case .generate: "Generate"
            case .edit: "Edit"
            case .history: "History"
            }
        }

        var icon: String {
            switch self {
            case .generate: "sparkles"
            case .edit: "paintbrush"
            case .history: "clock"
            }
        }
    }

    @Environment(AppModel.self) private var app
    @State private var section: Section? = .generate

    var body: some View {
        NavigationSplitView {
            List(Section.allCases, selection: $section) { section in
                Label(section.title, systemImage: section.icon).tag(section)
            }
            .navigationSplitViewColumnWidth(min: 150, ideal: 170, max: 220)
        } detail: {
            VStack(spacing: 0) {
                WorkerBanner()
                switch section ?? .generate {
                case .generate:
                    GenerateView()
                case .edit:
                    ContentUnavailableView(
                        "Edit", systemImage: "paintbrush",
                        description: Text("Reference editing with masks arrives in Milestone 4."))
                case .history:
                    ContentUnavailableView(
                        "History", systemImage: "clock",
                        description: Text("This session's images are under Generate. Full history arrives in Milestone 5."))
                }
                Divider()
                StatusBar()
            }
        }
    }
}

/// Problems with the worker, with the action that fixes each one.
struct WorkerBanner: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        if case .crashed(let exit) = app.workerState {
            banner(color: .red, symbol: "exclamationmark.octagon.fill", title: exit.summary, detail: lastLines(exit.logTail)) {
                Button("Show Log") { openWindow(id: WorkerLogView.windowID) }
                Button("Restart Worker") { Task { await app.restartWorker() } }
            }
        } else if let problem = app.launchProblem {
            banner(color: .orange, symbol: "exclamationmark.triangle.fill", title: "The worker couldn't start.", detail: problem) {
                SettingsLink { Text("Open Settings…") }
                Button("Try Again") { Task { await app.startWorker() } }
            }
        } else if app.workerState == .stopped, app.client == nil, !app.autostartAllowed {
            banner(color: .secondary, symbol: "pause.circle", title: "The worker isn't running.", detail: nil) {
                Button("Start Worker") { Task { await app.startWorker() } }
            }
        } else if let message = app.queue.message {
            banner(color: .orange, symbol: "exclamationmark.circle.fill", title: message, detail: nil) {
                Button("Dismiss") { app.queue.message = nil }
            }
        }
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

/// Worker state, the loaded model and live resource figures.
struct StatusBar: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        HStack(spacing: 14) {
            HStack(spacing: 6) {
                Circle().fill(stateColor).frame(width: 8, height: 8)
                Text(stateText)
            }
            if let loaded = app.loaded {
                Text(modelText(loaded)).foregroundStyle(.secondary)
                Button("Unload") { Task { await app.unload() } }
                    .buttonStyle(.link)
                    .disabled(app.workerState != .idle)
            }
            Spacer()
            if let stats = app.workerStats, let active = stats.mlxActiveGb {
                Text("MLX \(MemoryText.worker(gb: active))").help("Memory MLX holds for the model (active), from the worker")
            }
            if let system = app.system {
                if let footprint = system.workerFootprint {
                    Text("Worker \(MemoryText.bytes(Double(footprint)))").help("The worker process's memory footprint")
                }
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
        .font(.caption)
        .monospacedDigit()
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
    }

    private var stateText: String {
        switch app.workerState {
        case .stopped: "Stopped"
        case .starting: "Starting…"
        case .idle: app.loaded == nil ? "Ready (no model loaded)" : "Ready"
        case .loading: "Loading model…"
        case .busy: "Working…"
        case .crashed: "Crashed"
        }
    }

    private var stateColor: Color {
        switch app.workerState {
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
