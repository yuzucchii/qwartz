import AppKit
import SwiftUI

/// A worker's stderr: Python logging, progress bars and tracebacks. The image and chat workers each have a window.
struct WorkerLogView: View {
    static let windowID = "worker-log"
    static let chatWindowID = "chat-worker-log"

    static func windowID(for role: WorkerConfiguration.Role) -> String {
        role == .chat ? chatWindowID : windowID
    }

    @Environment(AppModel.self) private var app
    var role: WorkerConfiguration.Role = .image

    private var lines: [String] { role == .chat ? app.chatLogTail : app.logTail }
    private var file: URL { role == .chat ? app.settings.chatLogFile : app.settings.logFile }

    var body: some View {
        let lines = lines
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 1) {
                    ForEach(Array(lines.enumerated()), id: \.offset) { index, line in
                        Text(line)
                            .font(.caption.monospaced())
                            .foregroundStyle(line.hasPrefix("---") || line.hasPrefix("[qwartz]") ? .secondary : .primary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .id(index)
                    }
                }
                .textSelection(.enabled)
                .padding(8)
            }
            .onChange(of: lines.count) { _, count in
                proxy.scrollTo(count - 1, anchor: .bottom)
            }
            .onAppear { proxy.scrollTo(lines.count - 1, anchor: .bottom) }
        }
        .overlay {
            if lines.isEmpty {
                ContentUnavailableView("No log yet", systemImage: "text.alignleft")
            }
        }
        .toolbar {
            Button("Reveal Log File", systemImage: "folder") {
                NSWorkspace.shared.activateFileViewerSelecting([file])
            }
        }
    }
}
