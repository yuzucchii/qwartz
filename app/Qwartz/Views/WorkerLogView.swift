import AppKit
import SwiftUI

/// The worker's stderr: Python logging, progress bars and tracebacks.
struct WorkerLogView: View {
    static let windowID = "worker-log"
    @Environment(AppModel.self) private var app

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 1) {
                    ForEach(Array(app.logTail.enumerated()), id: \.offset) { index, line in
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
            .onChange(of: app.logTail.count) { _, count in
                proxy.scrollTo(count - 1, anchor: .bottom)
            }
            .onAppear { proxy.scrollTo(app.logTail.count - 1, anchor: .bottom) }
        }
        .overlay {
            if app.logTail.isEmpty {
                ContentUnavailableView("No log yet", systemImage: "text.alignleft")
            }
        }
        .toolbar {
            Button("Reveal Log File", systemImage: "folder") {
                NSWorkspace.shared.activateFileViewerSelecting([app.settings.logFile])
            }
        }
    }
}
