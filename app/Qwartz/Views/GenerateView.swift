import SwiftUI

struct GenerateView: View {
    @Environment(AppModel.self) private var app
    @State private var showInspector = true
    @State private var downloadToConfirm: ModelInfo?

    var body: some View {
        @Bindable var form = app.generate
        let model = app.model(form.modelKey)
        VStack(spacing: 0) {
            ImageStage()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            if !app.queue.results.isEmpty {
                Divider()
                ResultStrip()
            }
            Divider()
            VStack(alignment: .leading, spacing: 8) {
                PromptEditor(text: $form.prompt, placeholder: "Describe the image…")
                HStack {
                    if let problem = form.problem(for: model), !form.prompt.isEmpty || model == nil {
                        Text(problem).font(.caption).foregroundStyle(.red)
                    } else if let model {
                        Text(summary(model)).font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    if app.queue.isWorking {
                        if app.queue.pending.count > 0 {
                            Text("\(app.queue.pending.count) queued").font(.caption).foregroundStyle(.secondary)
                            Button("Cancel All") { app.queue.cancelAll() }
                        }
                        Button("Cancel") { app.queue.cancelCurrent() }
                            .keyboardShortcut(.escape, modifiers: [])
                    }
                    Button(form.batchCount > 1 ? "Generate \(form.batchCount)" : "Generate") { generate(model) }
                        .keyboardShortcut(.return, modifiers: .command)
                        .buttonStyle(.borderedProminent)
                        .disabled(form.problem(for: model) != nil || app.isCrashed)
                }
            }
            .padding(12)
        }
        .inspector(isPresented: $showInspector) {
            GenerateInspector()
                .inspectorColumnWidth(min: 270, ideal: 300, max: 400)
        }
        .toolbar {
            ToolbarItem {
                Button { showInspector.toggle() } label: { Label("Settings", systemImage: "sidebar.right") }
                    .help("Show or hide the generation settings")
            }
        }
        .confirmDownload($downloadToConfirm, action: "Download and Generate") { enqueue($0) }
    }

    private func summary(_ model: ModelInfo) -> String {
        let form = app.generate
        let (width, height) = form.size(for: model)
        var parts = ["\(width) × \(height)", "\(form.steps(for: model)) steps"]
        if form.initImage != nil, model.supportsImageToImage { parts.append("from image") }
        if model.rgba { parts.append("transparent PNG") }
        return parts.joined(separator: " · ")
    }

    private func generate(_ model: ModelInfo?) {
        guard let model, app.generate.problem(for: model) == nil else { return }
        if app.needsDownload(model) {
            downloadToConfirm = model
        } else {
            enqueue(model)
        }
    }

    private func enqueue(_ model: ModelInfo) {
        let jobs = app.generate.makeJobs(
            model: model, lowRam: app.settings.lowRam, outputFolder: app.settings.outputFolder, taken: app.queue.outputPaths)
        app.queue.enqueue(jobs)
    }

}

/// The multi-line prompt field with a placeholder, shared by Generate and Edit.
struct PromptEditor: View {
    @Binding var text: String
    var placeholder: String

    var body: some View {
        TextEditor(text: $text)
            .font(.body)
            .frame(minHeight: 54, maxHeight: 110)
            .scrollContentBackground(.hidden)
            .padding(6)
            .background(.background.secondary, in: .rect(cornerRadius: 6))
            .overlay(alignment: .topLeading) {
                if text.isEmpty {
                    Text(placeholder).foregroundStyle(.tertiary).padding(.horizontal, 11).padding(.vertical, 6)
                        .allowsHitTesting(false)
                }
            }
    }
}

extension View {
    /// Asks before a job downloads its model's weights (shared by Generate and Edit).
    func confirmDownload(_ model: Binding<ModelInfo?>, action: String, perform: @escaping (ModelInfo) -> Void) -> some View {
        alert(
            "Download \(model.wrappedValue?.label ?? "the model")?",
            isPresented: Binding(get: { model.wrappedValue != nil }, set: { if !$0 { model.wrappedValue = nil } }),
            presenting: model.wrappedValue
        ) { chosen in
            Button(action) { perform(chosen) }
            Button("Cancel", role: .cancel) {}
        } message: { chosen in
            Text(DownloadText.message(for: chosen))
        }
    }
}

enum DownloadText {
    static func message(for model: ModelInfo) -> String {
        let bytes = model.defaultCheckpoint?.bytes ?? 0
        var text = "\(model.label) isn't on this Mac yet. The download is \(bytes.formatted(.byteCount(style: .file)))"
        if let free = try? URL.homeDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage
        {
            text += ", and \(free.formatted(.byteCount(style: .file))) is free"
        }
        return text + ". It goes to the Hugging Face cache and is only downloaded once."
    }
}

/// The big image: a live preview or progress while a job runs, otherwise the selected result.
struct ImageStage: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        ZStack(alignment: .bottom) {
            if let running = app.queue.running, let preview = running.previewURL, let image = NSImage(contentsOf: preview) {
                CheckeredImage(image: image).padding(16)
            } else if let result = app.queue.selectedResult, let image = result.image {
                ResultImage(result: result, image: image).padding(16)
            } else if app.queue.running == nil {
                ContentUnavailableView(
                    "No images yet", systemImage: "photo",
                    description: Text("Write a prompt and press ⌘↩."))
            }
            if let running = app.queue.running {
                ProgressPanel(running: running).padding(16)
            }
        }
    }
}

struct ProgressPanel: View {
    let running: JobQueue.Running

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(title).fontWeight(.medium)
                    Spacer()
                    Text(timing(now: context.date)).monospacedDigit().foregroundStyle(.secondary)
                }
                if let fraction {
                    ProgressView(value: fraction)
                } else {
                    ProgressView().progressViewStyle(.linear)
                }
                Text(running.job.isDownload ? "\(running.job.model.label), into the Hugging Face cache" : running.job.prompt)
                    .lineLimit(1).font(.caption).foregroundStyle(.secondary)
            }
            .padding(12)
            .frame(maxWidth: 520)
            .background(.regularMaterial, in: .rect(cornerRadius: 10))
        }
    }

    private var title: String {
        switch running.phase {
        case .waitingForChat: "Waiting for the chat reply to finish…"
        case .freeingChatMemory: "Freeing the chat model's memory…"
        case .waitingForWorker: "Starting the worker…"
        case .downloading(let bytes, let total):
            "Downloading \(bytes.formatted(.byteCount(style: .file))) of \(total.formatted(.byteCount(style: .file)))"
        case .loadingModel: "Loading \(running.job.model.label)…"
        case .preparing: "Preparing (reading weights and the prompt)…"
        case .step(let progress): "Step \(progress.step) of \(progress.of)"
        }
    }

    private var fraction: Double? {
        switch running.phase {
        case .downloading(let bytes, let total) where total > 0: Double(bytes) / Double(total)
        case .step(let progress) where progress.of > 0: Double(progress.step) / Double(progress.of)
        default: nil
        }
    }

    private func timing(now: Date) -> String {
        let elapsed = now.timeIntervalSince(running.startedAt)
        var text = Duration.seconds(elapsed).formatted(.time(pattern: .minuteSecond))
        if case .step(let progress) = running.phase, progress.step > 0, let workerElapsed = progress.elapsed {
            let remaining = workerElapsed / Double(progress.step) * Double(progress.of - progress.step)
            text += " · about \(Duration.seconds(remaining).formatted(.time(pattern: .minuteSecond))) left"
        }
        return text
    }
}

/// This session's images, newest first.
struct ResultStrip: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        ScrollView(.horizontal) {
            LazyHStack(spacing: 8) {
                ForEach(app.queue.results) { result in
                    Button {
                        app.queue.selectedResultID = result.id
                    } label: {
                        Group {
                            if let image = result.image {
                                Image(nsImage: image).resizable().scaledToFill()
                            } else {
                                Color.secondary.opacity(0.2)
                            }
                        }
                        .frame(width: 64, height: 64)
                        .clipShape(.rect(cornerRadius: 4))
                        .overlay {
                            RoundedRectangle(cornerRadius: 4)
                                .stroke(Color.accentColor, lineWidth: app.queue.selectedResult?.id == result.id ? 2 : 0)
                        }
                    }
                    .buttonStyle(.plain)
                    .help("Seed \(result.job.seed) · \(result.seconds.formatted(.number.precision(.fractionLength(1)))) s")
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
        }
        .frame(height: 80)
    }
}
