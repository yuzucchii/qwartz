import SwiftUI
import UniformTypeIdentifiers

/// Reference editing (PROTOCOL.md, edit): references on top, the image being edited with its mask in the
/// middle, the instruction below. After queuing, the middle shows progress and then the result.
struct EditView: View {
    @Environment(AppModel.self) private var app
    @State private var showInspector = true
    @State private var showingResult = false
    @State private var downloadToConfirm: ModelInfo?
    @State private var canvasImage: NSImage?
    @State private var targeted = false

    var body: some View {
        @Bindable var form = app.edit
        let model = app.model(form.modelKey)
        VStack(spacing: 0) {
            ReferenceStrip()
            Divider()
            stage
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .overlay {
                    if targeted { RoundedRectangle(cornerRadius: 8).stroke(Color.accentColor, lineWidth: 3).padding(4) }
                }
                .dropDestination(for: URL.self) { urls, _ in
                    form.add(urls)
                    showingResult = false
                    return true
                } isTargeted: { targeted = $0 }
            if !app.queue.results.isEmpty {
                Divider()
                ResultStrip()
            }
            Divider()
            VStack(alignment: .leading, spacing: 8) {
                PromptEditor(text: $form.prompt, placeholder: "Describe the change (\"make the jacket dark green\")…")
                HStack {
                    if let problem = form.problem(for: model), !form.prompt.isEmpty || form.references.isEmpty || model == nil {
                        Text(problem).font(.caption).foregroundStyle(form.references.isEmpty ? Color.secondary : Color.red)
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
                    Button(form.batchCount > 1 ? "Edit \(form.batchCount)" : "Edit") { edit(model) }
                        .keyboardShortcut(.return, modifiers: .command)
                        .buttonStyle(.borderedProminent)
                        .disabled(form.problem(for: model) != nil || app.isCrashed)
                }
            }
            .padding(12)
        }
        .inspector(isPresented: $showInspector) {
            EditInspector()
                .inspectorColumnWidth(min: 270, ideal: 300, max: 400)
        }
        .toolbar {
            ToolbarItem {
                Button { showInspector.toggle() } label: { Label("Settings", systemImage: "sidebar.right") }
                    .help("Show or hide the edit settings")
            }
        }
        .confirmDownload($downloadToConfirm, action: "Download and Edit") { enqueue($0) }
        .task(id: form.references.first) {
            // Decoded once per image, not on every stroke.
            canvasImage = form.references.first.flatMap { NSImage(contentsOf: $0) }
        }
        .onChange(of: app.queue.selectedResultID) { _, new in
            if new != nil { showingResult = true }
        }
    }

    @ViewBuilder private var stage: some View {
        if showingResult, app.queue.running != nil || app.queue.selectedResult != nil {
            ImageStage()
                .overlay(alignment: .topLeading) {
                    Button("Back to Canvas", systemImage: "chevron.left") { showingResult = false }
                        .padding(12)
                        .disabled(app.edit.references.isEmpty)
                }
        } else if let canvasImage, !app.edit.references.isEmpty {
            MaskCanvas(image: canvasImage, paintable: app.model(app.edit.modelKey)?.supportsMask ?? false)
                .padding(16)
        } else {
            ContentUnavailableView(
                "No image to edit", systemImage: "photo.badge.plus",
                description: Text("Drop images here or use Add Images…. The first one is the image that gets edited; the others are references."))
        }
    }

    private func summary(_ model: ModelInfo) -> String {
        let form = app.edit
        var parts = ["\(form.references.count) image\(form.references.count == 1 ? "" : "s")", "\(form.steps(for: model)) steps"]
        if form.hasMask {
            parts.append("painted mask")
        } else if !form.autoMask.trimmingCharacters(in: .whitespaces).isEmpty, model.supportsMask {
            parts.append("auto-mask")
        }
        if form.strength < 1 { parts.append("change \(Int((form.strength * 100).rounded())) %") }
        if model.rgba { parts.append("transparent PNG") }
        return parts.joined(separator: " · ")
    }

    private func edit(_ model: ModelInfo?) {
        guard let model, app.edit.problem(for: model) == nil else { return }
        if app.needsDownload(model) {
            downloadToConfirm = model
        } else {
            enqueue(model)
        }
    }

    private func enqueue(_ model: ModelInfo) {
        do {
            let jobs = try app.edit.makeJobs(
                model: model, lowRam: app.settings.lowRam, outputFolder: app.settings.outputFolder,
                taken: app.queue.outputPaths)
            app.queue.enqueue(jobs)
            showingResult = true
        } catch {
            app.queue.report(error)
        }
    }
}

/// The reference images, first one badged as the image being edited.
struct ReferenceStrip: View {
    @Environment(AppModel.self) private var app
    @State private var choosing = false

    var body: some View {
        let form = app.edit
        HStack(spacing: 10) {
            ScrollView(.horizontal) {
                HStack(spacing: 8) {
                    ForEach(Array(form.references.enumerated()), id: \.element) { index, url in
                        Thumbnail(url: url, side: 64)
                            .overlay(alignment: .topLeading) {
                                if index == 0 {
                                    Text("Editing").font(.caption2.bold()).foregroundStyle(.white)
                                        .padding(.horizontal, 4).padding(.vertical, 1)
                                        .background(Color.accentColor, in: .capsule).padding(3)
                                }
                            }
                            .help(url.path(percentEncoded: false))
                            .contextMenu {
                                Button("Make First (Image to Edit)") { form.makeFirst(index) }.disabled(index == 0)
                                Button("Move Left") { form.move(from: index, to: index - 1) }.disabled(index == 0)
                                Button("Move Right") { form.move(from: index, to: index + 1) }
                                    .disabled(index == form.references.count - 1)
                                Divider()
                                Button("Remove") { form.remove(at: index) }
                            }
                    }
                }
                .padding(.vertical, 2)
            }
            VStack(alignment: .trailing, spacing: 4) {
                Button("Add Images…") { choosing = true }
                    .disabled(form.references.count >= EditModel.maxReferences)
                Text("\(form.references.count) of \(EditModel.maxReferences) · right-click to reorder")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .frame(height: 84)
        .fileImporter(isPresented: $choosing, allowedContentTypes: [.image], allowsMultipleSelection: true) { result in
            if case .success(let urls) = result { form.add(urls) }
        }
    }
}
