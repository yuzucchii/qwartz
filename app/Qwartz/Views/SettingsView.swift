import SwiftUI

/// Settings: defaults for new forms, memory, the worker, custom models and the output folder.
struct SettingsView: View {
    @Environment(AppModel.self) private var app
    @State private var choosingWorker = false
    @State private var choosingOutput = false

    var body: some View {
        @Bindable var settings = app.settings
        Form {
            Section("Defaults") {
                ModelPicker(selection: $settings.defaultGenerateModel, title: "Generate model", showsFolderExtras: false)
                ModelPicker(
                    selection: $settings.defaultEditModel, title: "Edit model", include: { $0.supportsEdit },
                    showsFolderExtras: false)
                Toggle("Live preview", isOn: $settings.previewsByDefault)
                Text("New Generate and Edit forms start with these. Defaults for this Mac (\(memoryText)): \(tierText).")
                    .font(.caption).foregroundStyle(.secondary)
                Button("Apply to Generate and Edit Now") {
                    app.generate.modelKey = settings.defaultGenerateModel
                    app.edit.modelKey = settings.defaultEditModel
                    app.generate.showPreviews = settings.previewsByDefault
                    app.edit.showPreviews = settings.previewsByDefault
                }
            }
            Section("Memory") {
                Toggle("Low-RAM mode", isOn: $settings.lowRam)
                    .help("Smaller MLX cache and tiled VAE decoding. Applies at the next model load.")
                Picker("Unload the model when idle for", selection: $settings.idleUnloadMinutes) {
                    ForEach(AppSettings.idleUnloadChoices, id: \.self) { minutes in
                        Text(minutes == 0 ? "Never" : "\(minutes) minutes").tag(minutes)
                    }
                }
                Text("A loaded model keeps its memory (about 10 GB for Qwen-Image-2.1) until it's unloaded. The next job loads it again, which takes a few seconds.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Worker") {
                LabeledContent("Folder") {
                    VStack(alignment: .trailing, spacing: 4) {
                        Text(settings.workerDirectory?.path(percentEncoded: false) ?? "Not set")
                            .lineLimit(1).truncationMode(.head)
                        HStack {
                            Button("Choose…") { choosingWorker = true }
                            if !settings.workerDirectoryOverride.isEmpty {
                                Button("Use Default") { settings.workerDirectoryOverride = "" }
                            }
                        }
                    }
                }
                if let problem = settings.workerConfiguration()?.problem {
                    Text(problem).font(.caption).foregroundStyle(.red)
                }
                Picker("Engine", selection: $settings.engine) {
                    Text("mflux").tag(WorkerConfiguration.Engine.mflux)
                    Text("Fake (placeholder images, no model)").tag(WorkerConfiguration.Engine.fake)
                }
                if settings.environment["QWARTZ_ENGINE"] != nil {
                    Text("QWARTZ_ENGINE is set, so the worker uses \(settings.effectiveEngine.rawValue).")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Button("Restart Worker to Apply") { Task { await app.restartWorker() } }
            }
            Section("Custom Models") {
                LabeledContent("Folder") {
                    VStack(alignment: .trailing, spacing: 4) {
                        Text(settings.customModelsFolder.path(percentEncoded: false)).lineLimit(1).truncationMode(.head)
                            .help(settings.customModelsFolder.path(percentEncoded: false))
                        Button("Open in Finder") { app.openModelsFolder() }
                    }
                }
                Text("Put a saved mflux model folder here, or a symlink to one. Qwartz finds the model it's based on from its name, its mflux_model.json, or a qwartz.toml with base = \"qwen-image-2.1\". It never changes anything in this folder.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Output") {
                LabeledContent("Folder") {
                    VStack(alignment: .trailing, spacing: 4) {
                        Text(settings.outputFolder.path(percentEncoded: false)).lineLimit(1).truncationMode(.head)
                        HStack {
                            Button("Choose…") { choosingOutput = true }
                            Button("Use Default") { settings.outputFolderPath = AppSettings.defaultOutputFolder.path }
                        }
                    }
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 540)
        .fileImporter(isPresented: $choosingWorker, allowedContentTypes: [.folder]) { result in
            if case .success(let url) = result { settings.workerDirectoryOverride = url.path }
        }
        .fileDialogMessage(Text("Choose the worker folder (the one with pyproject.toml and .venv)."))
        .background {
            Color.clear.fileImporter(isPresented: $choosingOutput, allowedContentTypes: [.folder]) { result in
                if case .success(let url) = result { settings.outputFolderPath = url.path }
            }
        }
    }

    private var memoryText: String {
        "\(Int(app.settings.physicalMemoryGB.rounded())) GB"
    }

    private var tierText: String {
        switch app.settings.tier {
        case .small: "Z-Image Turbo, low-RAM mode on, no live preview"
        case .medium, .large: "Qwen-Image-2.1 Turbo, low-RAM mode off, live preview on"
        }
    }
}
