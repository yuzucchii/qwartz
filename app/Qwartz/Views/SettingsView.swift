import SwiftUI

/// Settings: defaults for new forms, memory, chat, the worker, Hugging Face, custom models and the output folder.
struct SettingsView: View {
    @Environment(AppModel.self) private var app
    @State private var choosingWorker = false
    @State private var choosingOutput = false
    @State private var token = ""
    @State private var tokenProblem: String?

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
            Section("Chat") {
                ChatImageModelPicker(selection: $settings.chatImageModel)
                Picker("Chat model memory during image jobs", selection: $settings.chatMemoryRule) {
                    ForEach(ChatMemoryRule.allCases) { rule in
                        Text(rule.label).tag(rule)
                    }
                }
                Text("The chat's images use their model's default steps, at the size the chat asks for. Only downloaded models are listed: the chat never downloads one without asking. Free it unloads the chat model before each image job (it loads again for the reply); Keep it leaves it loaded when both models fit in memory. Chat and images never run at the same time either way.")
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
            Section("Hugging Face") {
                LabeledContent("Account") {
                    HStack {
                        if app.library.checkingAccount { ProgressView().controlSize(.small) }
                        Text(accountText).multilineTextAlignment(.trailing)
                    }
                }
                Button("Check Account") { Task { await app.library.refreshWhoami() } }
                    .disabled(app.library.checkingAccount)
                SecureField("Token", text: $token, prompt: Text(app.library.hasToken ? "A token is saved" : "hf_…"))
                HStack {
                    Button("Save Token") { saveToken(token) }
                        .disabled(token.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    Button("Clear Token") { saveToken(nil) }
                        .disabled(!app.library.hasToken)
                }
                if let tokenProblem {
                    Text(tokenProblem).font(.caption).foregroundStyle(.red)
                }
                if app.workerTokenOutdated {
                    Text("The image worker still has the token it started with. Restart it so its downloads use this change.")
                        .font(.caption).foregroundStyle(.secondary)
                    Button("Restart Worker to Apply") { Task { await app.restartWorker() } }
                }
                Text("A token here overrides your `hf auth login`. It is stored in a private file until Qwartz is signed (Keychain then).")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Custom Models") {
                LabeledContent("Folder") {
                    VStack(alignment: .trailing, spacing: 4) {
                        Text(settings.customModelsFolder.path(percentEncoded: false)).lineLimit(1).truncationMode(.head)
                            .help(settings.customModelsFolder.path(percentEncoded: false))
                        Button("Open in Finder") { app.openModelsFolder() }
                    }
                }
                Text("Qwartz adds and removes only the folders it installed. Your own folders and links are never changed.")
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
        .onAppear { app.library.readTokenState() }
        .task {
            // Asking who is signed in needs the network: not from a test host (QWARTZ_NO_AUTOSTART).
            if app.autostartAllowed, app.library.whoami == nil { await app.library.refreshWhoami() }
        }
        .background {
            Color.clear.fileImporter(isPresented: $choosingOutput, allowedContentTypes: [.folder]) { result in
                if case .success(let url) = result { settings.outputFolderPath = url.path }
            }
        }
    }

    private var accountText: String {
        let library = app.library
        if let error = library.whoamiError { return error }
        guard let whoami = library.whoami else {
            return library.checkingAccount ? "Checking…" : (library.hasToken ? "A token is saved" : "Not checked yet")
        }
        switch (whoami.source, whoami.user) {
        case ("settings", let user?): return "Signed in as \(user) (token from Settings)"
        case ("settings", nil): return "Hugging Face rejected the token from Settings."
        case ("login", let user?): return "Signed in as \(user) (from hf auth login)"
        case ("login", nil): return "Hugging Face rejected the hf auth login token. Run hf auth login again."
        default: return "Not signed in"
        }
    }

    /// Saves (or, with nil, clears) the token, then checks the account with it.
    private func saveToken(_ value: String?) {
        tokenProblem = nil
        Task {
            do {
                try await app.library.saveToken(value)
                token = ""
            } catch {
                tokenProblem = "The token couldn't be saved: \(error.localizedDescription)"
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

/// Settings → Chat, "Images from chat use": image models that are on this Mac (downloaded built-ins, custom folders)
/// and make images from a prompt. A choice that isn't downloaded yet (the default, before its download) stays shown,
/// marked, rather than blank.
private struct ChatImageModelPicker: View {
    @Environment(AppModel.self) private var app
    @Binding var selection: String

    var body: some View {
        let usable = app.models.filter { $0.modes.contains("txt2img") && ($0.defaultCheckpoint?.cached ?? true) }
        Picker("Images from chat use", selection: $selection) {
            ForEach(usable) { model in
                Text(model.label).tag(model.key)
            }
            if !usable.contains(where: { $0.key == selection }) {
                Text(missingLabel).tag(selection)
            }
        }
    }

    private var missingLabel: String {
        if app.models.isEmpty { return "\(selection) (waiting for the image worker)" }
        guard let model = app.model(selection) else { return "\(selection) (not found)" }
        return "\(model.label) (not downloaded)"
    }
}
