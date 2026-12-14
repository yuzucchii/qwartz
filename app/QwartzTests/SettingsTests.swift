import Foundation
import Testing

@testable import Qwartz

/// RAM tiers and the defaults they give (RECON §10), and saved choices winning over them.
@MainActor
struct SettingsTests {
    private func settings(_ memoryGB: Double, defaults: UserDefaults? = nil) throws -> AppSettings {
        let defaults = try defaults ?? TestSupport.defaults()
        return AppSettings(defaults: defaults, environment: [:], physicalMemoryGB: memoryGB)
    }

    /// $XDG_CONFIG_HOME/qwartz/models when it's an absolute path, else ~/.config; QWARTZ_MODELS_DIR wins.
    @Test func customModelsFolderFollowsXDG() throws {
        let defaults = try TestSupport.defaults()
        func folder(_ environment: [String: String]) -> String {
            AppSettings(defaults: defaults, environment: environment).customModelsFolder.path
        }
        let home = URL.homeDirectory.appending(path: ".config/qwartz/models").path
        #expect(folder(["XDG_CONFIG_HOME": "/tmp/xdg"]) == "/tmp/xdg/qwartz/models")
        #expect(folder(["XDG_CONFIG_HOME": "relative/xdg"]) == home)
        #expect(folder([:]) == home)
        #expect(folder(["XDG_CONFIG_HOME": "/tmp/xdg", "QWARTZ_MODELS_DIR": "/tmp/mine"]) == "/tmp/mine")
    }

    @Test func tiers() {
        #expect(RAMTier(physicalMemoryGB: 16) == .small)
        #expect(RAMTier(physicalMemoryGB: 8) == .small)
        #expect(RAMTier(physicalMemoryGB: 18) == .small, "18 GB can't hold Qwen's 15 GB peak without low-RAM")
        #expect(RAMTier(physicalMemoryGB: 24) == .medium)
        #expect(RAMTier(physicalMemoryGB: 36) == .medium)
        #expect(RAMTier(physicalMemoryGB: 64) == .large)
    }

    @Test func peakMemoryNotesFollowTheTier() {
        #expect(RAMTier(physicalMemoryGB: 18).peakNote(family: "qwen21")?.contains("15 GB") == true)
        #expect(RAMTier(physicalMemoryGB: 16).peakNote(family: "z_image")?.contains("7 GB") == true)
        #expect(RAMTier(physicalMemoryGB: 32).peakNote(family: "qwen21") == nil)
    }

    @Test func defaultsFollowTheTier() throws {
        let small = try settings(16)
        #expect(small.lowRam && small.defaultGenerateModel == "z-image-turbo" && !small.previewsByDefault)
        #expect(small.defaultEditModel == "qwen-image-2.1-turbo" && small.idleUnloadMinutes == 10)
        let medium = try settings(32)
        #expect(!medium.lowRam && medium.defaultGenerateModel == "qwen-image-2.1-turbo" && medium.previewsByDefault)
        #expect(AppSettings.idleUnloadChoices == [0, 5, 10, 15, 30, 60])
    }

    @Test func savedChoicesWin() throws {
        let defaults = try TestSupport.defaults()
        let first = try settings(16, defaults: defaults)
        first.lowRam = false
        first.defaultGenerateModel = "custom:mine"
        first.defaultEditModel = "custom:editor"
        first.previewsByDefault = true
        first.idleUnloadMinutes = 0
        let again = try settings(16, defaults: defaults)
        #expect(!again.lowRam && again.previewsByDefault && again.idleUnloadMinutes == 0)
        #expect(again.defaultGenerateModel == "custom:mine" && again.defaultEditModel == "custom:editor")
    }

    @Test func fileTokenStoreIs0600() throws {
        let url = try TestSupport.temporaryDirectory().appending(path: "Qwartz/hf_token")
        let store = FileTokenStore(url: url)
        #expect(store.read() == nil)
        try store.write("hf_settingstoken")
        #expect(store.read() == "hf_settingstoken")
        func permissions() throws -> Int? {
            try FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? Int
        }
        #expect(try permissions() == 0o600)

        // A wider file left by something else is narrowed when the token is replaced; whitespace is dropped.
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: url.path)
        try store.write("  hf_other\n")
        #expect(store.read() == "hf_other")
        #expect(try permissions() == 0o600)
        #expect(try FileManager.default.contentsOfDirectory(atPath: url.deletingLastPathComponent().path) == ["hf_token"])

        try store.write(nil)
        #expect(!FileManager.default.fileExists(atPath: url.path) && store.read() == nil)
        try store.write(nil)  // nothing to delete
        try store.write("   ")  // blank is no token
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }

    @Test func memoryTokenStoreKeepsOneToken() throws {
        let store = MemoryTokenStore("hf_a")
        #expect(store.read() == "hf_a")
        try store.write(nil)
        #expect(store.read() == nil)
    }

    /// QWARTZ_TOKEN_FILE moves the token; the hub helper's settings come from the environment and the token store.
    @Test func hubSettingsFollowTheEnvironment() throws {
        let folder = try TestSupport.temporaryDirectory()
        let environment = [
            "QWARTZ_TOKEN_FILE": folder.appending(path: "token").path,
            "QWARTZ_WORKER_DIR": TestSupport.workerDirectory.path,
            "QWARTZ_HUB_FIXTURES": "/tmp/fixtures",
            "QWARTZ_HF_COMMAND": #"["/bin/fake-hf"]"#,
        ]
        let settings = AppSettings(defaults: try TestSupport.defaults(), environment: environment)
        #expect(settings.hubConfiguration()?.token == nil)
        try settings.tokenStore.write("hf_fromsettings")
        #expect(FileManager.default.fileExists(atPath: folder.appending(path: "token").path))
        let hub = try #require(settings.hubConfiguration())
        #expect(hub.token == "hf_fromsettings")
        #expect(hub.workerDirectory.path == TestSupport.workerDirectory.standardizedFileURL.path)
        #expect(hub.fixtures?.path == "/tmp/fixtures" && hub.hfCommand == #"["/bin/fake-hf"]"#)
        #expect(hub.baseEnvironment == environment)

        // The default file is only named here, never read or written.
        let plain = AppSettings(defaults: try TestSupport.defaults(), environment: [:])
        let store = try #require(plain.tokenStore as? FileTokenStore)
        #expect(store.url == URL.applicationSupportDirectory.appending(path: "Qwartz/hf_token"))

        let injected = AppSettings(defaults: try TestSupport.defaults(), environment: environment, tokenStore: MemoryTokenStore("hf_mem"))
        #expect(injected.hubConfiguration()?.token == "hf_mem")
    }

    /// Two workers: the chat worker has its own role, engine and log, the same models folder, and no token (it
    /// never downloads; spec H gives the Settings token to the hub helper and the image worker only).
    @Test func chatWorkerConfigurationFollowsTheImageEngine() throws {
        let folder = try TestSupport.temporaryDirectory()
        var environment = [
            "QWARTZ_WORKER_DIR": TestSupport.workerDirectory.path,
            "QWARTZ_MODELS_DIR": folder.appending(path: "models").path,
            "QWARTZ_LOG_FILE": folder.appending(path: "worker.log").path,
            "QWARTZ_CHAT_LOG_FILE": folder.appending(path: "chat-worker.log").path,
        ]
        func settings() throws -> AppSettings {
            AppSettings(defaults: try TestSupport.defaults(), environment: environment, tokenStore: MemoryTokenStore("hf_settings"))
        }
        let real = try settings()
        let chat = try #require(real.chatWorkerConfiguration())
        #expect(chat.role == .chat && chat.engine == .mlxlm)
        #expect(chat.logFile?.path == folder.appending(path: "chat-worker.log").path)
        #expect(chat.modelsDirectory?.path == folder.appending(path: "models").path)
        #expect(chat.workerDirectory.path == TestSupport.workerDirectory.standardizedFileURL.path)
        #expect(chat.token == nil)
        let image = try #require(real.workerConfiguration())
        #expect(image.role == .image && image.engine == .mflux && image.token == "hf_settings")
        #expect(image.logFile?.path == folder.appending(path: "worker.log").path)

        environment["QWARTZ_ENGINE"] = "fake"
        #expect(try settings().chatWorkerConfiguration()?.engine == .fake)
        #expect(try settings().workerConfiguration()?.engine == .fake)

        // mlxlm runs only the chat role: it is never the image worker's engine.
        environment["QWARTZ_ENGINE"] = "mlxlm"
        #expect(try settings().effectiveEngine == .mflux)
        let defaults = try TestSupport.defaults()
        defaults.set("mlxlm", forKey: "workerEngine")
        #expect(AppSettings(defaults: defaults, environment: [:]).engine == .mflux)

        // The default log is only named here, never written.
        #expect(AppSettings(defaults: try TestSupport.defaults(), environment: [:]).chatLogFile
            == URL.libraryDirectory.appending(path: "Logs/Qwartz/chat-worker.log"))
    }

    @Test func formsStartFromTheDefaults() throws {
        let settings = try settings(16)
        settings.defaultGenerateModel = "custom:mine"
        settings.defaultEditModel = "custom:editor"
        settings.previewsByDefault = true
        let app = AppModel(settings: settings)
        #expect(app.generate.modelKey == "custom:mine" && app.edit.modelKey == "custom:editor")
        #expect(app.generate.showPreviews && app.edit.showPreviews)
    }
}
