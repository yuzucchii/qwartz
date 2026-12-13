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
