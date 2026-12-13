import Foundation

/// What this Mac's memory allows by default (RECON §10). Every default can be changed in Settings; a saved
/// choice always wins.
enum RAMTier: Equatable {
    /// 16 GB and less (this project's Mac): Z-Image Turbo q4, low-RAM policy on, no live previews.
    case small
    /// 24–36 GB: Qwen-Image-2.1 Turbo q4 fits with room to spare.
    case medium
    /// 48 GB and more. Same as medium until q8/bf16 checkpoints are in the registry.
    case large

    init(physicalMemoryGB: Double) {
        switch physicalMemoryGB {
        case ...16.5: self = .small
        case ..<47: self = .medium
        default: self = .large
        }
    }

    var defaultGenerateModel: String { self == .small ? "z-image-turbo" : "qwen-image-2.1-turbo" }
    var lowRamByDefault: Bool { self == .small }
    var previewsByDefault: Bool { self != .small }
}
