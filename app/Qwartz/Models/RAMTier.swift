import Foundation

/// What this Mac's memory allows by default (RECON §10). Every default can be changed in Settings; a saved
/// choice always wins.
enum RAMTier: Equatable {
    /// Less than 24 GB (16 GB is this project's Mac; 18 GB Macs too, since Qwen peaks at 15 GB): Z-Image Turbo
    /// q4, low-RAM policy on, no live previews.
    case small
    /// 24–36 GB: Qwen-Image-2.1 Turbo q4 fits with room to spare.
    case medium
    /// 48 GB and more. Same as medium until q8/bf16 checkpoints are in the registry.
    case large

    init(physicalMemoryGB: Double) {
        switch physicalMemoryGB {
        case ..<23: self = .small
        case ..<47: self = .medium
        default: self = .large
        }
    }

    var defaultGenerateModel: String { self == .small ? "z-image-turbo" : "qwen-image-2.1-turbo" }
    var lowRamByDefault: Bool { self == .small }
    var previewsByDefault: Bool { self != .small }

    /// What we measured on a 16 GB M5 (RECON §8), shown under the model on Generate.
    func peakNote(family: String) -> String? {
        guard self == .small else { return nil }
        switch family {
        case "qwen21": return "Uses about 15 GB at its peak on this Mac. Close large apps first."
        case "z_image": return "Uses about 7 GB at its peak."
        default: return nil
        }
    }
}
