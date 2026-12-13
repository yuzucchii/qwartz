import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// The worker opens images with Pillow, which reads fewer formats than ImageIO: no HEIC/HEIF, the iPhone's
/// default. Before a job is sent, any reference or init image Pillow can't open is replaced by an upright PNG
/// copy in a cache folder. The job (and so History) keeps the original path.
enum WorkerImage {
    /// Extensions the worker's Pillow opens (checked with `Image.registered_extensions()`), minus exotic ones.
    static let pillowExtensions: Set<String> = [
        "png", "apng", "jpg", "jpeg", "jpe", "jfif", "webp", "avif", "tif", "tiff", "bmp", "gif",
    ]

    /// Copies are capped at this long side; mflux resizes to the output size anyway.
    static let maxSide = 4096

    static var defaultFolder: URL {
        URL.cachesDirectory.appending(path: "Qwartz/converted", directoryHint: .isDirectory)
    }

    struct ConversionFailed: LocalizedError {
        let name: String
        var errorDescription: String? { "\(name) can't be converted to an image the worker can open." }
    }

    static func needsConversion(_ path: String) -> Bool {
        !pillowExtensions.contains(URL(filePath: path).pathExtension.lowercased())
    }

    /// The path to send for `path`: itself, or a PNG copy in `folder` (reused while the original is unchanged).
    /// EXIF orientation is applied, so the copy is upright like the original appears.
    static func readable(_ path: String, folder: URL = defaultFolder) throws -> String {
        guard needsConversion(path) else { return path }
        let url = URL(filePath: path)
        // The target's date: a link's own date doesn't change when its image does.
        let modified = (try? url.resolvingSymlinksInPath().resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
        let key = SHA256.hash(data: Data("\(url.path)|\(modified.timeIntervalSince1970)".utf8))
            .prefix(6).map { String(format: "%02x", $0) }.joined()
        let target = folder.appending(path: "\(url.deletingPathExtension().lastPathComponent)-\(key).png")
        if pixelSize(at: target) != nil {  // a damaged copy is made again
            // Marked as used, so pruning (after another reference's conversion) keeps it for this job.
            try? FileManager.default.setAttributes([.modificationDate: Date.now], ofItemAtPath: target.path)
            return target.path
        }
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
            let width = properties[kCGImagePropertyPixelWidth] as? Int,
            let height = properties[kCGImagePropertyPixelHeight] as? Int,
            let image = CGImageSourceCreateThumbnailAtIndex(
                source, 0,
                [
                    kCGImageSourceCreateThumbnailFromImageAlways: true,
                    kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceThumbnailMaxPixelSize: min(max(width, height), maxSide),
                ] as CFDictionary)
        else { throw ConversionFailed(name: url.lastPathComponent) }
        // Written next to the target, then moved into place: a copy is never seen half written.
        let partial = folder.appending(path: ".\(UUID().uuidString).png")
        try writePNG(image, to: partial)
        _ = try FileManager.default.replaceItemAt(target, withItemAt: partial)
        prune(folder)
        return target.path
    }

    /// Copies older than `keepDays` go: they're only needed while their job runs.
    static let keepDays = 30.0

    static func prune(_ folder: URL, now: Date = .now) {
        let files = FileManager.default
        guard let names = try? files.contentsOfDirectory(atPath: folder.path) else { return }
        for name in names where name.hasSuffix(".png") {
            let url = folder.appending(path: name)
            guard let modified = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate,
                now.timeIntervalSince(modified) > keepDays * 86_400
            else { continue }
            try? files.removeItem(at: url)
        }
    }

    /// The pixel size as mflux sees it (EXIF orientation applied), or nil if the file isn't a readable image.
    static func pixelSize(at url: URL) -> CGSize? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
            let width = properties[kCGImagePropertyPixelWidth] as? Int,
            let height = properties[kCGImagePropertyPixelHeight] as? Int
        else { return nil }
        let orientation = properties[kCGImagePropertyOrientation] as? Int ?? 1
        return orientation >= 5 ? CGSize(width: height, height: width) : CGSize(width: width, height: height)
    }

    static func writePNG(_ image: CGImage, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: url.path])
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: url.path])
        }
    }
}

extension JobQueue.Job {
    /// The command as sent to the worker, with images it can't open swapped for PNG copies.
    nonisolated func workerCommand(convertingInto folder: URL = WorkerImage.defaultFolder) throws -> WorkerCommand {
        switch work {
        case .generate(var params):
            params.initImage = try params.initImage.map { try WorkerImage.readable($0, folder: folder) }
            return .generate(params)
        case .edit(var params):
            params.references = try params.references.map { try WorkerImage.readable($0, folder: folder) }
            return .edit(params)
        case .download(let model):
            return .download(DownloadParams(model: model.key))
        }
    }
}
