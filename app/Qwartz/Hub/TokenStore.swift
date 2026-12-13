import Darwin
import Foundation
import Synchronization

/// Where the Hugging Face token from Settings is kept (spec H). Only the hub helper and the image worker get it,
/// as `HF_TOKEN`; without one, huggingface_hub uses the `hf auth login` file.
protocol TokenStore: Sendable {
    /// The token, or nil when there is none (a blank one counts as none).
    func read() -> String?
    /// Saves `token`, trimmed; nil or blank removes it.
    func write(_ token: String?) throws
}

/// A file only its owner can read (0600), like `hf`'s own token file. Keychain waits for a signed app (M6): an ad
/// hoc build would prompt after every rebuild.
struct FileTokenStore: TokenStore {
    let url: URL

    init(url: URL) {
        self.url = url
    }

    func read() -> String? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return Self.clean(String(decoding: data, as: UTF8.self))
    }

    func write(_ token: String?) throws {
        guard let token = token.flatMap(Self.clean) else {
            do {
                try FileManager.default.removeItem(at: url)
            } catch CocoaError.fileNoSuchFile {
                // nothing to remove
            }
            return
        }
        let folder = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(
            at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        // A new file, private from the start, then renamed over the old one: the token is never readable by
        // others, not even for a moment, and a crash leaves the old token or the new one, never half of one.
        let temporary = folder.appending(path: ".\(url.lastPathComponent).\(UUID().uuidString)")
        let descriptor = open(temporary.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard descriptor >= 0 else { throw Self.posixError(errno, temporary) }
        let bytes = Array((token + "\n").utf8)
        var failure: Int32 = 0
        if fchmod(descriptor, 0o600) != 0 { failure = errno }  // whatever the umask
        if failure == 0 {
            let written = bytes.withUnsafeBytes { Darwin.write(descriptor, $0.baseAddress, $0.count) }
            if written != bytes.count { failure = written < 0 ? errno : EIO }
        }
        if failure == 0, fsync(descriptor) != 0 { failure = errno }
        close(descriptor)
        if failure == 0, rename(temporary.path, url.path) != 0 { failure = errno }
        if failure != 0 {
            unlink(temporary.path)
            throw Self.posixError(failure, url)
        }
    }

    private static func clean(_ token: String) -> String? {
        let trimmed = token.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func posixError(_ code: Int32, _ url: URL) -> any Error {
        CocoaError(.fileWriteUnknown, userInfo: [
            NSFilePathErrorKey: url.path,
            NSUnderlyingErrorKey: POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO),
        ])
    }
}

/// A token kept in memory, for tests.
final class MemoryTokenStore: TokenStore {
    private let token: Mutex<String?>

    init(_ token: String? = nil) {
        self.token = Mutex(token)
    }

    func read() -> String? { token.withLock { $0 } }

    func write(_ token: String?) throws {
        let cleaned = token?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.token.withLock { $0 = cleaned?.isEmpty == false ? cleaned : nil }
    }
}
