import Foundation
import Observation

/// The Mac has one GPU, and 16 GB doesn't hold a Qwen-Image job beside a chat model, so one user at a time holds
/// it (spec E): an image job from `JobQueue`, or one chat generation. A chat generation is a single worker `chat`
/// command, not a whole agent turn, so the agent's own image never waits on the turn that waits for it.
///
/// Order: chat waiters go before image waiters (a message sent during a batch runs right after the current image),
/// and each kind keeps its order. The arbiter only orders; freeing memory is up to whoever acquires the lease
/// (`AppModel.prepareForImage`, `prepareForChat`).
@MainActor
@Observable
final class ComputeArbiter {
    enum Holder: Hashable, Sendable {
        /// An image job, by its id.
        case image(UUID)
        /// A chat generation, by its turn's id.
        case chat(UUID)

        var isChat: Bool {
            if case .chat = self { return true }
            return false
        }
    }

    /// The GPU, until `release()`. A lease releases once: a second call does nothing.
    struct Lease: Sendable {
        let holder: Holder
        fileprivate let token: LeaseToken

        @MainActor func release() { token.release() }
    }

    /// Who holds the GPU now.
    private(set) var holder: Holder?
    private var waiters: [Waiter] = []
    /// The lease currently granted (its token's id), so a stale lease can't release a newer one.
    @ObservationIgnored private var granted: UUID?

    /// Who waits, in the order they asked.
    var waiting: [Holder] { waiters.map(\.holder) }

    private struct Waiter {
        let id: UUID
        let holder: Holder
        let continuation: CheckedContinuation<Lease, any Error>
    }

    /// Waits for the GPU. Cancelling the waiting task takes it out of line and throws `CancellationError`; a task
    /// cancelled just as the lease reached it passes the lease on and throws too.
    func acquire(_ who: Holder) async throws -> Lease {
        try Task.checkCancellation()
        guard holder != nil else { return grant(who) }
        let id = UUID()
        let lease = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                waiters.append(Waiter(id: id, holder: who, continuation: continuation))
            }
        } onCancel: {
            Task { @MainActor [weak self] in self?.withdraw(id) }
        }
        if Task.isCancelled {
            lease.release()
            throw CancellationError()
        }
        return lease
    }

    private func grant(_ who: Holder) -> Lease {
        let token = LeaseToken(arbiter: self)
        granted = token.id
        holder = who
        return Lease(holder: who, token: token)
    }

    /// Hands the GPU straight to the next waiter, so nobody who asks meanwhile can jump the line.
    fileprivate func release(_ id: UUID) {
        guard granted == id else { return }
        granted = nil
        holder = nil
        guard let index = waiters.firstIndex(where: { $0.holder.isChat }) ?? waiters.indices.first else { return }
        let next = waiters.remove(at: index)
        next.continuation.resume(returning: grant(next.holder))
    }

    private func withdraw(_ id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }  // granted meanwhile
        waiters.remove(at: index).continuation.resume(throwing: CancellationError())
    }
}

/// Makes a `Lease` release once, however many copies of it are around.
@MainActor
private final class LeaseToken {
    let id = UUID()
    private weak var arbiter: ComputeArbiter?
    private var released = false

    init(arbiter: ComputeArbiter) {
        self.arbiter = arbiter
    }

    func release() {
        guard !released else { return }
        released = true
        arbiter?.release(id)
    }
}
