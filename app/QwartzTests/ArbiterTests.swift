import Foundation
import Testing

@testable import Qwartz

/// `ComputeArbiter` alone (spec E): one GPU user at a time, chat generations before queued image jobs, FIFO within a
/// kind, and a waiter that gives up leaves no trace. No workers.
@MainActor
@Suite(.timeLimit(.minutes(1)))
struct ArbiterTests {
    private typealias Lease = ComputeArbiter.Lease

    /// A task asking for the lease, once it is waiting in line.
    private func waiter(_ arbiter: ComputeArbiter, _ who: ComputeArbiter.Holder) async throws -> Task<Lease, any Error> {
        let task = Task { try await arbiter.acquire(who) }
        let queued = await TestSupport.eventually(within: .seconds(5)) { arbiter.waiting.contains(who) }
        try #require(queued, "\(who) never started waiting")
        return task
    }

    @Test func oneHolderAtATime() async throws {
        let arbiter = ComputeArbiter()
        let (image, chat) = (UUID(), UUID())
        #expect(arbiter.holder == nil)
        let first = try await arbiter.acquire(.image(image))
        #expect(arbiter.holder == .image(image) && first.holder == .image(image))

        let second = try await waiter(arbiter, .chat(chat))
        #expect(arbiter.holder == .image(image), "the chat waits for the image job")
        first.release()
        let lease = try await second.value
        #expect(arbiter.holder == .chat(chat) && lease.holder == .chat(chat) && arbiter.waiting.isEmpty)

        first.release()
        #expect(arbiter.holder == .chat(chat), "a lease releases once: a second release does nothing")
        lease.release()
        #expect(arbiter.holder == nil)
        let again = try await arbiter.acquire(.image(image))
        #expect(arbiter.holder == .image(image), "a free GPU is granted at once")
        again.release()
    }

    @Test func chatGoesBeforeQueuedImages() async throws {
        let arbiter = ComputeArbiter()
        let (running, queuedA, queuedB, turn) = (UUID(), UUID(), UUID(), UUID())
        let current = try await arbiter.acquire(.image(running))
        let imageA = try await waiter(arbiter, .image(queuedA))
        let imageB = try await waiter(arbiter, .image(queuedB))
        let chat = try await waiter(arbiter, .chat(turn))
        #expect(arbiter.waiting == [.image(queuedA), .image(queuedB), .chat(turn)])

        // A message sent during a batch runs right after the current image, not after the whole queue.
        current.release()
        let chatLease = try await chat.value
        #expect(arbiter.holder == .chat(turn) && arbiter.waiting == [.image(queuedA), .image(queuedB)])
        chatLease.release()
        let a = try await imageA.value
        #expect(arbiter.holder == .image(queuedA))
        a.release()
        let b = try await imageB.value
        #expect(arbiter.holder == .image(queuedB))
        b.release()
        #expect(arbiter.holder == nil && arbiter.waiting.isEmpty)
    }

    @Test func fifoWithinKind() async throws {
        let arbiter = ComputeArbiter()
        let holder = try await arbiter.acquire(.chat(UUID()))
        let ids = (0..<4).map { _ in UUID() }
        let order: [ComputeArbiter.Holder] = [.image(ids[0]), .chat(ids[1]), .image(ids[2]), .chat(ids[3])]
        var tasks: [Task<Lease, any Error>] = []
        for who in order { tasks.append(try await waiter(arbiter, who)) }

        var granted: [ComputeArbiter.Holder] = []
        var lease = holder
        for _ in order {
            lease.release()
            let next = try #require(arbiter.holder)
            granted.append(next)
            lease = try await tasks[order.firstIndex(of: next)!].value
        }
        lease.release()
        #expect(granted == [.chat(ids[1]), .chat(ids[3]), .image(ids[0]), .image(ids[2])])
        #expect(arbiter.holder == nil)
    }

    @Test func cancelledWaiterIsRemoved() async throws {
        let arbiter = ComputeArbiter()
        let (image, turn, later) = (UUID(), UUID(), UUID())
        let held = try await arbiter.acquire(.image(image))
        let chat = try await waiter(arbiter, .chat(turn))
        let next = try await waiter(arbiter, .image(later))
        chat.cancel()
        await #expect(throws: CancellationError.self) { try await chat.value }
        #expect(arbiter.waiting == [.image(later)], "only the cancelled waiter left the line")
        #expect(arbiter.holder == .image(image))

        held.release()
        let lease = try await next.value
        #expect(arbiter.holder == .image(later), "the lease skips the waiter that gave up")
        lease.release()

        // A task cancelled before it asks never joins the line.
        let early = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await arbiter.acquire(.chat(UUID()))
        }
        await #expect(throws: CancellationError.self) { try await early.value }
        #expect(arbiter.holder == nil && arbiter.waiting.isEmpty)
    }

    /// The agent's turn holds the lease only for one `chat` command (spec E): it releases it before it queues its
    /// image, so the image doesn't wait on the turn that waits on it, even behind the user's own job.
    @Test func agentImageDoesNotWaitOnItsOwnTurn() async throws {
        let arbiter = ComputeArbiter()
        let (turn, users, agents) = (UUID(), UUID(), UUID())
        let generation = try await arbiter.acquire(.chat(turn))
        let usersJob = try await waiter(arbiter, .image(users))
        generation.release()  // the reply ended with a tool call
        let agentsJob = Task { try await arbiter.acquire(.image(agents)) }

        let first = try await usersJob.value
        #expect(arbiter.holder == .image(users), "the agent's images queue behind the user's")
        first.release()
        let image = try await agentsJob.value
        #expect(arbiter.holder == .image(agents) && image.holder == .image(agents))
        image.release()

        // The continuation asks again once its image is made.
        let continuation = try await arbiter.acquire(.chat(turn))
        #expect(arbiter.holder == .chat(turn))
        continuation.release()
        #expect(arbiter.holder == nil)
    }
}
