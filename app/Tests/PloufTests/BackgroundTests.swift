import Foundation
import Testing

@testable import Plouf

/// A Plouf server that already runs on this Mac, as one a terminal started, is taken over by the
/// app rather than refused for its port.
@MainActor
struct BackgroundTests {
    private let first = "a/First-GGUF:Q4", second = "a/Second-GGUF:Q4"

    private func setUp() throws -> (FakeRuntime, AppState) {
        let fake = try FakeRuntime("plouf-background", launcher: "background_server")
        for model in [first, second] { try fake.install(model) }
        let state = fake.state()
        state.options["--port"] = String(fake.port)
        return (fake, state)
    }

    /// Serves `model` as a terminal would, and waits for its lock.
    private func serve(_ model: String, on fake: FakeRuntime, port: Int? = nil) async throws -> Process {
        let process = Process()
        process.executableURL = fake.root.appending(path: ".venv/bin/python")
        process.arguments = [fake.root.appending(path: "install/launcher.py").path, "serve", "--model", model, "--port", String(port ?? fake.port)]
        try process.run()
        let runtime = Runtime(root: fake.root)
        try await waitFor(runtime.runningServer(preferring: port ?? fake.port)?.pid == process.processIdentifier, "the server's lock")
        return process
    }

    @Test func aServerAlreadyRunningIsTakenOverAndStopped() async throws {
        let (fake, state) = try setUp()
        defer { state.quit(); try? FileManager.default.removeItem(at: fake.root) }
        let process = try await serve(first, on: fake)
        defer { process.terminate() }
        await state.launch()
        state.adoptBackground()
        #expect(state.server.phase == .starting && state.server.inBackground)
        try await waitFor(state.server.phase == .ready, "ready")
        #expect(state.server.model == first && state.server.context == 4096)
        try await waitFor(state.server.activity.served == 7, "its status")
        #expect(!state.optionsChanged)
        state.stop()
        try await waitFor(state.server.phase == .stopped, "the stop")
        #expect(!process.isRunning && !state.busy)
    }

    /// One that ends by itself is no failure, and the next one is taken over in its turn, on
    /// whatever port it serves.
    @Test func serversThatComeAndGoAreFollowed() async throws {
        let (fake, state) = try setUp()
        defer { state.quit(); try? FileManager.default.removeItem(at: fake.root) }
        await state.launch()
        let following = Task { await state.followBackground() }
        defer { following.cancel() }
        #expect(state.server.phase == .stopped)
        let one = try await serve(first, on: fake)
        try await waitFor(state.server.phase == .ready, "the first")
        one.terminate()
        try await waitFor(state.server.phase == .stopped, "its end")
        let port = freePort(), two = try await serve(second, on: fake, port: port)
        defer { two.terminate() }
        try await waitFor(state.server.phase == .ready && state.server.model == second, "the second")
        #expect(state.server.settings.port == port)
    }

    @Test func quittingLeavesItRunning() async throws {
        let (fake, state) = try setUp()
        defer { try? FileManager.default.removeItem(at: fake.root) }
        let process = try await serve(first, on: fake)
        defer { process.terminate() }
        await state.launch()
        state.adoptBackground()
        try await waitFor(state.server.phase == .ready, "ready")
        #expect(state.quitCost.message == nil)
        state.quit()
        try await waitFor(!state.busy, "the quit")
        try await Task.sleep(for: .milliseconds(500))
        #expect(process.isRunning)
    }

    @Test func anotherModelTakesItsPlace() async throws {
        let (fake, state) = try setUp()
        defer { state.quit(); try? FileManager.default.removeItem(at: fake.root) }
        let process = try await serve(first, on: fake)
        defer { process.terminate() }
        await state.launch()
        // Before the app has looked for one: the start itself finds it.
        try await waitFor(portInUse(fake.port), "its port")
        state.start(second)
        try await waitFor(state.server.phase == .ready && state.server.model == second, "the switch")
        #expect(!process.isRunning && !state.server.inBackground)
        state.stop()
        try await waitFor(state.server.phase == .stopped, "the stop")
    }

    @Test func startingTheModelItServesKeepsIt() async throws {
        let (fake, state) = try setUp()
        defer { state.quit(); try? FileManager.default.removeItem(at: fake.root) }
        let process = try await serve(first, on: fake)
        defer { process.terminate() }
        await state.launch()
        try await waitFor(portInUse(fake.port), "its port")
        state.start(first)
        try await waitFor(state.server.phase == .ready, "ready")
        #expect(state.server.inBackground && process.isRunning)
    }

    /// The files a server leaves name no server once it has ended.
    @Test func whatAnEndedServerLeavesNamesNone() async throws {
        let (fake, state) = try setUp()
        defer { state.quit(); try? FileManager.default.removeItem(at: fake.root) }
        let process = try await serve(first, on: fake)
        process.terminate()
        process.waitUntilExit()
        await state.launch()
        state.adoptBackground()
        #expect(state.server.phase == .stopped && !state.server.running)
    }
}
