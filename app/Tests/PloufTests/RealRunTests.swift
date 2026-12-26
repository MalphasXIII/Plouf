import AppKit
import SwiftUI
import Testing
@testable import Plouf

/// The app with a packaged runtime and a model of this Mac, run by hand: `PLOUF_REAL_RUNTIME` names
/// the runtime's folder, `PLOUF_REAL_MODEL` the model's. What it needs is on no other Mac.
@MainActor @Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["PLOUF_REAL_MODEL"] != nil))
struct RealRunTests {
    nonisolated private static let environment = ProcessInfo.processInfo.environment

    private static func started() async throws -> (AppState, URL) {
        let folder = FileManager.default.temporaryDirectory.appending(path: "plouf-real-\(UUID().uuidString)")
        let model = environment["PLOUF_REAL_MODEL"] ?? "", defaults = UserDefaults.kept(in: folder)
        defaults.set([model], forKey: Preference.localModels)
        defaults.set(model, forKey: Preference.model)
        let state = AppState.forTests(in: folder, runtime: Runtime(root: URL(filePath: environment["PLOUF_REAL_RUNTIME"] ?? "")), defaults: defaults)
        await state.launch()
        state.options["--max-concurrent-requests"] = "1"
        state.options["--max-memory"] = "24G"
        state.start(model)
        try await waitFor(state.server.phase != .starting, "the start", seconds: 180)
        try #require(state.server.phase == .ready, "\(state.server.phase)")
        try await use(state, stats: "1")
        return (state, folder)
    }

    /// The engine with its detailed statistics on or off, started again where that changes them.
    private static func use(_ state: AppState, stats: String) async throws {
        let settings = state.server.settings
        await state.engine.load(settings)
        guard state.engine.options.first(where: { $0.name == "stats" })?.value != stats else { return }
        await state.engine.set("stats", to: stats, settings)
        try await Task.sleep(for: .seconds(3))
        for _ in 0..<120 {
            if let data = try? await URLSession.shared.data(for: settings.request("status")).0,
               (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["ready"] as? Bool == true { return }
            try await Task.sleep(for: .seconds(1))
        }
    }

    /// Asks for `tokens` words, always the same, and gives how fast the engine wrote them.
    private static func ask(_ state: AppState, _ text: String, tokens: Int) async throws -> Double {
        func counts() async throws -> (tokens: Double, ms: Double) {
            let data = try await URLSession.shared.data(for: state.server.settings.request("status")).0
            let metrics = try JSONDecoder().decode(LiveStatus.self, from: data).metrics
            return (metrics?.decode_output_tokens ?? 0, metrics?.decode_cycle_ms ?? 0)
        }
        let listed = try await URLSession.shared.data(for: state.server.settings.request("v1/models")).0
        let models = (try JSONSerialization.jsonObject(with: listed) as? [String: Any])?["data"] as? [[String: Any]]
        let model = try #require(models?.first?["id"] as? String), before = try await counts()
        var request = state.server.settings.request("v1/chat/completions")
        request.httpMethod = "POST"
        request.timeoutInterval = 300
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": model, "max_tokens": tokens, "temperature": 0, "messages": [["role": "user", "content": text]],
        ] as [String: Any])
        let (answer, response) = try await URLSession.shared.data(for: request)
        try #require((response as? HTTPURLResponse)?.statusCode == 200, "\(String(decoding: answer.prefix(300), as: UTF8.self))")
        let after = try await counts()
        return (after.tokens - before.tokens) / (after.ms - before.ms) * 1000
    }

    /// How long the main thread kept work waiting, asked every 20 ms from another one, and the
    /// processor time the app took meanwhile, in cores.
    private final class Stalls: @unchecked Sendable {
        private let lock = NSLock()
        private var waits: [Double] = [], over = false, since = ContinuousClock.now, before = clock()

        init() {
            Thread.detachNewThread { [self] in
                while !lock.withLock({ over }) {
                    let asked = ContinuousClock.now, done = DispatchSemaphore(value: 0)
                    DispatchQueue.main.async { done.signal() }
                    done.wait()
                    let wait = (ContinuousClock.now - asked) / .milliseconds(1)
                    lock.withLock { waits.append(wait) }
                    Thread.sleep(forTimeInterval: 0.02)
                }
            }
        }

        /// The median, the 99th percentile and the longest wait since the last call, in ms, and the cores used.
        func take() -> (median: Double, p99: Double, longest: Double, cores: Double) {
            let now = ContinuousClock.now, used = clock()
            defer { since = now; before = used }
            let sorted = lock.withLock { defer { waits = [] }; return waits.sorted() }
            guard !sorted.isEmpty else { return (0, 0, 0, 0) }
            return (sorted[sorted.count / 2], sorted[min(sorted.count - 1, sorted.count * 99 / 100)], sorted[sorted.count - 1],
                    Double(used - before) / Double(CLOCKS_PER_SEC) / ((now - since) / .seconds(1)))
        }

        func end() { lock.withLock { over = true } }
    }

    /// A server that already serves the real model is taken over, left running by a quit, taken
    /// over again, stopped, and started by the app; the window never holds its user up meanwhile.
    @Test(.enabled(if: environment["PLOUF_TAKEOVER"] != nil)) func theServerAlreadyRunningIsTakenOver() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "plouf-real-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let model = Self.environment["PLOUF_REAL_MODEL"] ?? "", defaults = UserDefaults.kept(in: folder)
        defaults.set([model], forKey: Preference.localModels)
        let runtime = Runtime(root: URL(filePath: Self.environment["PLOUF_REAL_RUNTIME"] ?? ""))
        func launched() async -> AppState {
            let state = AppState.forTests(in: folder, runtime: runtime, defaults: defaults)
            for (flag, value) in [("--port", "8000"), ("--max-memory", "24G"), ("--max-context", "262144"), ("--max-concurrent-requests", "1")] {
                state.options[flag] = value
            }
            await state.launch()
            state.adoptBackground()
            return state
        }
        let found = try #require(runtime.runningServer(preferring: 8000))
        let first = await launched()
        try await waitFor(first.server.phase == .ready, "the take-over")
        #expect(first.server.model == model && first.server.inBackground)
        let window = await Snapshot.window(MainView().environment(first), size: CGSize(width: 1200, height: 800), appearance: .darkAqua)
        defer { window.orderOut(nil) }
        let stalls = Stalls()
        defer { stalls.end() }
        func measure(_ name: String, most: Double = 250) {
            let (median, p99, longest, cores) = stalls.take()
            print(String(format: "MESURE %@ : mediane %.1f ms, p99 %.1f ms, max %.0f ms, %.2f coeur", name, median, p99, longest, cores))
            #expect(longest < most, "\(name)")
        }
        first.section = .live
        try await Task.sleep(for: .seconds(2))
        _ = stalls.take()
        try await Task.sleep(for: .seconds(8))
        measure("Live au repos")
        for (index, question) in ["Écris une longue histoire de renard, avec un tableau et une liste.", "Explique le quicksort, avec le code Python complet et des tests.",
                                  "Compare en détail trois types de télescopes."].enumerated() {
            first.section = .chat
            first.showsPeek = index > 0
            first.draft.text = question
            first.sendDraft()
            try await Task.sleep(for: .seconds(6))
            measure("Chat \(index + 1), \(index > 0 ? "avec" : "sans") Live a cote")
            first.section = .live
            try await Task.sleep(for: .seconds(6))
            measure("Live \(index + 1) pendant l'ecriture")
            try await waitFor(first.chats.streaming == nil, "the answer", seconds: 180)
            #expect(first.chats.current?.messages.last?.text.count ?? 0 > 200)
        }
        for section in [AppState.Section.models, .server, .settings, .chat, .live] {
            first.section = section
            try await Task.sleep(for: .seconds(1))
        }
        measure("Changements de page")
        window.orderOut(nil)
        first.quit()
        try await waitFor(!first.busy, "the quit", seconds: 60)
        #expect(kill(found.pid, 0) == 0)
        let second = await launched()
        try await waitFor(second.server.phase == .ready, "the second take-over")
        second.stop()
        try await waitFor(second.server.phase == .stopped, "the stop", seconds: 60)
        #expect(kill(found.pid, 0) != 0 && !portInUse(8000))
        for _ in 0..<2 {
            second.start(model)
            try await waitFor(second.server.phase == .ready, "the app's own start", seconds: 180)
            #expect(!second.server.inBackground)
            _ = try await Self.ask(second, "Dis bonjour.", tokens: 60)
            second.stop()
            try await waitFor(second.server.phase == .stopped, "its stop", seconds: 60)
        }
        second.quit()
        try await waitFor(!second.busy, "the last quit", seconds: 60)
    }

    @Test func theScreensWithARealModel() async throws {
        let (state, folder) = try await Self.started()
        defer { state.quit(); try? FileManager.default.removeItem(at: folder) }
        let kept = UserDefaults.standard.string(forKey: "liveTab")
        defer { UserDefaults.standard.set(kept, forKey: "liveTab") }
        UserDefaults.standard.set("Overview", forKey: "liveTab")
        state.section = .live
        state.live.reach = 60
        let window = await Snapshot.window(MainView().environment(state), size: CGSize(width: 1400, height: 1000), appearance: .darkAqua)
        defer { window.orderOut(nil) }
        func save(_ name: String) async {
            guard let directory = Snapshot.directory else { return }
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try? await Snapshot.picture(of: window)?.representation(using: .png, properties: [:])?.write(to: directory.appending(path: "real-\(name).png"))
        }
        for text in ["Explain why the sky is blue, then why sunsets are red.", "Write a tale about a fox and a lighthouse."] {
            _ = try await Self.ask(state, text, tokens: 700)
            try await Task.sleep(for: .seconds(2))
        }
        let asked = Task { try await Self.ask(state, "Write a Python quicksort with tests.", tokens: 700) }
        try await Task.sleep(for: .seconds(4))
        #expect(!state.live.cycles.isEmpty && state.live.shown?.writing != nil)
        #expect((state.live.shown?.machine.gpuLoad ?? 0) > 0.5, "the GPU's load as it writes: \(state.live.shown?.machine.gpuLoad ?? -1)")
        await save("live")
        _ = try await asked.value
        state.live.filter = .slow
        let slow = try #require(state.live.visibleCycles.filter { !$0.tree.isEmpty }.max { $0.wall < $1.wall })
        state.live.pick(slow)
        #expect(slow.verified != nil)
        for tab in ["Cycles", "Requests", "Memory and caches"] {
            UserDefaults.standard.set(tab, forKey: "liveTab")
            try await Task.sleep(for: .seconds(1))
            await save("live-\(tab.prefix(6).lowercased())")
        }
        state.live.goLive()
        state.showsPeek = true
        state.section = .chat
        state.draft.text = "Explain in a few lines, with a small table, how a refracting telescope differs from a reflecting one."
        state.sendDraft()
        try await Task.sleep(for: .seconds(9))
        await save("chat")
        window.appearance = NSAppearance(named: .aqua)
        for section in [AppState.Section.models, .server, .settings, .chat] {
            state.section = section
            try await Task.sleep(for: .seconds(1.5))
            await save("\(section.rawValue)-light")
        }
    }

    /// The pictures of the README, at twice the size, and the frames of its moving one.
    @Test(.enabled(if: environment["PLOUF_README"] != nil)) func theReadmePictures() async throws {
        UserDefaults.standard.setVolatileDomain(["AppleLocale": "en_US", "AppleLanguages": ["en-US"]], forName: UserDefaults.argumentDomain)
        let (state, folder) = try await Self.started()
        defer { state.quit(); try? FileManager.default.removeItem(at: folder) }
        let kept = UserDefaults.standard.string(forKey: "liveTab")
        defer { UserDefaults.standard.set(kept, forKey: "liveTab") }
        UserDefaults.standard.set("Overview", forKey: "liveTab")
        state.section = .live
        state.live.reach = 60
        let directory = try #require(Snapshot.directory)
        try FileManager.default.createDirectory(at: directory.appending(path: "frames"), withIntermediateDirectories: true)
        let window = await Snapshot.window(MainView().environment(state), size: CGSize(width: 1400, height: 1000), appearance: .darkAqua)
        defer { window.orderOut(nil) }
        func save(_ name: String, scale: CGFloat = 2) async {
            try? await Snapshot.picture(of: window, scale: scale)?.representation(using: .png, properties: [:])?.write(to: directory.appending(path: "\(name).png"))
        }
        let asking = Task {
            for text in ["Explain why the sky is blue, then why sunsets are red.", "Tell the story of a fox and a lighthouse.",
                         "Write a Python quicksort with tests.", "Explain the life of a star, from its birth to its end.",
                         "Write a SQL schema for a small library, with comments.", "Write a Swift binary search tree with insert, find and remove."] {
                _ = try await Self.ask(state, text, tokens: 900)
                try await Task.sleep(for: .seconds(1.5))
            }
        }
        try await Task.sleep(for: .seconds(38))
        for _ in 0..<40 where (state.live.shown?.writing ?? 0) < 90 || (state.live.shown?.machine.gpuLoad ?? 0) < 0.9 {
            try await Task.sleep(for: .seconds(0.25))
        }
        await save("live")
        for frame in 0..<40 {
            await save(String(format: "frames/%03d", frame), scale: 1)
            try await Task.sleep(for: .seconds(0.4))
        }
        _ = try await asking.value
        let long = try #require(state.live.visibleCycles.filter { $0.tree.count > 6 }.max { ($0.accepted, $0.wall) < ($1.accepted, $1.wall) })
        state.live.pick(long)
        for tab in ["Cycles", "Requests", "Memory and caches", "All metrics"] {
            UserDefaults.standard.set(tab, forKey: "liveTab")
            try await Task.sleep(for: .seconds(1.5))
            await save("live-\(tab.split(separator: " ")[0].lowercased())")
        }
        state.live.goLive()
        state.showsPeek = true
        state.section = .chat
        state.draft.text = "Explain in a few lines, with a small table, how a refracting telescope differs from a reflecting one."
        state.sendDraft()
        try await Task.sleep(for: .seconds(13))
        await save("chat")
        try await Task.sleep(for: .seconds(12))
        await save("chat-end")
        for section in [AppState.Section.models, .server, .settings] {
            state.section = section
            try await Task.sleep(for: .seconds(1.5))
            await save(section.rawValue)
        }
        window.appearance = NSAppearance(named: .aqua)
        for section in [AppState.Section.live, .chat, .server] {
            state.section = section
            try await Task.sleep(for: .seconds(2))
            await save("\(section.rawValue)-light")
        }
    }

    /// What Live costs the engine: the same words asked with its window shown and without, in turn.
    @Test(.enabled(if: environment["PLOUF_REAL_COST"] != nil)) func whatLiveCosts() async throws {
        let (state, folder) = try await Self.started()
        defer { state.quit(); try? FileManager.default.removeItem(at: folder) }
        let text = "Tell the life of a star, from the cloud it is born in to its end."
        for stats in ["1", "0", "0", "1"] {
            try await Self.use(state, stats: stats)
            _ = try await Self.ask(state, text, tokens: 500)
            for pair in 0..<8 {
                for shown in pair % 2 == 0 ? [true, false] : [false, true] {
                    var window: NSWindow?
                    if shown {
                        state.section = .live
                        window = await Snapshot.window(MainView().environment(state), size: CGSize(width: 1400, height: 900), appearance: .darkAqua)
                        window?.setFrameOrigin(NSScreen.main?.visibleFrame.origin ?? .zero)
                    }
                    try await Task.sleep(for: .seconds(1))
                    var used = rusage(), end = rusage()
                    getrusage(RUSAGE_SELF, &used)
                    let start = Date.now, speed = try await Self.ask(state, text, tokens: 500)
                    getrusage(RUSAGE_SELF, &end)
                    func seconds(_ time: timeval) -> Double { Double(time.tv_sec) + Double(time.tv_usec) / 1e6 }
                    let cpu = seconds(end.ru_utime) + seconds(end.ru_stime) - seconds(used.ru_utime) - seconds(used.ru_stime)
                    print("COST,\(stats),\(pair),\(shown ? 1 : 0),\(speed),\(cpu / Date.now.timeIntervalSince(start))")
                    window?.orderOut(nil)
                }
            }
        }
    }
}
