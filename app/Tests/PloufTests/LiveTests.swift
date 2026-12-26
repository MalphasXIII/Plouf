import AppKit
import Foundation
import SwiftUI
import Testing
@testable import Plouf

@MainActor struct LiveTests {
    /// A status with the counts given, its cycles numbered to `total`.
    static func status(tokens: Double, ms: Double, read: Double = 0, readMs: Double = 0, total: Int = 0, recent: Int = 0,
                       instance: String = "a", at: Date = Date(timeIntervalSince1970: 1_000_000), request: Bool = true) throws -> LiveStatus {
        let cycles = (0..<recent).map { "[\(20 + $0 % 7).5,\(18 + $0 % 7).25,5,\(1 + $0 % 4),1,7,\(Int(at.timeIntervalSince1970 * 1000) - (recent - 1 - $0) * 25)]" }.joined(separator: ",")
        let trees = Array(repeating: "[0,5,2,1000,0,0,2,810,0,1,1,300,1,0,1,620,1,2,2,700,4,0,0,60]", count: recent).joined(separator: ",")
        let json = """
        {"metrics":{"decode_output_tokens":\(tokens),"decode_cycle_ms":\(ms),"prefill_input_tokens":\(read),"prefill_wall_ms":\(readMs),
         "drafted_tokens":\(tokens * 2),"accepted_draft_tokens":\(tokens / 2),"decode_tokens_per_second":94.4,"prefill_tokens_per_second":1090,
         "ttft_ms":{"p50":280.7},"itl_ms":{"p50":13.1}},
         "cycles":{"total":\(total),"recent":[\(cycles)],"trees":[\(trees)]},"instance":{"id":"\(instance)"},
         "memory_actual":{"current_bytes":21302247424},
         "memory_governor":{"limit_bytes":25726861312,"host_telemetry":{"phys_footprint_bytes":21854698640},"accounts":[{"name":"kv","current_bytes":105250816},{"name":"states","current_bytes":708116480}]},
         "memory_plan":{"model":{"memory":{"target_weights_bytes":17313039360,"draft_weights_bytes":406208512,"vision_weights_bytes":901939200,"shared_prefill_bytes":1074429952,"shared_decode_bytes":45793280}}},
         "kv":{"pages_allocated":512,"pages_active":16,"pages_cache":220},"state":{"bytes":517734400},
         "disk":{"capacity_bytes":34359738368,"limit_bytes":6406394880,"used_bytes":1906394880,"read_bytes":0,"written_bytes":0},
         "cache":{"hits":9,"cold_misses":13,"prompt_tokens":3580,"reused_tokens":1400,"reused_disk_tokens":512},
         "capabilities":{"max_context_tokens":262144},"thermal_state":"nominal",
         "active_requests":[\(request ? #"{"id":13,"phase":"decode","prompt_tokens":18325,"prompt_processed":18325,"generated_tokens":166,"age_ms":2304.7}"# : "")]}
        """
        return try JSONDecoder().decode(LiveStatus.self, from: Data(json.utf8))
    }

    /// A speed is the tokens over the time the engine worked on them, the last second's and the last
    /// ten's; none while it did nothing, rather than a slow one.
    @Test func speedsCountOnlyTheTimeTheEngineWorked() throws {
        let live = LiveStore(), start = Date(timeIntervalSince1970: 1_000_000)
        live.take(try Self.status(tokens: 100, ms: 1000), machine: Machine(), at: start)
        #expect(live.latest?.writing == nil)
        live.take(try Self.status(tokens: 190, ms: 2000), machine: Machine(), at: start + 1)
        #expect(live.latest?.writing == 90 && live.latest?.writingSmooth == 90)
        live.take(try Self.status(tokens: 300, ms: 3000), machine: Machine(), at: start + 2)
        #expect(live.latest?.writing == 110 && live.latest?.writingSmooth == 100)
        // Nothing written since: no speed now, the last ten seconds' still.
        live.take(try Self.status(tokens: 300, ms: 3000), machine: Machine(), at: start + 3)
        #expect(live.latest?.writing == nil && live.latest?.writingSmooth == 100)
        live.take(try Self.status(tokens: 300, ms: 3000), machine: Machine(), at: start + 13)
        #expect(live.latest?.writingSmooth == nil)
        #expect(live.latest?.acceptance == nil)
    }

    /// Each cycle is taken once, whatever two polls share; another engine's start anew.
    @Test func cyclesAreTakenOnce() throws {
        let live = LiveStore()
        live.take(try Self.status(tokens: 1, ms: 1, total: 5, recent: 5), machine: Machine())
        live.take(try Self.status(tokens: 2, ms: 2, total: 8, recent: 8), machine: Machine())
        #expect(live.cycles.map(\.id) == Array(1...8))
        live.take(try Self.status(tokens: 3, ms: 3, total: 500, recent: 128), machine: Machine())
        #expect(live.cycles.map(\.id) == Array(1...8) + Array(373...500))
        #expect(live.lost == 364)
        live.take(try Self.status(tokens: 1, ms: 1, total: 3, recent: 3, instance: "b"), machine: Machine())
        // Numbered on from the first engine's.
        #expect(live.cycles.suffix(3).map(\.id) == [501, 502, 503] && live.cycles.count == 139)
        #expect(live.events.contains { $0.kind == .session })
        #expect(live.latest?.writing == nil)
    }

    /// The vision shows as it is in memory, not as the engine planned it, and its coming and going are told.
    @Test func theVisionIsInMemoryOnlyForImages() throws {
        let live = LiveStore(), start = Date(timeIntervalSince1970: 1_000_000), size = 901_939_200.0
        for (second, held, loads) in [(0, 0.0, 0.0), (1, size, 1), (2, size, 1), (3, 0, 1)] {
            var status = try Self.status(tokens: Double(second) * 100, ms: Double(second) * 1000)
            status.images = .init(encodes: loads, weights_bytes: held, weights_loads: loads, last_weights_load_ms: 300)
            live.take(status, machine: Machine(), at: start + Double(second))
            #expect(MemoryPanel.parts(status, machine: nil).contains { $0.name == "Vision" } == (held > 0))
        }
        #expect(live.events.filter { [.visionIn, .visionOut].contains($0.kind) }.map(\.at) == [start + 1, start + 3])
    }

    @Test func squaresShareTheWhole() {
        #expect(SquareMap.owners([50, 25], total: 100, cells: 8) == [0, 0, 0, 0, 1, 1, nil, nil])
        // One too small for a square still shows one, and too much never overflows.
        #expect(SquareMap.owners([1, 200], total: 100, cells: 4) == [0, 1, 1, 1])
        #expect(SquareMap.owners([1], total: 0, cells: 2) == [nil, nil])
    }

    @Test func everyFieldOfAStatusIsListed() {
        let fields = Metric.fields(of: Data(#"{"a":{"used_bytes":1073741824,"on":true},"b":[1,2],"c":[{"name":"kv","x":3}],"d":null,"h":{"buckets":{"1":2},"sum":4}}"#.utf8))
        #expect(fields.map(\.name) == ["a.on", "a.used_bytes", "b", "c[kv].name", "c[kv].x", "d", "h.sum"])
        #expect(fields.map(\.value) == ["yes", LiveFormat.memory(1_073_741_824), "1, 2", "kv", "3", "–", "4"])
    }

    /// The table saved holds figures alone.
    @Test func theTableHoldsNoTextOfRequests() throws {
        let live = LiveStore()
        live.take(try Self.status(tokens: 1, ms: 1, total: 2, recent: 2), machine: Machine())
        let lines = live.table().split(separator: "\n")
        #expect(lines.count == 7 && lines[2].split(separator: ",").count == lines[3].split(separator: ",", omittingEmptySubsequences: false).count)
        #expect(!live.table().contains("/"))
    }

    /// A history of a minute, a reading a second, an engine started again in its middle.
    private static func minute() throws -> LiveStore {
        let live = LiveStore(), start = Date(timeIntervalSince1970: 1_000_000)
        for second in 0..<60 {
            let at = start + Double(second), own = second % 30
            live.take(try status(tokens: Double(own * 90), ms: Double(own * 1000), total: own * 40, recent: min(40, own * 40),
                                 instance: second < 30 ? "a" : "b", at: at),
                      machine: Machine(), setup: LiveSetup(model: "M", mtp: second < 30 ? "Original" : "Rank 32"), at: at)
        }
        return live
    }

    /// Every panel reads the instant the cursor is at; what comes meanwhile is kept, and going back
    /// to now shows it.
    @Test func theCursorHoldsOneInstant() throws {
        let live = try Self.minute(), start = Date(timeIntervalSince1970: 1_000_000)
        #expect(live.shown == live.latest)
        live.select(start + 20.2)
        #expect(live.shown?.at == start + 20 && live.paused)
        live.take(nil, machine: Machine(), at: start + 60)
        #expect(live.shown?.at == start + 20 && live.end == start + 59 && live.samples.count == 61)
        // The pointer looks elsewhere while it is over a graph.
        live.hover = start + 5
        #expect(live.shown?.at == start + 5)
        // Before the history there is nothing: no figure of another time in its place.
        live.hover = start - 30
        #expect(live.shown == nil)
        live.goLive()
        #expect(live.shown?.at == start + 60 && live.silent && live.shown?.writing == nil)
    }

    @Test func aCyclePickedIsLeftForTheNextOfThoseFiltered() throws {
        let live = try Self.minute()
        live.filter = .few
        let few = live.filter.pick(live.visibleCycles)
        #expect(!few.isEmpty && few.allSatisfy { $0.kept == 1 && $0.accepted == 0 })
        live.pick(few[3])
        #expect(live.pickedCycle == few[3] && live.instant == few[3].ended)
        // The figures beside it are of the second it was in, read after it.
        #expect(live.shown.map { $0.at >= few[3].ended } == true)
        live.step(1)
        #expect(live.pickedCycle == few[4])
        live.step(-1); live.step(-1)
        #expect(live.pickedCycle == few[2])
        let cycle = few[2]
        #expect(cycle.verified == 4 && cycle.proposed == 7 && cycle.leftOut == 3 && cycle.tree.count == 6 && cycle.tree[2].state == .refused)
    }

    /// An interval's speed counts nothing of the change from one engine to the next.
    @Test func anIntervalAcrossARestartCountsEachEngineAlone() throws {
        let live = try Self.minute()
        live.keepReference()
        let run = try #require(live.reference)
        #expect(run.written == 58 * 90 && run.writing == 90 && run.setup.mtp == "Rank 32")
        #expect(live.events.contains { $0.kind == .session && $0.note.contains("Rank 32") })
    }

    @Test func aHistorySavedOpensAsItWas() throws {
        let live = try Self.minute()
        let data = try live.trace()
        try live.open(data, name: "a.json")
        let opened = try #require(live.opened)
        #expect(opened.samples == live.samples && opened.cycles == live.cycles && opened.events == live.events)
        #expect(opened.shown == live.latest && opened.file == "a.json")
        #expect(throws: (any Error).self) { try live.open(Data(#"{"format":"other","version":1}"#.utf8), name: "b") }
    }

    /// This Mac's counters: whatever it gives is likely, and two readings make the rates.
    @Test func theMacsCountersAreLikely() async throws {
        let sensors = Sensors()
        _ = await sensors.read()
        try await Task.sleep(for: .milliseconds(400))
        let machine = await sensors.read()
        let memory = try #require(machine.memory)
        #expect(memory.total == Double(ProcessInfo.processInfo.physicalMemory) && memory.apps > 0 && memory.free >= 0)
        #expect(machine.cores.count == ProcessInfo.processInfo.processorCount && machine.cores.allSatisfy { (0...1).contains($0) })
        for heat in [machine.gpuTemperature, machine.cpuTemperature, machine.ssdTemperature].compactMap({ $0 }) { #expect((10...130).contains(heat)) }
        for watts in [machine.gpuPower, machine.cpuPower, machine.systemPower].compactMap({ $0 }) { #expect((0...1000).contains(watts)) }
        #expect(await sensors.everything(machine).count > 30)
    }

    @Test func pictures() async throws {
        let state = AppState.forTests(in: FileManager.default.temporaryDirectory.appending(path: "plouf-live-\(UUID().uuidString)"))
        let sensors = Sensors(), start = Date.now.addingTimeInterval(-290)
        _ = await sensors.read()
        try await Task.sleep(for: .milliseconds(500))
        let machine = await sensors.read()
        let setup = LiveSetup(model: "Qwen4-35B-A3B", build: "0.6.0", mtp: "Rank 32", requests: "1")
        for second in 0..<290 {
            let wave = 94 + 8 * sin(Double(second) / 9) + 4 * sin(Double(second) / 2.3)
            let last = state.live.samples.last { $0.status != nil }?.status?.metrics
            let at = start + Double(second)
            if (200..<206).contains(second) { state.live.take(nil, machine: machine, setup: setup, at: at); continue }
            state.live.take(try Self.status(tokens: (last?.decode_output_tokens ?? 0) + wave, ms: (last?.decode_cycle_ms ?? 0) + 1000,
                                            read: Double(second / 40) * 1800, readMs: Double(second / 40) * 1650, total: second * 40, recent: min(128, second * 40),
                                            at: at, request: second % 40 > 4),
                            machine: machine, setup: setup, at: at)
        }
        func save(_ name: String, _ size: CGSize) async {
            await Snapshot.save(name, size: size, LivePanels(live: state.live).environment(state).ploufLook()
                .frame(maxHeight: .infinity, alignment: .top).background(Theme.ground))
        }
        let kept = UserDefaults.standard.string(forKey: "liveTab")
        defer { UserDefaults.standard.set(kept, forKey: "liveTab") }
        for tab in ["Overview", "Requests", "Cycles", "Memory and caches"] {
            UserDefaults.standard.set(tab, forKey: "liveTab")
            if tab == "Cycles" { state.live.pick(try #require(state.live.visibleCycles.dropLast(30).last)) }
            await save("live-\(tab.lowercased().prefix(8))", CGSize(width: 1400, height: tab == "Overview" ? 1010 : 800))
            state.live.goLive()
        }
        UserDefaults.standard.set("Overview", forKey: "liveTab")
        state.live.keepReference()
        state.live.reach = 60
        state.live.select(Date.now.addingTimeInterval(-30))
        await save("live-narrow-compare", CGSize(width: 900, height: 1500))
    }
}
