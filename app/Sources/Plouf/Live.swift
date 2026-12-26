import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// The server's status as the Live screen reads it (docs/api.md, /status); a field an engine
/// doesn't give is nil.
struct LiveStatus: Codable, Sendable, Equatable {
    struct Metrics: Codable, Sendable, Equatable {
        struct Spread: Codable, Sendable, Equatable {
            var p50: Double?, p95: Double?
            /// The middle one; the engine gives 0 where it has timed none.
            var median: Double? { p50.flatMap { $0 > 0 ? $0 : nil } }
        }
        var ttft_ms: Spread?, itl_ms: Spread?
        var prefill_input_tokens: Double?, prefill_wall_ms: Double?, prefill_tokens_per_second: Double?
        var decode_output_tokens: Double?, decode_cycle_ms: Double?, decode_tokens_per_second: Double?
        var drafted_tokens: Double?, accepted_draft_tokens: Double?
    }
    struct Memory: Codable, Sendable, Equatable { var current_bytes: Double?, peak_bytes: Double? }
    struct Governor: Codable, Sendable, Equatable {
        struct Host: Codable, Sendable, Equatable { var phys_footprint_bytes: Double? }
        struct Account: Codable, Sendable, Equatable { var name: String, current_bytes: Double }
        var limit_bytes: Double?, charged_bytes: Double?, host_telemetry: Host?, accounts: [Account]?
    }
    struct Plan: Codable, Sendable, Equatable {
        struct Model: Codable, Sendable, Equatable {
            struct Parts: Codable, Sendable, Equatable {
                var target_weights_bytes: Double?, draft_weights_bytes: Double?, vision_weights_bytes: Double?
                var shared_prefill_bytes: Double?, shared_decode_bytes: Double?
            }
            var memory: Parts?
        }
        var model: Model?
    }
    struct KV: Codable, Sendable, Equatable {
        var pages_allocated: Double?, pages_active: Double?, pages_cache: Double?, pages_free: Double?
    }
    struct State: Codable, Sendable, Equatable { var entries: Double?, bytes: Double? }
    struct Disk: Codable, Sendable, Equatable {
        var capacity_bytes: Double?, limit_bytes: Double?, used_bytes: Double?, read_bytes: Double?, written_bytes: Double?
        var kv_blocks: Double?, off_reason: String?
    }
    struct Cache: Codable, Sendable, Equatable {
        var hits: Double?, cold_misses: Double?, prompt_tokens: Double?, reused_tokens: Double?, reused_disk_tokens: Double?
    }
    struct Request: Codable, Sendable, Equatable, Identifiable {
        var id: Int, phase: String?, prompt_tokens: Double?, prompt_processed: Double?, generated_tokens: Double?
        var max_new_tokens: Double?, age_ms: Double?
    }
    struct Cycles: Codable, Sendable, Equatable { var total: Int, recent: [[Double]], trees: [[Int]]? }
    struct Capabilities: Codable, Sendable, Equatable { var max_context_tokens: Double? }
    struct Instance: Codable, Sendable, Equatable { var id: String?, started_at: Double? }
    struct Admission: Codable, Sendable, Equatable { var waiting: Double?, oldest_wait_ms: Double? }
    struct Weights: Codable, Sendable, Equatable { var released: Bool? }
    /// The vision, which an engine from 0.6.0 loads for an image and frees after; older ones don't tell.
    struct Images: Codable, Sendable, Equatable { var encodes: Double?, weights_bytes: Double?, weights_loads: Double?, last_weights_load_ms: Double? }
    struct Detail: Codable, Sendable, Equatable {
        struct Depth: Codable, Sendable, Equatable { var proposed: Double, verified: Double, accepted: Double }
        var sources: [String: [Depth]]
    }

    var metrics: Metrics?, memory_actual: Memory?, memory_governor: Governor?, memory_plan: Plan?
    var kv: KV?, state: State?, disk: Disk?, cache: Cache?
    var active_requests: [Request]?, cycles: Cycles?, capabilities: Capabilities?, instance: Instance?, weights: Weights?, admission: Admission?, images: Images?
    var memory_pressure: String?, thermal_state: String?
    var plouf: Detail?
}

/// A word guessed ahead in a cycle, by its place in the tree: under which other, from where, how
/// likely the engine held it to be kept, and what came of it. Not which word it was.
struct Guess: Codable, Sendable, Equatable {
    enum State: Int, Codable, Sendable { case leftOut, refused, accepted }
    static let sources = ["draft", "lookup", "both", "grammar", "cutoff", "unknown", "second"]
    var parent: Int, source: Int, state: State, chance: Double

    /// A cycle's tree as the status gives it, four figures a word.
    static func tree(_ figures: [Int]) -> [Guess] {
        var tree: [Guess] = [], at = 0
        while at + 3 < figures.count {
            let state = State(rawValue: figures[at + 2]) ?? .refused
            tree.append(Guess(parent: figures[at], source: figures[at + 1], state: state, chance: Double(figures[at + 3]) / 1000))
            at += 4
        }
        return tree
    }
}

/// One pass of the engine's: when it ended, how long it took, how much of it the GPU worked, the
/// words it guessed ahead, the rows it verified and the tokens it kept.
struct Cycle: Codable, Sendable, Equatable, Identifiable {
    var id: Int
    var wall: Double, gpu: Double, rows: Int, kept: Int, lanes: Int
    var proposed: Int?
    var ended = Date.distantPast
    /// The guesses as a tree, the word the cycle starts from first; empty where the engine keeps none.
    var tree: [Guess] = []

    /// A row a request is the word it starts from: the others verify guesses, and a token kept a
    /// request is the model's own.
    var verified: Int { max(0, rows - lanes) }
    var accepted: Int { min(verified, max(0, kept - lanes)) }
    var leftOut: Int? { proposed.map { max(0, $0 - verified) } }
}

/// Which cycles to look at.
enum CycleFilter: String, CaseIterable, Sendable {
    case all = "All", slow = "Slow", few = "No guess kept", leftOut = "Guesses left out"

    /// A slow one takes a quarter more than the middle one of those looked at.
    func pick(_ cycles: ArraySlice<Cycle>) -> [Cycle] {
        switch self {
        case .all: return Array(cycles)
        case .slow:
            guard !cycles.isEmpty else { return [] }
            let middle = cycles.map(\.wall).sorted()[cycles.count / 2]
            return cycles.filter { $0.wall > middle * 1.15 }
        case .few: return cycles.filter { $0.accepted == 0 }
        case .leftOut: return cycles.filter { ($0.leftOut ?? 0) > 0 }
        }
    }
}

/// What the engine ran with, as the screen names it and a comparison sets side by side.
struct LiveSetup: Codable, Sendable, Equatable {
    var model = "", build = "", mtp = "", adapter = "", requests = ""
    /// The engine's other options that are on, by their names.
    var options: [String: String] = [:]

    var fields: [(name: String, value: String)] {
        [("Model", model), ("Version", build), ("MTP layer", mtp), ("LoRA", adapter), ("Requests at once", requests)]
            .filter { !$0.1.isEmpty } + options.sorted { $0.key < $1.key }.map { ($0.key, $0.value) }
    }
}

/// Something that happened, on the graphs' time.
struct LiveEvent: Codable, Sendable, Equatable, Identifiable {
    enum Kind: String, Codable, Sendable {
        case session = "Engine started", silent = "No answer", back = "Answers again"
        case waiting = "Waiting", reading = "Reading a prompt", writing = "Writing", idle = "Idle", asleep = "Memory freed"
        case visionIn = "Vision loaded", visionOut = "Vision freed"
    }
    var at: Date, kind: Kind, note = ""
    var id: String { "\(at.timeIntervalSince1970) \(kind.rawValue)" }
}

/// One figure of the Live screen's list of all of them.
struct Metric: Sendable, Equatable, Identifiable {
    enum Group: String, CaseIterable, Sendable {
        case engine = "engine", mac = "this mac", sensors = "sensors", chip = "chip"
        var title: String { self == .mac ? "This Mac" : rawValue.prefix(1).uppercased() + rawValue.dropFirst() }
    }
    let group: Group, name: String, value: String
    let search: String
    var id: String { group.rawValue + name }

    init(_ group: Group, _ name: String, _ value: String) {
        (self.group, self.name, self.value) = (group, name, value)
        search = "\(group.rawValue) \(name)".lowercased()
    }

    /// Every field of the engine's status, by its path; a list of figures as how many it holds, and
    /// the counts of a histogram's bands left out, its count and sum being there.
    static func fields(of data: Data) -> [Metric] {
        guard let status = try? JSONSerialization.jsonObject(with: data) else { return [] }
        var found: [Metric] = []
        func visit(_ value: Any, _ path: String) {
            switch value {
            case let fields as [String: Any]:
                for key in fields.keys.sorted() where key != "buckets" { visit(fields[key]!, path.isEmpty ? key : "\(path).\(key)") }
            case let list as [Any]:
                if list.count <= 40, list.contains(where: { $0 is [String: Any] }) {
                    for (index, item) in list.enumerated() { visit(item, "\(path)[\((item as? [String: Any])?["name"] as? String ?? String(index))]") }
                } else if list.count <= 4 {
                    found.append(Metric(.engine, path, list.isEmpty ? "none" : list.map { "\($0)" }.joined(separator: ", ")))
                } else {
                    found.append(Metric(.engine, path, "\(list.count) values"))
                }
            case let number as NSNumber where CFGetTypeID(number) == CFBooleanGetTypeID():
                found.append(Metric(.engine, path, number.boolValue ? "yes" : "no"))
            case let number as NSNumber:
                let value = number.doubleValue
                found.append(Metric(.engine, path, path.hasSuffix("bytes") ? LiveFormat.memory(value)
                    : value.formatted(.number.precision(.fractionLength(0...3)))))
            case is NSNull: found.append(Metric(.engine, path, "–"))
            default: found.append(Metric(.engine, path, "\(value)"))
            }
        }
        visit(status, "")
        return found
    }
}

/// What the Live screen shows: the engine's status and the Mac's counters, asked once a second while
/// the screen shows, and their history for a quarter of an hour. Nothing is asked otherwise, so
/// that the screen costs nothing once left. Every panel reads the one instant `shown`: now, or the
/// one the cursor is at.
@MainActor @Observable
final class LiveStore {
    /// One reading. A speed is the tokens over the time the engine worked on them, not over the
    /// time that passed, so that a pause between two answers is no slow answer; nil while it did none.
    struct Sample: Codable, Equatable {
        var at = Date.now
        /// Whether an engine was asked: with no `status`, it did not answer.
        var asked = false
        var writing: Double?, writingSmooth: Double?, reading: Double?, readingSmooth: Double?
        var acceptance: Double?
        var ssdRead: Double?, ssdWritten: Double?
        var machine = Machine()
        /// Without its cycles, which the store keeps on their own.
        var status: LiveStatus?
        var setup = LiveSetup()

        var silent: Bool { asked && status == nil }
    }

    private struct Counts { var at: Date, tokens = 0.0, ms = 0.0, read = 0.0, readMs = 0.0, drafted = 0.0, accepted = 0.0, diskRead = 0.0, diskWritten = 0.0 }

    static let every: Duration = .seconds(1)
    static let kept = 900
    /// A quarter of an hour of them, at some 45 a second.
    static let keptCycles = 42_000
    static let keptEvents = 1000
    static let smoothing: TimeInterval = 10

    private(set) var samples: [Sample] = []
    private(set) var cycles: [Cycle] = []
    private(set) var events: [LiveEvent] = []
    /// The cycles the engine no longer held as it was asked: more of them came than it keeps.
    private(set) var lost = 0
    /// Whether the last question had no answer, and when the last answer came.
    private(set) var silent = false
    private(set) var heard: Date?
    /// Whether the screen lists every figure, which are read only then.
    var everything = false
    private(set) var metrics: [Metric] = []
    private var counts: [Counts] = []
    private var instance: String?
    private let sensors = Sensors()

    /// A saved history looked at in place of this one, and its file's name.
    private(set) var opened: LiveStore?
    private(set) var file: String?

    /// How far back the graphs reach, in seconds.
    var reach: TimeInterval = 300
    /// Where the graphs end while they stand still; nil as they follow. What comes is kept meanwhile.
    private(set) var frozen: Date?
    /// The instant every panel shows: the one under the pointer, else the one clicked.
    var hover: Date?
    private(set) var cursor: Date?
    private(set) var picked: Int?
    var filter = CycleFilter.all
    /// The interval kept to compare another with.
    private(set) var reference: LiveRun?

    var latest: Sample? { samples.last }
    var status: LiveStatus? { latest?.status }
    var paused: Bool { frozen != nil }
    var end: Date { frozen ?? latest?.at ?? .now }
    var start: Date { end.addingTimeInterval(-reach) }
    var instant: Date? { hover ?? cursor }

    /// The reading every panel shows; nil where there is none at the cursor.
    var shown: Sample? {
        if hover == nil, let pickedCycle { return reading(over: pickedCycle.ended) }
        return instant.map(sample(at:)) ?? (paused ? sample(at: end) : latest)
    }

    /// The reading whose second `date` is in, which came after it; else the one closest.
    func reading(over date: Date) -> Sample? {
        let next = Self.first(samples) { $0.at >= date }
        return next < samples.endIndex && samples[next].at.timeIntervalSince(date) <= 2.5 ? samples[next] : sample(at: date)
    }

    /// The reading closest before `date`, or just after it; none where the last is over two seconds old.
    func sample(at date: Date) -> Sample? {
        let next = Self.first(samples) { $0.at > date.addingTimeInterval(0.5) }
        guard next > 0, date.timeIntervalSince(samples[next - 1].at) <= 2.5 else { return nil }
        return samples[next - 1]
    }

    /// The readings and cycles between the graphs' two ends.
    var visible: ArraySlice<Sample> { samples[Self.first(samples) { $0.at > start }..<Self.first(samples) { $0.at > end }] }
    var visibleCycles: ArraySlice<Cycle> { cycles(from: start, to: end) }
    func cycles(from: Date, to: Date) -> ArraySlice<Cycle> {
        // In order of their ends, as they are of their numbers.
        let first = Self.first(cycles) { $0.ended > from }
        return cycles[first..<max(first, Self.first(cycles) { $0.ended > to })]
    }
    var visibleEvents: [LiveEvent] { events.filter { $0.at > start && $0.at <= end } }
    var pickedCycle: Cycle? {
        guard let picked else { return nil }
        let place = Self.first(cycles) { $0.id >= picked }
        return place < cycles.count && cycles[place].id == picked ? cycles[place] : nil
    }

    /// The first place in `list`, sorted, from which `after` holds.
    private static func first<Item>(_ list: [Item], where after: (Item) -> Bool) -> Int {
        var low = 0, high = list.count
        while low < high {
            let middle = (low + high) / 2
            if after(list[middle]) { high = middle } else { low = middle + 1 }
        }
        return low
    }

    // MARK: The cursor

    func togglePause() { if paused { goLive() } else { freeze() } }
    private func freeze() { if frozen == nil { frozen = latest?.at } }

    /// Follows what happens again.
    func goLive() { (frozen, cursor, hover, picked) = (nil, nil, nil, nil) }

    /// Stops the graphs with every panel at `date`.
    func select(_ date: Date) {
        freeze()
        cursor = date
        picked = nil
    }

    func pick(_ cycle: Cycle) {
        freeze()
        cursor = cycle.ended
        picked = cycle.id
    }

    /// The cycle after or before the one picked, of those the filter leaves.
    func step(_ by: Int) {
        let list = filter.pick(visibleCycles)
        guard !list.isEmpty else { return }
        guard let picked else { return pick(list.last!) }
        let place = Self.first(list) { $0.id >= picked }
        let next = by < 0 ? place - 1 : place < list.count && list[place].id == picked ? place + 1 : place
        if list.indices.contains(next) { pick(list[next]) }
    }

    // MARK: Comparing

    var run: LiveRun? { LiveRun(visible, cycles: visibleCycles) }
    func keepReference() { reference = run }
    func dropReference() { reference = nil }

    // MARK: Reading

    /// Asks `request`, the status of the server that runs, or the Mac's counters alone where none
    /// does, until cancelled. `setup` is what the engine runs with.
    func follow(_ request: URLRequest?, setup: @MainActor () -> LiveSetup = { LiveSetup() }) async {
        // What the counters did while the screen was away is no rate of now.
        counts = []
        while !Task.isCancelled {
            let began = ContinuousClock.now
            let all = everything
            async let machine = sensors.read()
            var status: (LiveStatus?, [Metric]) = (nil, [])
            if let request { status = await Self.ask(request, everything: all) }
            let read = await machine
            let others = all ? await sensors.everything(read) : []
            if Task.isCancelled { return }
            take(status.0, machine: read, asked: request != nil, setup: setup())
            if all { metrics = status.1 + others }
            try? await Task.sleep(until: began + Self.every)
        }
    }

    private nonisolated static func ask(_ request: URLRequest, everything: Bool) async -> (LiveStatus?, [Metric]) {
        var request = request
        request.timeoutInterval = 2
        guard let (data, response) = try? await URLSession.shared.data(for: request),
              (response as? HTTPURLResponse)?.statusCode == 200 else { return (nil, []) }
        return (try? JSONDecoder().decode(LiveStatus.self, from: data), everything ? Metric.fields(of: data) : [])
    }

    /// Takes one reading.
    func take(_ status: LiveStatus?, machine: Machine, asked: Bool = true, setup: LiveSetup = LiveSetup(), at now: Date = .now) {
        var sample = Sample(at: now, asked: asked, machine: machine, setup: setup)
        if asked, status == nil, !silent { note(.silent, at: now) }
        if status != nil, silent { note(.back, at: now) }
        silent = asked && status == nil
        if var status {
            heard = now
            let metrics = status.metrics
            let count = Counts(at: now, tokens: metrics?.decode_output_tokens ?? 0, ms: metrics?.decode_cycle_ms ?? 0,
                               read: metrics?.prefill_input_tokens ?? 0, readMs: metrics?.prefill_wall_ms ?? 0,
                               drafted: metrics?.drafted_tokens ?? 0, accepted: metrics?.accepted_draft_tokens ?? 0,
                               diskRead: status.disk?.read_bytes ?? 0, diskWritten: status.disk?.written_bytes ?? 0)
            // Another engine counts from zero again, in another server or in the same one.
            let last = counts.last ?? samples.last(where: { $0.status != nil }).map { sample in
                Counts(at: sample.at, tokens: sample.status?.metrics?.decode_output_tokens ?? 0, read: sample.status?.metrics?.prefill_input_tokens ?? 0)
            }
            if status.instance?.id != instance || last.map({ count.tokens < $0.tokens || count.read < $0.read }) == true {
                instance = status.instance?.id
                counts = []
                cycleBase = cycles.last?.id ?? 0
                // The first engine seen may have run for long.
                if !samples.isEmpty { note(.session, setup.mtp.isEmpty ? setup.model : "\(setup.model) · MTP \(setup.mtp)", at: now) }
            }
            let speed = { (tokens: Double, ms: Double) -> Double? in tokens > 0 && ms > 0 ? tokens / ms * 1000 : nil }
            if let last = counts.last {
                sample.writing = speed(count.tokens - last.tokens, count.ms - last.ms)
                sample.reading = speed(count.read - last.read, count.readMs - last.readMs)
                let elapsed = now.timeIntervalSince(last.at)
                if elapsed > 0 {
                    sample.ssdRead = max(0, count.diskRead - last.diskRead) / elapsed
                    sample.ssdWritten = max(0, count.diskWritten - last.diskWritten) / elapsed
                }
            }
            let phase = Self.phase(status), read = counts.last.map { count.read - $0.read } ?? 0
            // A short prompt is read between two questions.
            if read > 0, phase != .reading { note(.reading, "\(Format.whole(read)) tokens", at: now) }
            if events.last(where: { ![.session, .silent, .back, .visionIn, .visionOut].contains($0.kind) })?.kind != phase || events.last?.kind == .session { note(phase, at: now) }
            let following = counts.last != nil
            if following, let images = status.images, let held = images.weights_bytes,
               let before = samples.last(where: { $0.status != nil })?.status?.images, let had = before.weights_bytes {
                if (images.weights_loads ?? 0) > (before.weights_loads ?? 0) {
                    note(.visionIn, images.last_weights_load_ms.map { "\(LiveFormat.memory(held)) in \(Int($0)) ms" } ?? "", at: now)
                } else if had > 0, held == 0 { note(.visionOut, at: now) }
            }
            counts.append(count)
            // The last reading at least `smoothing` old is where the smoothed figures start.
            while counts.count > 2, now.timeIntervalSince(counts[1].at) >= Self.smoothing { counts.removeFirst() }
            if let first = counts.first, counts.count > 1 {
                sample.writingSmooth = speed(count.tokens - first.tokens, count.ms - first.ms)
                sample.readingSmooth = speed(count.read - first.read, count.readMs - first.readMs)
                let drafted = count.drafted - first.drafted
                if drafted > 0 { sample.acceptance = (count.accepted - first.accepted) / drafted }
            }
            append(status.cycles, at: now, following: following)
            status.cycles = nil
            sample.status = status
        }
        samples.append(sample)
        if samples.count > Self.kept { samples.removeFirst(samples.count - Self.kept) }
    }

    private func note(_ kind: LiveEvent.Kind, _ note: String = "", at now: Date) {
        events.append(LiveEvent(at: now, kind: kind, note: note))
        if events.count > Self.keptEvents { events.removeFirst(events.count - Self.keptEvents) }
    }

    private static func phase(_ status: LiveStatus) -> LiveEvent.Kind {
        if status.weights?.released == true { return .asleep }
        let phases = (status.active_requests ?? []).map { $0.phase ?? "" }
        if phases.contains("decode") || phases.contains("waiting_mask") { return .writing }
        if phases.contains("prefill") { return .reading }
        return phases.isEmpty && (status.admission?.waiting ?? 0) == 0 ? .idle : .waiting
    }

    /// What the numbers of the engine that runs start after: they go on from the last engine's.
    private var cycleBase = 0

    /// Takes the cycles not seen yet of those the engine keeps, by their number.
    private func append(_ log: LiveStatus.Cycles?, at now: Date, following: Bool) {
        guard let log else { return }
        let first = cycleBase + log.total - log.recent.count + 1, seen = cycles.last?.id ?? 0
        if following, seen > cycleBase, first > seen + 1 { lost += first - seen - 1 }
        for (index, cycle) in log.recent.enumerated() where cycle.count >= 5 && first + index > max(seen, cycleBase) {
            var new = Cycle(id: first + index, wall: cycle[0], gpu: cycle[1], rows: Int(cycle[2]), kept: Int(cycle[3]), lanes: Int(cycle[4]), ended: now)
            if cycle.count >= 7 { (new.proposed, new.ended) = (Int(cycle[5]), Date(timeIntervalSince1970: cycle[6] / 1000)) }
            if let trees = log.trees, trees.indices.contains(index) { new.tree = Guess.tree(trees[index]) }
            cycles.append(new)
        }
        // Some at a time, as each removal moves the rest.
        if cycles.count > Self.keptCycles + 2000 { cycles.removeFirst(cycles.count - Self.keptCycles) }
    }

    // MARK: Saving

    /// The history as a table: figures alone, no text of any request, no key and no path.
    func table() -> String {
        let number = { (value: Double?) in value.map { String(format: "%.3f", $0) } ?? "" }
        let setup = latest?.setup ?? LiveSetup()
        var lines = ["# Plouf Live, one line a second. Speeds in tokens a second of the engine's work, shares from 0 to 1, temperatures in °C, power in W, traffic in bytes a second. Empty: not measured."]
        lines.append("# " + setup.fields.map { "\($0.name): \($0.value)" }.joined(separator: "; ").replacing(",", with: " "))
        lines.append("""
            time,answered,writing_tok_s,writing_10s_tok_s,reading_tok_s,reading_10s_tok_s,draft_acceptance,gpu_load,cpu_load,\
            gpu_c,cpu_c,ssd_c,gpu_w,cpu_w,system_w,gpu_mem_read_b_s,gpu_mem_write_b_s,cpu_mem_read_b_s,cpu_mem_write_b_s,\
            ssd_read_b_s,ssd_write_b_s,internet_down_b_s,internet_up_b_s,local_down_b_s,local_up_b_s
            """)
        for sample in samples {
            let m = sample.machine
            let values: [Double?] = [sample.writing, sample.writingSmooth, sample.reading, sample.readingSmooth, sample.acceptance, m.gpuLoad, m.cpuLoad,
                                     m.gpuTemperature, m.cpuTemperature, m.ssdTemperature, m.gpuPower, m.cpuPower, m.systemPower]
            let traffic: [Machine.Flow?] = [m.gpuTraffic, m.cpuTraffic, m.ssdTraffic, m.internet, m.local]
            let flows: [Double?] = traffic.flatMap { (flow: Machine.Flow?) -> [Double?] in [flow?.read, flow?.write] }
            let figures: [String] = (values + flows).map(number)
            lines.append(([sample.at.ISO8601Format(), sample.status == nil ? "0" : "1"] + figures).joined(separator: ","))
        }
        lines.append("")
        lines.append("cycle,ended,wall_ms,gpu_ms,guesses_proposed,rows_verified,tokens_kept,requests")
        let exact = Date.ISO8601FormatStyle(includingFractionalSeconds: true)
        for cycle in cycles {
            let values: [String] = [String(cycle.id), cycle.ended.formatted(exact), String(cycle.wall), String(cycle.gpu),
                                    cycle.proposed.map { String($0) } ?? "", String(cycle.rows), String(cycle.kept), String(cycle.lanes)]
            lines.append(values.joined(separator: ","))
        }
        return lines.joined(separator: "\n") + "\n"
    }

    /// The history as a file this screen opens again.
    func trace() throws -> Data {
        var samples = samples
        // It names a place on this Mac.
        for index in samples.indices { samples[index].status?.disk?.off_reason = nil }
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .millisecondsSince1970
        encoder.outputFormatting = .sortedKeys
        return try encoder.encode(LiveTrace(samples: samples, cycles: cycles, events: events, lost: lost))
    }

    /// Shows the history of `data`, a trace's, in place of this one.
    func open(_ data: Data, name: String) throws {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .millisecondsSince1970
        let trace = try decoder.decode(LiveTrace.self, from: data)
        guard trace.format == LiveTrace().format, trace.version <= LiveTrace().version else { throw LiveTrace.Unknown() }
        let store = LiveStore()
        (store.samples, store.cycles, store.events, store.lost, store.file) = (trace.samples, trace.cycles, trace.events, trace.lost, name)
        store.reference = reference
        store.heard = trace.samples.last { $0.status != nil }?.at
        store.frozen = trace.samples.last?.at
        opened = store
    }

    func closeFile() { opened = nil }

    func save(_ type: UTType) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [type]
        panel.nameFieldStringValue = "Plouf Live \(end.formatted(.iso8601.year().month().day())).\(type.preferredFilenameExtension ?? "")"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try (type == .json ? trace() : Data(table().utf8)).write(to: url) } catch { NSAlert(error: error).runModal() }
    }

    func openFile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try open(Data(contentsOf: url), name: url.lastPathComponent) } catch { NSAlert(error: error).runModal() }
    }
}

/// A history saved, of version 1.
struct LiveTrace: Codable {
    struct Unknown: LocalizedError { var errorDescription: String? { "This is no Plouf Live file, or a newer Plouf made it." } }
    var format = "plouf-live", version = 1
    var samples: [LiveStore.Sample] = [], cycles: [Cycle] = [], events: [LiveEvent] = []
    var lost = 0
}

/// What an interval of the history comes to, each figure over what it is of.
struct LiveRun: Equatable {
    var from: Date, to: Date
    var setup: LiveSetup
    /// Seconds the engine worked at writing and at reading, and the tokens it made of them.
    var written = 0.0, writingMs = 0.0, read = 0.0, readingMs = 0.0, drafted = 0.0, accepted = 0.0
    var cycles = 0, cycleMs = 0.0, gpuMs = 0.0, kept = 0
    var gpuPower: Double?

    var writing: Double? { written > 0 && writingMs > 0 ? written / writingMs * 1000 : nil }
    var reading: Double? { read > 0 && readingMs > 0 ? read / readingMs * 1000 : nil }
    var acceptance: Double? { drafted > 0 ? accepted / drafted : nil }
    var cycle: Double? { cycles > 0 ? cycleMs / Double(cycles) : nil }
    var keptEach: Double? { cycles > 0 ? Double(kept) / Double(cycles) : nil }
    var prompt: Double? { read > 0 ? read : nil }

    init?(_ samples: ArraySlice<LiveStore.Sample>, cycles list: ArraySlice<Cycle>) {
        guard let first = samples.first, let last = samples.last(where: { $0.status != nil }) else { return nil }
        (from, to, setup) = (first.at, last.at, last.setup)
        var before: LiveStatus.Metrics?
        for metrics in samples.compactMap({ $0.status?.metrics }) {
            // Another engine's counts start again: what lies between the two is no one's.
            if let before, let tokens = metrics.decode_output_tokens, tokens >= before.decode_output_tokens ?? 0,
               metrics.prefill_input_tokens ?? 0 >= before.prefill_input_tokens ?? 0 {
                let grown = { (field: KeyPath<LiveStatus.Metrics, Double?>) in (metrics[keyPath: field] ?? 0) - (before[keyPath: field] ?? 0) }
                written += grown(\.decode_output_tokens); writingMs += grown(\.decode_cycle_ms)
                read += grown(\.prefill_input_tokens); readingMs += grown(\.prefill_wall_ms)
                drafted += grown(\.drafted_tokens); accepted += grown(\.accepted_draft_tokens)
            }
            before = metrics
        }
        cycles = list.count
        for cycle in list { cycleMs += cycle.wall; gpuMs += cycle.gpu; kept += cycle.kept }
        let powers = samples.filter { $0.writing != nil }.compactMap(\.machine.gpuPower)
        gpuPower = powers.isEmpty ? nil : powers.reduce(0, +) / Double(powers.count)
    }
}
