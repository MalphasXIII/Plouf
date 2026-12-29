import SwiftUI

/// The Live screen: what the engine and the Mac do now, or did at the instant the cursor is at, in
/// panels. Every figure is measured; one this Mac or this engine doesn't give shows a dash.
struct LiveView: View {
    @Environment(AppState.self) private var state

    var body: some View {
        AppKitScroll {
            LivePanels(live: state.live.opened ?? state.live).environment(state).ploufLook()
        }
        .background(Theme.ground)
        .toolbarLine()
        .followsLive()
    }
}

extension View {
    /// Asks what Live shows, once a second, while this view shows.
    func followsLive() -> some View { modifier(FollowsLive()) }
}

private struct FollowsLive: ViewModifier {
    @Environment(AppState.self) private var state

    func body(content: Content) -> some View {
        let server = state.server, ready = server.phase == .ready
        content
            .task(id: ready ? server.settings.port : 0) {
                await state.live.follow(ready ? server.settings.request("status") : nil) { state.liveSetup }
            }
            // The engine's options, which the banner names; they may change as it starts again.
            .task(id: ready ? "\(server.settings.port) \(state.live.events.count { $0.kind == .session })" : "") {
                if ready { await state.engine.load(server.settings) }
            }
    }
}

extension AppState {
    /// What the engine that runs runs with, as Live names it: no path, and no key.
    var liveSetup: LiveSetup {
        guard server.phase == .ready, let model = server.model else { return LiveSetup() }
        var setup = LiveSetup(model: displayName(of: model), build: AppState.version, requests: server.settings["--max-concurrent-requests"] ?? "4")
        setup.adapter = server.settings.lora.map { URL(filePath: $0).lastPathComponent } ?? server.settings["--loop-adapter"].map { _ in "Loop" } ?? ""
        for option in engine.options {
            let label = option.choices.first { $0.value == option.value }?.label ?? option.value
            if option.name == "mtp_layer" { setup.mtp = label } else if option.value != "0", !option.value.isEmpty { setup.options[option.label] = label }
        }
        return setup
    }

    static let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.6.2"
}

/// The parts of the Live screen.
private enum LiveTab: String, CaseIterable { case overview = "Overview", requests = "Requests", cycles = "Cycles", memory = "Memory and caches", all = "All metrics" }

struct LivePanels: View {
    let live: LiveStore
    @State private var width: CGFloat = 1000
    @AppStorage("liveTab") private var kept = LiveTab.overview.rawValue
    @AppStorage(Preference.compact) private var compact = false
    @FocusState private var focused: Bool

    private var tab: LiveTab { LiveTab(rawValue: kept) ?? .overview }

    var body: some View {
        let wide = width >= 1180
        VStack(alignment: .leading, spacing: 10) {
            LiveBanner(live: live)
            header
            if live.reference != nil { ComparePanel(live: live) }
            switch tab {
            case .overview:
                if wide {
                    row { SpeedPanel(live: live); CyclePanel(live: live) { kept = LiveTab.cycles.rawValue } }
                    row { MemoryPanel(live: live); TrafficPanel(live: live); MachinePanel(live: live) }
                    row { PromptPanel(live: live); CachePanel(live: live); DraftPanel(live: live) }
                } else {
                    row { SpeedPanel(live: live) }
                    row { CyclePanel(live: live) { kept = LiveTab.cycles.rawValue }; DraftPanel(live: live) }
                    row { MemoryPanel(live: live); TrafficPanel(live: live) }
                    row { PromptPanel(live: live); CachePanel(live: live) }
                    row { MachinePanel(live: live) }
                }
            case .requests: RequestsPanel(live: live)
            case .cycles: CyclesTab(live: live, wide: wide)
            case .memory:
                row { MemoryPanel(live: live); MemoryHistory(live: live) }
                row { CachePanel(live: live); PromptPanel(live: live) }
            case .all: AllMetrics(live: live)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .padding(16)
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
        .environment(\.compactLive, compact)
        .onChange(of: tab, initial: true) { live.everything = tab == .all }
        .onDisappear { live.everything = false; live.hover = nil }
        // The graphs' keys, once one is clicked or tabbed to.
        .focusable(interactions: .edit)
        .focusEffectDisabled()
        .focused($focused)
        .onKeyPress(.space) { live.togglePause(); return .handled }
        .onKeyPress(.leftArrow) { live.step(-1); return .handled }
        .onKeyPress(.rightArrow) { live.step(1); return .handled }
        .onKeyPress(.return) {
            guard live.picked != nil else { return .ignored }
            kept = LiveTab.cycles.rawValue
            return .handled
        }
        .onKeyPress(.escape) { live.goLive(); return .handled }
        .onChange(of: live.cursor) { if live.cursor != nil { focused = true } }
        .onAppear { focused = true }
    }

    /// Panels side by side, each as tall as the tallest.
    private func row<Content: View>(@ViewBuilder _ panels: () -> Content) -> some View {
        HStack(alignment: .top, spacing: 12, content: panels).fixedSize(horizontal: false, vertical: true)
    }

    private var header: some View {
        // One line where there is room, two in a narrow window.
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) { tabs; Spacer(); actions }
            VStack(alignment: .leading, spacing: 8) { tabs; HStack(spacing: 12) { actions; Spacer() } }
        }
        .buttonStyle(.hover)
        .font(.callout)
        .fixedSize(horizontal: false, vertical: true)
    }

    private var tabs: some View {
        Segments(selected: tab, pick: { kept = $0.rawValue }, segments: LiveTab.allCases.map { .init(title: $0.rawValue, value: $0) })
    }

    @ViewBuilder private var actions: some View {
        Segments(selected: live.reach, pick: { live.reach = $0 }, segments: [60, 300, 900].map { .init(title: "\(Int($0) / 60) min", value: $0) })
        if live.paused {
            Button("Back to Live") { live.goLive() }.foregroundStyle(.tint).help("Follow what happens again (Esc)")
        } else {
            Button("Pause") { live.togglePause() }.help("Hold the graphs still; what comes is still kept (Space)")
        }
        Menu("More") {
            Button("Compare With This Interval") { live.keepReference() }.disabled(live.run == nil)
            Divider()
            Button("Save as Table…") { live.save(.commaSeparatedText) }.disabled(live.samples.isEmpty)
            Button("Save to Open Here Again…") { live.save(.json) }.disabled(live.samples.isEmpty)
            Button("Open Saved…") { live.openFile() }
            Divider()
            Toggle("Compact", isOn: $compact)
        }
        .menuStyle(.borderlessButton).fixedSize()
        .help("Compare, save and open. A file saved holds no text, key or path.")
    }
}

extension EnvironmentValues {
    @Entry var compactLive = false
}

/// What runs and what it does, at the instant the panels show, and how old that is.
private struct LiveBanner: View {
    @Environment(AppState.self) private var state
    let live: LiveStore

    var body: some View {
        // A cycle may be of before the first reading: the engine is the one read since.
        let sample = live.shown, setup = (sample ?? live.samples.first)?.setup ?? LiveSetup()
        let requests = sample?.status?.active_requests ?? []
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 10) {
                Circle().fill(sample?.status != nil ? Theme.fill : Theme.silver).frame(width: 9, height: 9).accessibilityHidden(true)
                Text(setup.model.isEmpty ? "No model running: this Mac alone" : setup.model).font(.headline)
                if !setup.model.isEmpty {
                    tag("DFlash2")
                    if !setup.mtp.isEmpty { tag("MTP \(setup.mtp)") }
                    if !setup.adapter.isEmpty { tag("LoRA \(setup.adapter)") }
                    Text(phase(sample) + (requests.count > 1 ? " · \(requests.count) requests" : "")).foregroundStyle(.secondary)
                }
                Spacer(minLength: 8)
                freshness
            }
            .lineLimit(1)
            if let file = live.file {
                HStack(spacing: 8) {
                    Text("Looking at \(file), saved earlier. Nothing here is of now.").foregroundStyle(.secondary)
                    Button("Close File") { state.live.closeFile() }.buttonStyle(.hover).foregroundStyle(.tint)
                }
            }
        }
        .font(.callout)
        .padding(.horizontal, 12).padding(.vertical, 9)
        .overlay { RoundedRectangle(cornerRadius: 7).strokeBorder(Theme.line) }
    }

    /// The instant shown, or how long ago the engine last answered.
    @ViewBuilder private var freshness: some View {
        if let instant = live.instant ?? live.frozen {
            Text(live.shown == nil ? "No reading at \(LiveFormat.time(instant))" : "At \(LiveFormat.time(instant))")
                .monospacedDigit().foregroundStyle(Theme.gold)
        } else if live.silent {
            HStack(spacing: 8) {
                TimelineView(.periodic(from: .now, by: 1)) { context in
                    Text(live.heard.map { "No answer for \(Int(max(0, context.date.timeIntervalSince($0)))) s" } ?? "The engine does not answer")
                        .monospacedDigit()
                }
                Button("Show Log") { state.showLog(.server) }.buttonStyle(.hover).foregroundStyle(.tint)
            }
        } else {
            Text("Live · one reading a second").foregroundStyle(.secondary)
        }
    }

    private func tag(_ text: String) -> some View {
        Text(text).font(.subheadline).foregroundStyle(.secondary)
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(Theme.empty, in: .rect(cornerRadius: 4))
    }

    private func phase(_ sample: LiveStore.Sample?) -> String {
        guard let sample else { return "" }
        guard let status = sample.status else { return "No answer" }
        if status.weights?.released == true { return "Asleep" }
        let phases = (status.active_requests ?? []).compactMap(\.phase)
        return phases.contains("decode") ? "Writing" : phases.contains("prefill") ? "Reading a prompt" : phases.isEmpty ? "Idle" : "Waiting"
    }
}

/// A graph over the interval every graph shows, its cursor at the instant they all show: a move of
/// the pointer looks at an instant, a click holds it. Each column is the mean of the readings in it.
private struct TimeGraph: View {
    let live: LiveStore
    var height: CGFloat = 92
    var pitch: CGFloat = 4
    var ceiling: Double?
    /// How the top of the graph reads; no scale is written where nil.
    var format: ((Double) -> String)?
    /// Whether the graph is of the engine's, which may not answer.
    var engine = false
    let value: (LiveStore.Sample) -> Double?
    @State private var width: CGFloat = 0

    var body: some View {
        let count = max(1, Int(width / pitch)), samples = live.visible
        let columns = Self.columns(samples, from: live.start, to: live.end, count: count, value: value)
        let top = ceiling ?? max(columns.compactMap { $0 }.max() ?? 0, 0.001)
        DotGraph(values: columns, ceiling: top, pitch: pitch)
            .frame(height: height)
            .overlay(alignment: .topLeading) {
                if let format, columns.contains(where: { $0 != nil }) {
                    Text(format(top)).font(.caption2).monospacedDigit().foregroundStyle(.secondary)
                        .padding(.horizontal, 3).background(Theme.ground.opacity(0.85))
                }
            }
            .overlay(alignment: .topLeading) { marks }
            .contentShape(.rect)
            .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
            .onContinuousHover { phase in
                if case .active(let point) = phase { live.hover = date(at: point.x) } else { live.hover = nil }
            }
            .gesture(SpatialTapGesture().onEnded { live.select(date(at: $0.location.x)) })
            .accessibilityHidden(true)
    }

    private func date(at x: CGFloat) -> Date { live.start.addingTimeInterval(live.reach * Double(min(1, max(0, x / max(width, 1))))) }
    private func place(_ date: Date) -> CGFloat { width * date.timeIntervalSince(live.start) / live.reach }

    /// Where another engine started, where the engine was silent, and the cursor.
    private var marks: some View {
        ZStack(alignment: .topLeading) {
            if engine {
                ForEach(live.visibleEvents.filter { $0.kind == .session || $0.kind == .silent }) { event in
                    Rectangle().fill(event.kind == .session ? Color.primary.opacity(0.5) : .red.opacity(0.6)).frame(width: 1, height: height)
                        .offset(x: place(event.at))
                }
            }
            if let instant = live.instant {
                Rectangle().fill(Color.primary).frame(width: 1, height: height).offset(x: min(width - 1, max(0, place(instant))))
            }
        }
        .allowsHitTesting(false)
    }

    /// The mean of the readings in each of `count` equal parts of the interval; one between two
    /// readings takes the last, and one where there was nothing to measure none.
    static func columns(_ samples: ArraySlice<LiveStore.Sample>, from: Date, to: Date, count: Int, value: (LiveStore.Sample) -> Double?) -> [Double?] {
        let length = to.timeIntervalSince(from) / Double(count)
        guard length > 0 else { return [] }
        var columns: [Double?] = [], next = samples.startIndex, last: (at: Date, value: Double?)?
        for column in 0..<count {
            let end = from.addingTimeInterval(Double(column + 1) * length)
            var sum = 0.0, number = 0, read = false
            while next < samples.endIndex, samples[next].at <= end || column == count - 1 {
                let found = value(samples[next])
                if let found { sum += found; number += 1 }
                last = (samples[next].at, found)
                read = true
                next += 1
            }
            if read { columns.append(number > 0 ? sum / Double(number) : nil) }
            else if let last, end.timeIntervalSince(last.at) <= 1.5 { columns.append(last.value) }
            else { columns.append(nil) }
        }
        return columns
    }
}

/// What happened over the interval: the engine's phases as bands, and the times at its two ends.
private struct EventLine: View {
    let live: LiveStore
    @State private var width: CGFloat = 0

    var body: some View {
        let events = live.events, start = live.start, end = live.end
        // The phase that was on as the interval starts goes on into it.
        let phases = events.filter { ![.session, .back, .visionIn, .visionOut].contains($0.kind) && $0.at <= end }
        let first = phases.lastIndex { $0.at <= start } ?? 0
        let shown = phases.isEmpty ? [] : Array(phases[first...])
        VStack(alignment: .leading, spacing: 3) {
            Raster(key: shown.map(\.id) + ["\(start.timeIntervalSince1970) \(live.reach)"]) { context, size in
                context.fill(CGRect(origin: .zero, size: size), Theme.empty, corner: 2)
                for (index, event) in shown.enumerated() {
                    let x = { (date: Date) in size.width * min(1, max(0, date.timeIntervalSince(start) / live.reach)) }
                    let from = x(event.at), to = x(index + 1 < shown.count ? shown[index + 1].at : end)
                    if let color = Self.color(event.kind) { context.fill(CGRect(x: from, y: 0, width: max(1.5, to - from), height: size.height), color) }
                }
            }
            .frame(height: 7)
            HStack(spacing: 12) {
                Text(LiveFormat.time(start))
                Spacer(minLength: 0)
                key(.writing, "writing"); key(.reading, "reading"); key(.waiting, "waiting"); key(.silent, "no answer")
                Spacer(minLength: 0)
                Text(live.paused ? LiveFormat.time(end) : "now")
            }
            .font(.caption).monospacedDigit().foregroundStyle(.secondary).lineLimit(1)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("What happened")
        .accessibilityValue(live.visibleEvents.suffix(5).map { "\($0.kind.rawValue) at \(LiveFormat.time($0.at))" }.joined(separator: ", "))
    }

    private static func color(_ kind: LiveEvent.Kind) -> Color? {
        switch kind {
        case .writing: Theme.fill
        case .reading: Theme.gray
        case .waiting: Theme.silver
        case .silent: .red
        default: nil
        }
    }

    private func key(_ kind: LiveEvent.Kind, _ name: String) -> some View {
        HStack(spacing: 4) { RoundedRectangle(cornerRadius: 1.5).fill(Self.color(kind) ?? Theme.empty).frame(width: 7, height: 7); Text(name) }
    }
}

/// How figures of the Live screen read.
enum LiveFormat {
    static let none = "–"
    static func speed(_ value: Double?) -> String { value.map { $0.formatted(.number.precision(.fractionLength($0 < 1000 ? 1 : 0))) } ?? none }
    static func percent(_ value: Double?) -> String { value.map { $0.formatted(.percent.precision(.fractionLength($0 < 0.1 && $0 > 0 ? 1 : 0))) } ?? none }
    /// Binary units, as Apple counts a Mac's memory.
    static func memory(_ bytes: Double) -> String {
        let gigabytes = bytes / Double(1 << 30)
        return gigabytes >= 1 ? "\(gigabytes.formatted(.number.precision(.fractionLength(1)))) GB" : "\(Format.whole(bytes / Double(1 << 20))) MB"
    }
    static func rate(_ bytes: Double?) -> String { bytes.map { $0 < 1000 ? "0 KB/s" : $0.formatted(.number.scale($0 >= 1e9 ? 1e-9 : $0 >= 1e6 ? 1e-6 : 1e-3).precision(.fractionLength($0 >= 1e8 && $0 < 1e9 || $0 < 1e6 ? 0 : 1))) + ($0 >= 1e9 ? " GB/s" : $0 >= 1e6 ? " MB/s" : " KB/s") } ?? none }
    static func degrees(_ value: Double?) -> String { value.map { "\(Format.whole($0))°C" } ?? none }
    static func watts(_ value: Double?) -> String { value.map { "\($0.formatted(.number.precision(.fractionLength(1)))) W" } ?? none }
    static func ms(_ value: Double?) -> String { value.map { "\($0.formatted(.number.precision(.fractionLength($0 < 100 ? 1 : 0)))) ms" } ?? none }
    static func count(_ value: Double?) -> String { value.map { Format.count(Int($0)) } ?? none }
    static func two(_ value: Double?) -> String { value.map { $0.formatted(.number.precision(.fractionLength(2))) } ?? none }
    static func time(_ date: Date) -> String { date.formatted(.dateTime.hour().minute().second()) }
    static func whole(_ value: Double?) -> String { value.map(Format.whole) ?? none }
}

/// A figure with what it is beside it.
struct Reading: View {
    @Environment(\.compactLive) private var compact
    let name: String
    let value: String
    var strong = false
    var help = ""

    var body: some View {
        HStack(spacing: 6) {
            Text(name).foregroundStyle(.secondary)
            Spacer(minLength: 4)
            Text(value).fontDesign(.monospaced).fontWeight(strong ? .semibold : .regular).foregroundStyle(strong ? Theme.gold : .primary)
        }
        .font(compact ? .subheadline : .callout)
        .lineLimit(1)
        .help(help)
        .accessibilityElement(children: .combine)
    }
}

/// A figure, its name, and a line of squares as full as it is.
private struct Gauge: View {
    @Environment(\.compactLive) private var compact
    let name: String
    let value: String
    let fraction: Double?
    var help = ""

    var body: some View {
        VStack(alignment: .leading, spacing: compact ? 2 : 4) {
            Reading(name: name, value: value, help: help)
            SquareMeter(fraction: fraction, height: compact ? 6 : 8, label: name)
        }
    }
}

private struct SpeedPanel: View {
    let live: LiveStore

    var body: some View {
        let now = live.shown, metrics = now?.status?.metrics
        Panel(title: "Speed", detail: metrics?.decode_tokens_per_second.flatMap { $0 > 0 ? "average \(LiveFormat.speed($0)) tok/s" : nil }) {
            HStack(alignment: .top, spacing: 20) {
                speeds("Writing", now: now?.writing, smooth: now?.writingSmooth, value: \.writing)
                speeds("Reading", now: now?.reading, smooth: now?.readingSmooth, value: \.reading)
            }
            EventLine(live: live)
            HStack(spacing: 20) {
                Reading(name: "First token, median", value: LiveFormat.ms(metrics?.ttft_ms?.median), help: "Since the engine started")
                Reading(name: "Between tokens, median", value: LiveFormat.ms(metrics?.itl_ms?.median), help: "Since the engine started")
            }
        }
    }

    private func speeds(_ name: String, now: Double?, smooth: Double?, value: @escaping (LiveStore.Sample) -> Double?) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(name).font(.callout).foregroundStyle(.secondary)
                Spacer(minLength: 2)
                Text(LiveFormat.speed(now)).font(.system(size: 24, weight: .semibold, design: .monospaced)).foregroundStyle(Theme.gold)
                Text("tok/s").font(.subheadline).foregroundStyle(.secondary)
            }
            TimeGraph(live: live, format: LiveFormat.speed, engine: true, value: value)
            Reading(name: "Smoothed 10 s", value: "\(LiveFormat.speed(smooth)) tok/s")
        }
        .lineLimit(1)
        .help("Tokens over the time the engine worked on them: the last second, and the last ten.")
    }
}

/// Each pass of the engine's as a column, and what they come to.
private struct CyclePanel: View {
    let live: LiveStore
    let details: () -> Void

    var body: some View {
        let shown = live.instant.map { live.cycles(from: live.start, to: $0) } ?? live.visibleCycles
        let recent = Array(shown.suffix(100)), count = Double(max(recent.count, 1))
        let wall = recent.map(\.wall).reduce(0, +), gpu = recent.map(\.gpu).reduce(0, +)
        let kept = Double(recent.map(\.kept).reduce(0, +)), rows = Double(recent.map(\.rows).reduce(0, +))
        let has = !recent.isEmpty
        Panel(title: "Cycles", detail: live.lost > 0 ? "\(live.lost.formatted()) not recorded" : recent.last.map { "#\($0.id.formatted())" },
              help: "One cycle is one pass of the engine: it verifies the words guessed ahead and keeps the right ones.") {
            CycleGraph(live: live, cycles: Array(shown.suffix(400))).frame(height: 126)
            CycleKeys()
            HStack(alignment: .top, spacing: 20) {
                VStack(spacing: 4) {
                    Reading(name: "Last cycle", value: LiveFormat.ms(recent.last?.wall), strong: true)
                    Reading(name: "Mean of 100", value: LiveFormat.ms(has ? wall / count : nil))
                    Reading(name: "Slowest of 100", value: LiveFormat.ms(recent.map(\.wall).max()))
                }
                VStack(spacing: 4) {
                    Reading(name: "Tokens a cycle", value: LiveFormat.two(has ? kept / count : nil), strong: true)
                    Reading(name: "Rows a cycle", value: LiveFormat.two(has ? rows / count : nil))
                    Reading(name: "GPU's part", value: LiveFormat.percent(wall > 0 ? min(1, gpu / wall) : nil))
                }
            }
            if let cycle = live.pickedCycle {
                Divider()
                HStack {
                    Text("#\(cycle.id.formatted()): \(LiveFormat.ms(cycle.wall)), \(cycle.kept) kept").font(.callout).fontDesign(.monospaced)
                    Spacer()
                    Button("Open Cycle", action: details).buttonStyle(.hover).foregroundStyle(.tint).help("Return")
                }
            }
        }
    }
}

private struct CycleKeys: View {
    var body: some View {
        HStack(spacing: 14) {
            key(Theme.fill, "GPU"); key(Theme.silver, "outside the GPU"); key(Theme.fill, "token kept"); key(Theme.empty, "row refused")
        }
        .font(.subheadline).foregroundStyle(.secondary)
    }

    private func key(_ color: Color, _ name: String) -> some View {
        HStack(spacing: 5) { RoundedRectangle(cornerRadius: 1.5).fill(color).frame(width: 7, height: 7); Text(name) }.lineLimit(1)
    }
}

/// Cycles as columns: their time, the GPU's part in gold, over the rows they verified as squares,
/// the tokens they kept filled. A click picks one.
struct CycleGraph: View {
    let live: LiveStore
    let cycles: [Cycle]
    @State private var width: CGFloat = 0
    private static let pitch: CGFloat = 8

    private var shown: ArraySlice<Cycle> { cycles.suffix(max(1, Int(width / Self.pitch))) }

    var body: some View {
        let shown = Array(shown), picked = live.picked
        Raster(key: [shown.first?.id, shown.last?.id, shown.count, picked]) { context, size in
            let pitch = Self.pitch, bar: CGFloat = 6, squares: CGFloat = 48
            guard !shown.isEmpty else { return }
            // A lone slow cycle, as after a prompt, doesn't flatten the others.
            let sorted = shown.map(\.wall).sorted(), top = max(sorted[min(sorted.count - 1, sorted.count * 95 / 100)] * 1.15, 1)
            let height = size.height - squares - 6
            for (index, cycle) in shown.enumerated() {
                let x = size.width - CGFloat(shown.count - index) * pitch
                if cycle.id == picked { context.fill(CGRect(x: x - 1, y: 0, width: pitch, height: size.height), Color.primary.opacity(0.16)) }
                let wall = min(height, height * cycle.wall / top), gpu = min(wall, height * min(cycle.gpu, cycle.wall) / top)
                context.fill(CGRect(x: x, y: height - wall, width: bar, height: wall), Theme.silver)
                context.fill(CGRect(x: x, y: height - gpu, width: bar, height: gpu), Theme.fill)
                for row in 0..<min(8, max(cycle.rows, cycle.kept)) {
                    let square = CGRect(x: x, y: height + 6 + CGFloat(row) * 6, width: bar, height: bar - 1)
                    context.fill(square, row < cycle.kept ? Theme.fill : Theme.empty, corner: 1.2)
                }
            }
        }
        .contentShape(.rect)
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
        .gesture(SpatialTapGesture().onEnded { tap in
            let back = Int((width - tap.location.x) / Self.pitch)
            if back >= 0, back < shown.count { live.pick(shown[shown.count - 1 - back]) }
        })
        .accessibilityElement()
        .accessibilityLabel("Cycles")
        .accessibilityValue(live.pickedCycle.map { "Cycle \($0.id) picked, \(LiveFormat.ms($0.wall))" } ?? "\(shown.count) shown")
        .accessibilityAdjustableAction { live.step($0 == .increment ? 1 : -1) }
    }
}

/// The cycles of the interval, those the filter leaves, and the one picked laid open.
private struct CyclesTab: View {
    let live: LiveStore
    let wide: Bool

    var body: some View {
        let all = live.visibleCycles, list = live.filter.pick(all)
        Panel(title: "Cycles", detail: "\(list.count.formatted()) of \(all.count.formatted()) in \(Int(live.reach) / 60) min") {
            HStack(spacing: 12) {
                Segments(selected: live.filter, pick: { live.filter = $0 }, segments: CycleFilter.allCases.map { .init(title: $0.rawValue, value: $0) })
                Spacer()
                Button("Previous") { live.step(-1) }.help("The cycle before (←)")
                Button("Next") { live.step(1) }.help("The cycle after (→)")
            }
            .buttonStyle(.hover).font(.callout).disabled(all.isEmpty)
            // Around the one picked, else the latest.
            let end = live.picked.flatMap { picked in list.firstIndex { $0.id >= picked }.map { min(list.count, $0 + 60) } } ?? list.count
            CycleGraph(live: live, cycles: Array(list[max(0, end - 400)..<end])).frame(height: 170)
            CycleKeys()
            if live.lost > 0 {
                Text("\(live.lost.formatted()) cycles came and went between two readings, and are not here.").font(.subheadline).foregroundStyle(.secondary)
            }
            if live.filter == .slow { Text("Slow: 15% longer than the middle cycle of the interval.").font(.subheadline).foregroundStyle(.secondary) }
        }
        if let cycle = live.pickedCycle {
            CycleSheet(live: live, cycle: cycle, wide: wide)
        } else {
            Text(all.isEmpty ? "No cycle in this interval." : "Click a cycle to open it. The arrow keys go from one to the next.")
                .font(.callout).foregroundStyle(.secondary).padding(.horizontal, 12)
        }
    }
}

private struct CycleSheet: View {
    let live: LiveStore
    let cycle: Cycle
    let wide: Bool

    var body: some View {
        let sample = live.reading(over: cycle.ended)
        let layout = wide ? AnyLayout(HStackLayout(alignment: .top, spacing: 12)) : AnyLayout(VStackLayout(spacing: 10))
        layout {
            Panel(title: "Cycle #\(cycle.id.formatted())", detail: LiveFormat.time(cycle.ended)) {
                Reading(name: "Whole time", value: LiveFormat.ms(cycle.wall), strong: true, help: "From the start of the cycle to its result, as the processor saw it")
                Reading(name: "GPU, measured", value: LiveFormat.ms(cycle.gpu))
                Reading(name: "Outside the GPU", value: LiveFormat.ms(max(0, cycle.wall - cycle.gpu)), help: "The processor's work, and waiting")
                Divider()
                Reading(name: "Tokens kept", value: "\(cycle.kept)", strong: true, help: "The guesses accepted, and the one the model writes itself for each request")
                Reading(name: "Guesses made", value: cycle.proposed.map(String.init) ?? LiveFormat.none)
                Reading(name: "Left out before verifying", value: share(cycle.leftOut, of: cycle.proposed))
                Reading(name: "Verified by the model", value: share(cycle.verified, of: cycle.proposed))
                Reading(name: "Accepted", value: share(cycle.accepted, of: cycle.verified))
                Reading(name: "Requests in the cycle", value: "\(cycle.lanes)")
                if let sample {
                    Divider()
                    // Of the second the cycle ended in, not of the cycle alone.
                    Text("The second around it").font(.subheadline).foregroundStyle(.secondary)
                    Reading(name: "Writing", value: "\(LiveFormat.speed(sample.writing)) tok/s")
                    Reading(name: "GPU", value: "\(LiveFormat.percent(sample.machine.gpuLoad)) · \(LiveFormat.degrees(sample.machine.gpuTemperature))")
                    Reading(name: "SSD read", value: LiveFormat.rate(sample.machine.ssdTraffic?.read))
                }
            }
            GuessTree(cycle: cycle)
        }
    }

    private func share(_ part: Int?, of whole: Int?) -> String {
        guard let part else { return LiveFormat.none }
        return whole.map { "\(part) of \($0)" } ?? "\(part)"
    }
}

/// The words a cycle guessed ahead, each under the one it follows.
private struct GuessTree: View {
    @Environment(AppState.self) private var state
    let cycle: Cycle
    private static let names = ["DFlash2, MTP", "Repeated text", "Both agree", "Grammar", "Past the cut", "Unknown", "Second guess"]

    var body: some View {
        Panel(title: "Guesses", detail: cycle.tree.isEmpty ? nil : "\(cycle.tree.count - 1)", help: "Which words they were is not recorded.") {
            if cycle.tree.isEmpty {
                Text("The engine records the tree of guesses with “Detailed statistics” on, and one request at a time.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Button("Open Engine Options") { state.section = .server }.buttonStyle(.hover).foregroundStyle(.tint)
            } else {
                ForEach(Self.lines(cycle.tree), id: \.index) { line in
                    let guess = cycle.tree[line.index]
                    HStack(spacing: 8) {
                        RoundedRectangle(cornerRadius: 2)
                            .fill(guess.state == .accepted ? Theme.fill : guess.state == .refused ? Theme.silver : .clear)
                            .overlay { RoundedRectangle(cornerRadius: 2).strokeBorder(guess.state == .leftOut ? Theme.silver : .clear, style: StrokeStyle(lineWidth: 1, dash: [2, 2])) }
                            .frame(width: 11, height: 11)
                            .padding(.leading, CGFloat(line.depth) * 18)
                        Text(line.index == 0 ? "Where the cycle starts" : "Word \(line.depth)")
                        if line.index > 0 {
                            Text(Self.names.indices.contains(guess.source) ? Self.names[guess.source] : "Unknown").foregroundStyle(.secondary)
                            Spacer(minLength: 8)
                            Text(guess.chance.formatted(.percent.precision(.fractionLength(0)))).fontDesign(.monospaced)
                                .help("The engine's estimate, before verifying, that this word would be kept")
                            Text(guess.state == .accepted ? "accepted" : guess.state == .refused ? "refused" : "left out")
                                .foregroundStyle(guess.state == .accepted ? Theme.gold : .secondary).frame(width: 66, alignment: .trailing)
                        }
                    }
                    .font(.callout).lineLimit(1)
                    .accessibilityElement(children: .combine)
                }
            }
        }
    }

    /// Each guess after the one it follows, with how deep it is.
    static func lines(_ tree: [Guess]) -> [(index: Int, depth: Int)] {
        var lines: [(index: Int, depth: Int)] = []
        func add(_ index: Int, _ depth: Int) {
            lines.append((index, depth))
            for next in tree.indices where next > index && tree[next].parent == index { add(next, depth + 1) }
        }
        if !tree.isEmpty { add(0, 0) }
        return lines
    }
}

/// The interval kept beside the one shown.
private struct ComparePanel: View {
    let live: LiveStore

    var body: some View {
        if let before = live.reference {
            let now = live.run
            Panel(title: "Comparison", detail: "\(LiveFormat.time(before.from))–\(LiveFormat.time(before.to)) and \(now.map { "\(LiveFormat.time($0.from))–\(LiveFormat.time($0.to))" } ?? "nothing yet")") {
                Grid(alignment: .trailing, horizontalSpacing: 24, verticalSpacing: 4) {
                    GridRow { Text("").gridColumnAlignment(.leading); Text("Kept"); Text("Shown"); Text("Change"); Text("Better is").gridColumnAlignment(.leading) }
                        .font(.subheadline).foregroundStyle(.secondary)
                    figure("Writing, tok/s", before.writing, now?.writing, LiveFormat.speed, "more")
                    figure("Reading, tok/s", before.reading, now?.reading, LiveFormat.speed, "more")
                    figure("Time a cycle", before.cycle, now?.cycle, LiveFormat.ms, "less")
                    figure("Tokens a cycle", before.keptEach, now?.keptEach, LiveFormat.two, "more")
                    figure("Guesses accepted", before.acceptance, now?.acceptance, LiveFormat.percent, "more")
                    figure("GPU power, writing", before.gpuPower, now?.gpuPower, LiveFormat.watts, "less")
                    figure("Prompt tokens read", before.prompt, now?.prompt, LiveFormat.count, "")
                    figure("Tokens written", before.written, now?.written, LiveFormat.count, "")
                }
                .font(.callout)
                let changed = differences(before.setup, now?.setup)
                if !changed.isEmpty { Text("Not the same settings: \(changed.joined(separator: "; "))").font(.subheadline).foregroundStyle(Theme.gold).fixedSize(horizontal: false, vertical: true) }
                HStack {
                    Text("Two intervals of ordinary use: other texts alone change these figures by several percent.").font(.subheadline).foregroundStyle(.secondary)
                    Spacer()
                    Button("End Comparison") { live.dropReference() }.buttonStyle(.hover).foregroundStyle(.tint)
                }
            }
        }
    }

    @ViewBuilder private func figure(_ name: String, _ before: Double?, _ now: Double?, _ format: (Double?) -> String, _ better: String) -> some View {
        GridRow {
            Text(name).foregroundStyle(.secondary)
            Text(format(before)).fontDesign(.monospaced)
            Text(format(now)).fontDesign(.monospaced)
            Text(before.flatMap { before in now.flatMap { before != 0 ? ($0 / before - 1).formatted(.percent.precision(.fractionLength(1)).sign(strategy: .always(includingZero: false))) : nil } } ?? LiveFormat.none)
                .fontDesign(.monospaced)
            Text(better).foregroundStyle(.secondary)
        }
    }

    private func differences(_ before: LiveSetup, _ now: LiveSetup?) -> [String] {
        guard let now else { return [] }
        let old = Dictionary(before.fields.map { ($0.name, $0.value) }, uniquingKeysWith: { $1 }), new = Dictionary(now.fields.map { ($0.name, $0.value) }, uniquingKeysWith: { $1 })
        return Set(old.keys).union(new.keys).sorted().filter { old[$0] != new[$0] }.map { "\($0) \(old[$0] ?? "off") → \(new[$0] ?? "off")" }
    }
}

/// The requests of the interval, each a bar from its first reading to its last.
private struct RequestsPanel: View {
    @Environment(AppState.self) private var state
    let live: LiveStore

    struct Span: Identifiable {
        var id: String
        var from: Date, to: Date
        var last: LiveStatus.Request
        var on = false
    }

    var body: some View {
        let spans = Self.spans(live.visible), waiting = live.shown?.status?.admission
        Panel(title: "Requests", detail: "\(spans.count) in \(Int(live.reach) / 60) min") {
            if spans.isEmpty { Text("No request in this interval.").font(.callout).foregroundStyle(.secondary) }
            ForEach(spans.suffix(40).reversed()) { span in
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 14) {
                        Text("#\(span.last.id)").fontDesign(.monospaced)
                        Text(span.on ? Self.phase(span.last.phase) : "ended").foregroundStyle(span.on ? Theme.gold : .secondary)
                        Spacer(minLength: 8)
                        Text("\(LiveFormat.count(span.last.prompt_tokens)) read").help("The prompt's tokens")
                        Text("\(LiveFormat.count(span.last.generated_tokens)) written")
                        Text(span.last.age_ms.map { Format.seconds($0 / 1000) } ?? LiveFormat.none).help("Since it came, as last read")
                    }
                    .font(.callout).monospacedDigit().lineLimit(1)
                    Raster(key: [span.from, span.to, live.start, live.end]) { context, size in
                        let x = { (date: Date) in size.width * min(1, max(0, date.timeIntervalSince(live.start) / live.reach)) }
                        context.fill(CGRect(origin: .zero, size: size), Theme.empty, corner: 2)
                        context.fill(CGRect(x: x(span.from), y: 0, width: max(3, x(span.to) - x(span.from)), height: size.height), Theme.fill, corner: 2)
                    }
                    .frame(height: 6)
                }
                .contentShape(.rect)
                .onTapGesture { live.select(span.to) }
                .accessibilityElement(children: .combine)
            }
            EventLine(live: live)
            Text("A request is seen once a second: one shorter than that may not show here. The log has them all.")
                .font(.subheadline).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 20) {
                Reading(name: "Waiting to start", value: LiveFormat.whole(waiting?.waiting))
                Reading(name: "Longest wait", value: LiveFormat.ms(waiting?.oldest_wait_ms))
                Button("Show Log") { state.showLog(.server) }.buttonStyle(.hover).foregroundStyle(.tint)
            }
        }
    }

    private static func phase(_ phase: String?) -> String {
        switch phase {
        case "decode", "waiting_mask": "writing"
        case "prefill": "reading its prompt"
        case "queued": "waiting its turn"
        case "waiting_resources": "waiting for memory"
        case "waiting_prefix": "waiting for the cache"
        default: phase?.replacing("_", with: " ") ?? ""
        }
    }

    static func spans(_ samples: ArraySlice<LiveStore.Sample>) -> [Span] {
        var spans: [Span] = [], places: [String: Int] = [:]
        for sample in samples {
            for request in sample.status?.active_requests ?? [] {
                // An engine started again numbers its requests from the start.
                let id = "\(sample.status?.instance?.id ?? "") \(request.id)"
                if let place = places[id], (request.age_ms ?? 0) >= (spans[place].last.age_ms ?? 0) {
                    spans[place].to = sample.at
                    spans[place].last = request
                } else {
                    places[id] = spans.count
                    spans.append(Span(id: "\(id) \(spans.count)", from: sample.at.addingTimeInterval(-min(1, (request.age_ms ?? 0) / 1000)), to: sample.at, last: request))
                }
            }
        }
        let end = samples.last?.at
        for index in spans.indices { spans[index].on = spans[index].to == end }
        return spans
    }
}

/// The memory over the interval.
private struct MemoryHistory: View {
    let live: LiveStore

    var body: some View {
        let status = live.shown?.status, memory = live.shown?.machine.memory
        Panel(title: "Over time") {
            line("Engine, all it holds", status?.memory_governor?.host_telemetry?.phys_footprint_bytes) { $0.status?.memory_governor?.host_telemetry?.phys_footprint_bytes }
            line("The Mac, in use", memory.map { $0.apps + $0.wired + $0.compressed }) { $0.machine.memory.map { $0.apps + $0.wired + $0.compressed } }
            line("Swap", memory?.swap) { $0.machine.memory?.swap }
            line("Prompt cache, SSD", status?.disk?.used_bytes) { $0.status?.disk?.used_bytes }
            Divider()
            Reading(name: "Memory pressure", value: status?.memory_pressure ?? LiveFormat.none, help: "What macOS says of the whole Mac")
            Reading(name: "Context pages in use", value: "\(LiveFormat.whole(status?.kv?.pages_active)) of \(LiveFormat.whole(status?.kv?.pages_allocated))")
            Reading(name: "Context pages of past prompts", value: LiveFormat.whole(status?.kv?.pages_cache))
            Text("The GPU and the processor share one memory: these figures overlap, and don't add up.")
                .font(.subheadline).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private func line(_ name: String, _ now: Double?, value: @escaping (LiveStore.Sample) -> Double?) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Reading(name: name, value: now.map(LiveFormat.memory) ?? LiveFormat.none)
            TimeGraph(live: live, height: 34, pitch: 3, format: LiveFormat.memory, value: value)
        }
    }
}

/// What Live shows beside the chat: the speed, the cycles and the context.
struct LivePeek: View {
    @Environment(AppState.self) private var state
    static let width: CGFloat = 250

    var body: some View {
        let live = state.live, now = live.shown, metrics = now?.status?.metrics
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Button("Open Live") { state.section = .live }.buttonStyle(.hover).foregroundStyle(.tint)
                    Spacer()
                    Button { state.showsPeek = false } label: { Image(systemName: "xmark") }.buttonStyle(.hover).accessibilityLabel("Hide Live")
                }
                .font(.callout)
                Panel(title: "Writing", detail: "tok/s") {
                    Text(LiveFormat.speed(now?.writing)).font(.system(size: 24, weight: .semibold, design: .monospaced)).foregroundStyle(Theme.gold)
                    TimeGraph(live: live, height: 48, format: LiveFormat.speed, engine: true, value: \.writing)
                    Reading(name: "Smoothed 10 s", value: LiveFormat.speed(now?.writingSmooth))
                    Reading(name: "First token", value: LiveFormat.ms(metrics?.ttft_ms?.median), help: "Median since the engine started")
                }
                Panel(title: "Cycles") {
                    CycleGraph(live: live, cycles: Array(live.visibleCycles.suffix(60))).frame(height: 104)
                    Reading(name: "Last", value: LiveFormat.ms(live.visibleCycles.last?.wall))
                    Reading(name: "Accepted, 10 s", value: LiveFormat.percent(now?.acceptance))
                }
                PromptPanel(live: live)
            }
            .padding(12)
        }
        .frame(width: Self.width)
        .background(Theme.ground)
        .followsLive()
    }
}

private struct DraftPanel: View {
    let live: LiveStore
    private static let names = ["draft": "DFlash2 / MTP", "lookup": "Repeated text", "both": "Both agree", "grammar": "Grammar",
                                "cutoff": "Past the cut", "unknown": "Unknown", "second": "Second guess"]

    var body: some View {
        let metrics = live.shown?.status?.metrics
        let average = metrics.flatMap { m in (m.drafted_tokens ?? 0) > 0 ? (m.accepted_draft_tokens ?? 0) / m.drafted_tokens! : nil }
        Panel(title: "Guesses") {
            Gauge(name: "Accepted, 10 s", value: LiveFormat.percent(live.shown?.acceptance), fraction: live.shown?.acceptance,
                  help: "The words guessed ahead that the model agreed with")
            Gauge(name: "Since the start", value: LiveFormat.percent(average), fraction: average)
            Reading(name: "Guessed", value: metrics?.drafted_tokens.map { Format.count(Int($0)) } ?? LiveFormat.none)
            Reading(name: "Accepted", value: metrics?.accepted_draft_tokens.map { Format.count(Int($0)) } ?? LiveFormat.none)
            if let sources = live.shown?.status?.plouf?.sources {
                Divider()
                ForEach(sources.keys.sorted(), id: \.self) { name in
                    let depths = sources[name] ?? [], verified = depths.map(\.verified).reduce(0, +), accepted = depths.map(\.accepted).reduce(0, +)
                    if verified > 0 {
                        Reading(name: Self.names[name] ?? name, value: "\(LiveFormat.percent(accepted / verified)) of \(Format.count(Int(verified)))")
                    }
                }
            } else {
                Text("Turn on “Detailed statistics” in Server to see each source.")
                    .font(.subheadline).foregroundStyle(.tertiary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

struct MemoryPanel: View {
    let live: LiveStore

    var body: some View {
        let status = live.shown?.status, machine = live.shown?.machine
        let total = machine?.memory?.total ?? Double(ProcessInfo.processInfo.physicalMemory)
        let engine = status?.memory_governor?.host_telemetry?.phys_footprint_bytes
        let parts = Self.parts(status, machine: machine)
        let gpu = status?.memory_actual?.current_bytes
        Panel(title: "Memory", detail: machine?.memory.map { "\(LiveFormat.memory($0.total - $0.free - $0.files)) of \(LiveFormat.memory($0.total))" }) {
            SquareMap(parts: parts, total: total, rows: 8)
            SquareLegend(parts: parts, format: LiveFormat.memory)
            Divider()
            Reading(name: "GPU buffers, engine", value: gpu.map(LiveFormat.memory) ?? LiveFormat.none, strong: true, help: "What the engine holds for the GPU (Metal)")
            Reading(name: "CPU buffers, engine", value: engine.flatMap { all in gpu.map { LiveFormat.memory(max(0, all - $0)) } } ?? LiveFormat.none,
                    help: "The rest of the engine's memory: its footprint less what it holds for the GPU")
            Reading(name: "GPU memory, all apps", value: machine?.gpuMemory.map(LiveFormat.memory) ?? LiveFormat.none)
            Reading(name: "Engine's limit", value: status?.memory_governor?.limit_bytes.map(LiveFormat.memory) ?? LiveFormat.none)
            if let held = status?.images?.weights_bytes, let size = status?.memory_plan?.model?.memory?.vision_weights_bytes, size > 0 {
                Reading(name: "Vision", value: held > 0 ? LiveFormat.memory(held) : "Not loaded",
                        help: "What reads images, \(LiveFormat.memory(size)): it loads with an image and leaves a minute after the last")
            }
            Reading(name: "Swap", value: machine?.memory.map { LiveFormat.memory($0.swap) } ?? LiveFormat.none)
        }
    }

    /// The Mac's memory in parts: the engine's by what it holds, then what else runs. The engine's
    /// parts are what its accounts say; what they don't name is "Engine, other".
    static func parts(_ status: LiveStatus?, machine: Machine?) -> [SquarePart] {
        var parts: [SquarePart] = []
        let footprint = status?.memory_governor?.host_telemetry?.phys_footprint_bytes ?? status?.memory_actual?.current_bytes ?? 0
        if let status, footprint > 0, status.weights?.released != true {
            let plan = status.memory_plan?.model?.memory, accounts = status.memory_governor?.accounts ?? []
            let account = { (names: [String]) in accounts.filter { names.contains($0.name) }.map(\.current_bytes).reduce(0, +) }
            let named = [
                SquarePart(name: "Model", value: plan?.target_weights_bytes ?? 0, color: Theme.fill, help: "The model's weights"),
                SquarePart(name: "Guessers", value: plan?.draft_weights_bytes ?? 0, color: Theme.pale, help: "The weights of DFlash2, which guesses words ahead"),
                SquarePart(name: "Vision", value: status.images?.weights_bytes ?? plan?.vision_weights_bytes ?? 0, color: Theme.pale.opacity(0.55), help: "What reads images"),
                SquarePart(name: "Work buffers", value: (plan?.shared_prefill_bytes ?? 0) + (plan?.shared_decode_bytes ?? 0), color: Theme.gray,
                           help: "The GPU's room to read prompts and write"),
                SquarePart(name: "Context, cache", value: account(["kv", "states", "hot_kv", "kv_staging", "state_staging"]), color: .primary,
                           help: "The conversation being answered and those kept to go on from"),
            ].filter { $0.value > 0 }
            parts = named
            let rest = footprint - named.map(\.value).reduce(0, +)
            if rest > 0 { parts.append(SquarePart(name: "Engine, other", value: rest, color: Theme.gray.opacity(0.6))) }
        }
        if let memory = machine?.memory {
            let used = memory.apps + memory.wired + memory.compressed
            parts.append(SquarePart(name: "Other apps", value: max(0, used - footprint), color: Theme.silver, help: "What the rest of the Mac uses"))
            parts.append(SquarePart(name: "Files kept", value: memory.files, color: Theme.silver.opacity(0.5), help: "Files kept in memory, given back as soon as an app asks"))
        }
        return parts
    }
}

private struct TrafficPanel: View {
    let live: LiveStore

    var body: some View {
        let now = live.shown?.machine
        Panel(title: "Traffic", help: "Read ↓ and written ↑ each second") {
            line("GPU ⇄ RAM", now?.gpuTraffic, \.machine.gpuTraffic, help: "What the GPU reads from the memory and writes to it")
            line("CPU ⇄ RAM", now?.cpuTraffic, \.machine.cpuTraffic, help: "What the cores read from the memory and write to it")
            line("RAM, all", now?.memoryTraffic, \.machine.memoryTraffic, help: "Everything the memory gives and takes")
            line("SSD", now?.ssdTraffic, \.machine.ssdTraffic)
            line("Internet", now?.internet, \.machine.internet,
                 help: "The interface the internet goes through (\(now?.internetName ?? "none")). What goes to this network's other machines through it counts here too.")
            line("Local network", now?.local, \.machine.local, help: "The other interfaces: \(now?.localName ?? "")")
            if now?.gpuTraffic?.capped == true || now?.memoryTraffic?.capped == true {
                Text("≥ the counter is at its top: the real rate may be higher").font(.subheadline).foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func line(_ name: String, _ now: Machine.Flow?, _ flow: KeyPath<LiveStore.Sample, Machine.Flow?>, help: String = "") -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Text(name).foregroundStyle(.secondary)
                Spacer(minLength: 4)
                Text("↓\(now?.capped == true ? "≥" : "")\(LiveFormat.rate(now?.read))").fontDesign(.monospaced)
                Text("↑\(LiveFormat.rate(now?.write))").fontDesign(.monospaced).foregroundStyle(.secondary)
            }
            .font(.subheadline).lineLimit(1)
            TimeGraph(live: live, height: 15, pitch: 3) { $0[keyPath: flow].map { $0.read + $0.write } }
        }
        .help(help)
    }
}

private struct PromptPanel: View {
    let live: LiveStore

    var body: some View {
        let status = live.shown?.status, requests = status?.active_requests ?? []
        let limit = status?.capabilities?.max_context_tokens
        let request = requests.first
        let held = request.map { ($0.prompt_processed ?? 0) + ($0.generated_tokens ?? 0) }
        let share = held.flatMap { held in limit.map { held / $0 } }
        let read = request.flatMap { r in (r.prompt_tokens ?? 0) > 0 ? (r.prompt_processed ?? 0) / r.prompt_tokens! : nil }
        Panel(title: "Context", detail: limit.map { "limit \(Format.count(Int($0)))" }) {
            Gauge(name: "Context in use", value: LiveFormat.percent(share), fraction: share, help: "The tokens the running request holds, of the most it can")
            Gauge(name: "Prompt read", value: LiveFormat.percent(read), fraction: read)
            Reading(name: "Prompt size", value: request?.prompt_tokens.map { "\(Format.whole($0)) tokens" } ?? LiveFormat.none, strong: true)
            Reading(name: "Written", value: request?.generated_tokens.map { "\(Format.whole($0)) tokens" } ?? LiveFormat.none)
            Reading(name: "Running for", value: request?.age_ms.map { Format.seconds($0 / 1000) } ?? LiveFormat.none)
            Reading(name: "Requests running", value: "\(requests.count)")
        }
    }
}

private struct CachePanel: View {
    let live: LiveStore

    var body: some View {
        let status = live.shown?.status, disk = status?.disk, cache = status?.cache
        let reused = cache.flatMap { c in (c.prompt_tokens ?? 0) > 0 ? (c.reused_tokens ?? 0) / c.prompt_tokens! : nil }
        // The quota where the Mac's room allows it, else that room.
        let room = disk.flatMap { d in [d.capacity_bytes, d.limit_bytes].compactMap { $0 }.filter { $0 > 0 }.min() }
        let used = disk?.used_bytes.flatMap { used in room.map { used / $0 } }
        let pages = status?.kv
        let kept = pages.flatMap { p in (p.pages_allocated ?? 0) > 0 ? (p.pages_cache ?? 0) / p.pages_allocated! : nil }
        Panel(title: "Prompt cache", help: "Prompts already read, kept so as not to read them again") {
            Gauge(name: "In memory", value: status?.state?.bytes.map(LiveFormat.memory) ?? LiveFormat.none, fraction: kept,
                  help: "The states kept; the squares are the share of the context pages that hold past prompts")
            Gauge(name: "On the SSD", value: disk?.used_bytes.map { bytes in LiveFormat.memory(bytes) + (room.map { " of \(LiveFormat.memory($0))" } ?? "") } ?? LiveFormat.none,
                  fraction: used)
            Gauge(name: "Prompt tokens reused", value: LiveFormat.percent(reused), fraction: reused)
            Reading(name: "From the SSD", value: cache?.reused_disk_tokens.map { "\(Format.count(Int($0))) tokens" } ?? LiveFormat.none)
            Reading(name: "SSD cache ↓", value: LiveFormat.rate(live.shown?.ssdRead))
            Reading(name: "SSD cache ↑", value: LiveFormat.rate(live.shown?.ssdWritten))
            Reading(name: "Found / missed", value: "\(LiveFormat.whole(cache?.hits)) / \(LiveFormat.whole(cache?.cold_misses))")
        }
    }
}

private struct MachinePanel: View {
    let live: LiveStore

    var body: some View {
        let machine = live.shown?.machine ?? Machine()
        Panel(title: "Machine", detail: machine.systemPower.map { "\(LiveFormat.watts($0)) in all" }) {
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 230), spacing: 20, alignment: .top)], alignment: .leading, spacing: 8) {
                Gauge(name: "GPU", value: LiveFormat.percent(machine.gpuLoad), fraction: machine.gpuLoad)
                VStack(alignment: .leading, spacing: 4) {
                    Reading(name: "CPU", value: LiveFormat.percent(machine.cpuLoad))
                    // A square a core, as full of gold as it works.
                    HStack(spacing: 2) {
                        ForEach(Array(machine.cores.enumerated()), id: \.offset) { core, load in
                            RoundedRectangle(cornerRadius: 1.5).fill(Theme.empty)
                                .overlay { RoundedRectangle(cornerRadius: 1.5).fill(Theme.fill.opacity(load)) }
                                .frame(height: 8)
                                .help("Core \(core + 1): \(LiveFormat.percent(load))")
                        }
                    }
                    .accessibilityHidden(true)
                }
                // From a cool room's 30° to the 110° or so where the chip slows itself.
                temperature("GPU, hottest", machine.gpuTemperature)
                temperature("CPU, hottest", machine.cpuTemperature)
                temperature("SSD", machine.ssdTemperature)
                Gauge(name: "Fan", value: machine.fan.map { "\(Format.whole($0)) rpm" } ?? LiveFormat.none,
                      fraction: machine.fan.flatMap { fan in machine.fanTop.map { fan / max($0, 1) } })
                Reading(name: "GPU power", value: LiveFormat.watts(machine.gpuPower))
                Reading(name: "CPU power", value: LiveFormat.watts(machine.cpuPower))
                Reading(name: "Heat", value: live.shown?.status?.thermal_state ?? Self.thermal, help: "What macOS says of it: past nominal, the Mac slows down")
            }
        }
    }

    private func temperature(_ name: String, _ value: Double?) -> some View {
        Gauge(name: name, value: LiveFormat.degrees(value), fraction: value.map { ($0 - 30) / 80 })
    }

    private static var thermal: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }
}

/// Every figure the engine, the Mac and its chip give, by where it comes from, those whose name
/// holds what is typed.
private struct AllMetrics: View {
    let live: LiveStore
    @State private var wanted = ""

    var body: some View {
        let words = wanted.lowercased().split(separator: " ")
        let shown = live.metrics.filter { metric in words.allSatisfy { metric.search.contains($0) } }
        let groups = Dictionary(grouping: shown, by: \.group)
        if live.file != nil { Text("A saved history holds the figures of the other parts, not this list.").font(.callout).foregroundStyle(.secondary) }
        HStack(spacing: 10) {
            TextField("Search, as in: temperature, cache, gpu", text: $wanted).textFieldStyle(.roundedBorder).frame(maxWidth: 360)
            Text("\(shown.count) of \(live.metrics.count) metrics").font(.callout).monospacedDigit().foregroundStyle(.secondary)
        }
        ForEach(Metric.Group.allCases, id: \.self) { group in
            if let metrics = groups[group] {
                Panel(title: group.title, detail: "\(metrics.count)") {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 330), spacing: 24)], alignment: .leading, spacing: 3) {
                        ForEach(metrics) { metric in
                            HStack(spacing: 6) {
                                Text(metric.name).foregroundStyle(.secondary).truncationMode(.middle)
                                Spacer(minLength: 6)
                                Text(metric.value).monospacedDigit().layoutPriority(1)
                            }
                            .font(.subheadline).fontDesign(.monospaced).lineLimit(1).help("\(metric.name) = \(metric.value)")
                        }
                    }
                }
            }
        }
    }
}
