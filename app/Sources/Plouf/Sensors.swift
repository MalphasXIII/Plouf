import Darwin
import Foundation
import IOKit
import SystemConfiguration

/// What this Mac's own counters say at one moment. A figure this Mac doesn't give is nil: nothing
/// is estimated.
struct Machine: Codable, Sendable, Equatable {
    struct Memory: Codable, Sendable, Equatable {
        /// Bytes: what apps hold, what the system holds in place, what it compressed, the files it
        /// keeps to read again, and what nothing uses.
        var apps = 0.0, wired = 0.0, compressed = 0.0, files = 0.0, free = 0.0, total = 0.0, swap = 0.0
    }
    /// Read and written, or received and sent, a second.
    struct Flow: Codable, Sendable, Equatable {
        var read: Double, write: Double
        /// Whether the counter was at its top for much of the time: the real rate may be higher.
        var capped = false
    }

    var gpuLoad: Double?
    /// The share of each core in use, the efficiency cores first.
    var cores: [Double] = []
    var memory: Memory?
    /// Bytes of memory the GPU has in use, for every app.
    var gpuMemory: Double?
    /// The hottest sensor of each, in °C.
    var gpuTemperature: Double?, cpuTemperature: Double?, ssdTemperature: Double?
    /// Turns a minute, and the most the fan makes.
    var fan: Double?, fanTop: Double?
    /// Watts.
    var gpuPower: Double?, cpuPower: Double?, systemPower: Double?
    /// Bytes a second between the memory and each.
    var gpuTraffic: Flow?, cpuTraffic: Flow?, memoryTraffic: Flow?
    var ssdTraffic: Flow?
    /// The network interface the internet goes through, and the other ones.
    var internet: Flow?, internetName = ""
    var local: Flow?, localName = ""

    var cpuLoad: Double? { cores.isEmpty ? nil : cores.reduce(0, +) / Double(cores.count) }
}

/// Reads the Mac's counters, without any administrator's right: the kernel's for the cores, memory,
/// disks and network, the system controller's for temperatures and power, and the chip's own report
/// for the traffic between its parts and the memory. The last two have no public interface, so
/// each is optional: where one is missing, its figures are.
actor Sensors {
    private var controller: Controller?
    private var report: ChipReport?
    private var opened = false
    private var before: Counters?

    private struct Counters {
        var at = ContinuousClock.now
        var ticks: [(busy: UInt64, all: UInt64)] = []
        var read: UInt64 = 0, written: UInt64 = 0
        var network: [String: (UInt64, UInt64)] = [:]
    }

    func read() -> Machine {
        if !opened {
            opened = true
            controller = Controller()
            report = ChipReport()
        }
        var machine = Machine()
        let now = Counters(ticks: Self.ticks(), read: Self.disks().0, written: Self.disks().1, network: Self.network())
        if let before {
            let elapsed = before.at.duration(to: now.at) / .seconds(1)
            let rate = { (new: UInt64, old: UInt64) in new >= old && elapsed > 0 ? Double(new - old) / elapsed : 0 }
            if before.ticks.count == now.ticks.count {
                machine.cores = zip(now.ticks, before.ticks).map { new, old in
                    new.all > old.all ? Double(new.busy &- old.busy) / Double(new.all - old.all) : 0
                }
            }
            machine.ssdTraffic = .init(read: rate(now.read, before.read), write: rate(now.written, before.written))
            let route = Self.internetInterface()
            for (name, bytes) in now.network {
                guard let old = before.network[name] else { continue }
                let flow = Machine.Flow(read: rate(bytes.0, old.0), write: rate(bytes.1, old.1))
                if name == route {
                    machine.internet = flow
                    machine.internetName = name
                } else if bytes.0 + bytes.1 > 0 {
                    let sum = machine.local ?? .init(read: 0, write: 0)
                    machine.local = .init(read: sum.read + flow.read, write: sum.write + flow.write)
                    machine.localName = machine.localName.isEmpty ? name : machine.localName + ", " + name
                }
            }
        }
        before = now
        machine.memory = Self.memory()
        (machine.gpuLoad, machine.gpuMemory) = Self.gpu()
        if let controller {
            machine.gpuTemperature = controller.hottest("Tg")
            machine.cpuTemperature = [controller.hottest("Tp"), controller.hottest("Te")].compactMap { $0 }.max()
            machine.ssdTemperature = controller.hottest("TH")
            machine.fan = controller.value("F0Ac")
            machine.fanTop = controller.value("F0Mx")
            machine.systemPower = controller.value("PSTR")
        }
        report?.read(into: &machine)
        return machine
    }

    /// Every other figure the Mac gives, beside `machine`, just read: what the overview has no room for.
    func everything(_ machine: Machine) -> [Metric] {
        var found: [Metric] = []
        func add(_ name: String, _ value: String?) { if let value { found.append(Metric(.mac, name, value)) } }
        add("cpu load", LiveFormat.percent(machine.cpuLoad))
        for (core, load) in machine.cores.enumerated() { add("cpu core \(core + 1) load", LiveFormat.percent(load)) }
        var loads = [Double](repeating: 0, count: 3)
        if getloadavg(&loads, 3) == 3 { add("load average 1, 5, 15 min", loads.map { String(format: "%.2f", $0) }.joined(separator: "  ")) }
        add("uptime", Format.seconds(ProcessInfo.processInfo.systemUptime))
        if let memory = machine.memory {
            for (name, bytes) in [("total", memory.total), ("apps", memory.apps), ("wired", memory.wired), ("compressed", memory.compressed),
                                  ("files kept", memory.files), ("free", memory.free), ("swap used", memory.swap)] {
                add("memory \(name)", LiveFormat.memory(bytes))
            }
        }
        for gpu in Self.properties("IOAccelerator", "PerformanceStatistics") {
            for (key, value) in gpu.sorted(by: { $0.key < $1.key }) {
                guard let number = value as? NSNumber else { continue }
                add("gpu \(key.lowercased())", key.contains("memory") || key.contains("Size") || key.contains("Bytes") ? LiveFormat.memory(number.doubleValue) : number.stringValue)
            }
        }
        for (index, disk) in Self.properties("IOBlockStorageDriver", "Statistics").enumerated() {
            for (key, value) in disk.sorted(by: { $0.key < $1.key }) {
                guard let number = value as? NSNumber else { continue }
                add("disk \(index) \(key.lowercased())", key.hasPrefix("Bytes") ? Format.size(number.int64Value) : number.stringValue)
            }
        }
        if let room = try? URL(filePath: "/").resourceValues(forKeys: [.volumeAvailableCapacityKey, .volumeTotalCapacityKey]) {
            add("ssd free", room.volumeAvailableCapacity.map { Format.size(Int64($0)) })
            add("ssd size", room.volumeTotalCapacity.map { Format.size(Int64($0)) })
        }
        for (name, bytes) in Self.network().sorted(by: { $0.key < $1.key }) where bytes.0 + bytes.1 > 0 {
            add("network \(name) received", Format.size(Int64(bytes.0)))
            add("network \(name) sent", Format.size(Int64(bytes.1)))
        }
        return found + (controller?.everything() ?? []) + (report?.everything() ?? [])
    }

    /// The busy and the whole time of each core since the Mac started.
    private static func ticks() -> [(busy: UInt64, all: UInt64)] {
        var count: natural_t = 0, info: processor_info_array_t?, size: mach_msg_type_number_t = 0
        guard host_processor_info(mach_host_self(), PROCESSOR_CPU_LOAD_INFO, &count, &info, &size) == KERN_SUCCESS, let info else { return [] }
        defer { vm_deallocate(mach_task_self_, vm_address_t(bitPattern: info), vm_size_t(size) * vm_size_t(MemoryLayout<integer_t>.stride)) }
        return (0..<Int(count)).map { core in
            let state = { (index: Int32) in UInt64(UInt32(bitPattern: info[core * Int(CPU_STATE_MAX) + Int(index)])) }
            let busy = state(CPU_STATE_USER) + state(CPU_STATE_SYSTEM) + state(CPU_STATE_NICE)
            return (busy, busy + state(CPU_STATE_IDLE))
        }
    }

    private static func memory() -> Machine.Memory? {
        var stats = vm_statistics64(), size = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &stats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(size)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &size) }
        }
        guard result == KERN_SUCCESS else { return nil }
        let page = Double(getpagesize()), total = Double(ProcessInfo.processInfo.physicalMemory)
        var memory = Machine.Memory(total: total)
        // As Activity Monitor counts them.
        memory.files = Double(stats.external_page_count + stats.purgeable_count) * page
        memory.apps = Double(Int64(stats.internal_page_count) - Int64(stats.purgeable_count)) * page
        memory.wired = Double(stats.wire_count) * page
        memory.compressed = Double(stats.compressor_page_count) * page
        memory.free = max(0, total - memory.apps - memory.wired - memory.compressed - memory.files)
        var swap = xsw_usage(), length = MemoryLayout<xsw_usage>.size
        if sysctlbyname("vm.swapusage", &swap, &length, nil, 0) == 0 { memory.swap = Double(swap.xsu_used) }
        return memory
    }

    /// The registry entries of `name`, one property of each.
    private static func properties(_ name: String, _ key: String) -> [[String: Any]] {
        var iterator: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching(name), &iterator) == KERN_SUCCESS else { return [] }
        defer { IOObjectRelease(iterator) }
        var found: [[String: Any]] = []
        while case let entry = IOIteratorNext(iterator), entry != 0 {
            defer { IOObjectRelease(entry) }
            if let value = IORegistryEntryCreateCFProperty(entry, key as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() as? [String: Any] { found.append(value) }
        }
        return found
    }

    private static func disks() -> (UInt64, UInt64) {
        properties("IOBlockStorageDriver", "Statistics").reduce((0, 0)) { sum, disk in
            (sum.0 + ((disk["Bytes (Read)"] as? NSNumber)?.uint64Value ?? 0), sum.1 + ((disk["Bytes (Write)"] as? NSNumber)?.uint64Value ?? 0))
        }
    }

    private static func gpu() -> (Double?, Double?) {
        guard let stats = properties("IOAccelerator", "PerformanceStatistics").first else { return (nil, nil) }
        return ((stats["Device Utilization %"] as? NSNumber).map { $0.doubleValue / 100 }, (stats["In use system memory"] as? NSNumber)?.doubleValue)
    }

    /// The bytes each Ethernet or Wi-Fi interface received and sent.
    private static func network() -> [String: (UInt64, UInt64)] {
        var path: [Int32] = [CTL_NET, PF_ROUTE, 0, 0, NET_RT_IFLIST2, 0], length = 0
        guard sysctl(&path, 6, nil, &length, nil, 0) == 0 else { return [:] }
        var buffer = [UInt8](repeating: 0, count: length)
        guard sysctl(&path, 6, &buffer, &length, nil, 0) == 0 else { return [:] }
        var found: [String: (UInt64, UInt64)] = [:]
        buffer.withUnsafeBytes { bytes in
            var offset = 0
            while offset + MemoryLayout<if_msghdr>.size <= length {
                let header = bytes.loadUnaligned(fromByteOffset: offset, as: if_msghdr.self)
                guard header.ifm_msglen > 0 else { break }
                if Int32(header.ifm_type) == RTM_IFINFO2, offset + MemoryLayout<if_msghdr2>.size <= length {
                    let message = bytes.loadUnaligned(fromByteOffset: offset, as: if_msghdr2.self)
                    var name = [CChar](repeating: 0, count: Int(IF_NAMESIZE))
                    if if_indextoname(UInt32(message.ifm_index), &name) != nil {
                        let text = String(decoding: name.prefix { $0 != 0 }.map(UInt8.init(bitPattern:)), as: UTF8.self)
                        if text.hasPrefix("en") { found[text] = (message.ifm_data.ifi_ibytes, message.ifm_data.ifi_obytes) }
                    }
                }
                offset += Int(header.ifm_msglen)
            }
        }
        return found
    }

    /// The interface of the default route.
    private static func internetInterface() -> String? {
        guard let store = SCDynamicStoreCreate(nil, "Plouf" as CFString, nil, nil) else { return nil }
        for key in ["State:/Network/Global/IPv4", "State:/Network/Global/IPv6"] {
            if let route = SCDynamicStoreCopyValue(store, key as CFString) as? [String: Any], let name = route["PrimaryInterface"] as? String,
               name.hasPrefix("en") { return name }
        }
        return nil
    }
}

/// The system controller, which reads the Mac's temperatures, fan and power.
private final class Controller {
    private let connection: io_connect_t
    /// The keys that give a temperature the overview shows, by their first two letters.
    private var temperatures: [String: [UInt32]] = [:]
    /// Every key that gives a figure.
    private var keys: [UInt32] = []
    private static let float = code("flt ")

    init?() {
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"))
        guard service != 0 else { return nil }
        defer { IOObjectRelease(service) }
        var connection: io_connect_t = 0
        guard IOServiceOpen(service, mach_task_self_, 0, &connection) == KERN_SUCCESS else { return nil }
        self.connection = connection
        guard let answer = call(key: Self.code("#KEY"), command: 5, size: 4) else { return }
        let count = answer[48..<52].reduce(0) { $0 << 8 | UInt32($1) }
        for index in 0..<min(count, 10_000) {
            guard let answer = call(key: 0, command: 8, index: index) else { continue }
            let key = Self.word(answer, 0)
            let name = Self.text(key), group = String(name.prefix(2))
            guard "TPFVI".contains(name.prefix(1)), let about = call(key: key, command: 9), Self.word(about, 32) == Self.float else { continue }
            keys.append(key)
            if ["Tg", "Tp", "Te", "TH"].contains(group) { temperatures[group, default: []].append(key) }
        }
    }

    deinit { IOServiceClose(connection) }

    func value(_ name: String) -> Double? { value(Self.code(name)) }

    /// The hottest of the sensors whose name starts with `group`, those that give a likely value.
    func hottest(_ group: String) -> Double? {
        (temperatures[group] ?? []).compactMap(value).filter { $0 > 10 && $0 < 130 }.max()
    }

    /// Every sensor that gives something, by its key: Apple publishes no list of what each measures, so
    /// only the kind its first letter tells, and those known for sure, are said.
    func everything() -> [Metric] {
        let known = ["F0Ac": "fan speed", "F0Mn": "fan least", "F0Mx": "fan most", "F0Tg": "fan target", "PSTR": "power, whole mac"]
        return keys.compactMap { key in
            guard let value = value(key), abs(value) > 0.005, abs(value) < 100_000 else { return nil }
            let name = Self.text(key)
            let (kind, unit) = switch name.first {
            case "T": (name.hasPrefix("Tg") ? "temperature gpu" : name.hasPrefix("Tp") || name.hasPrefix("Te") ? "temperature cpu" : name.hasPrefix("TH") ? "temperature ssd" : "temperature", "°C")
            case "P": ("power", "W")
            case "F": ("fan", "rpm")
            case "V": ("voltage", "V")
            default: ("current", "A")
            }
            return Metric(.sensors, "\(known[name] ?? kind) \(name)", "\(String(format: "%.2f", value)) \(unit)")
        }
    }

    private func value(_ key: UInt32) -> Double? {
        guard let answer = call(key: key, command: 5, size: 4) else { return nil }
        let value = Double(Float(bitPattern: Self.word(answer, 48)))
        return value.isFinite ? value : nil
    }

    /// One call of the controller's: a structure of 80 bytes each way, the key at 0, the value's
    /// size at 28 and type at 32, the result at 40, the command at 42, an index at 44, the value at 48.
    private func call(key: UInt32, command: UInt8, size: UInt32 = 0, index: UInt32 = 0) -> [UInt8]? {
        var input = [UInt8](repeating: 0, count: 80), output = input, length = 80
        input.withUnsafeMutableBytes {
            $0.storeBytes(of: key, toByteOffset: 0, as: UInt32.self)
            $0.storeBytes(of: size, toByteOffset: 28, as: UInt32.self)
            $0.storeBytes(of: command, toByteOffset: 42, as: UInt8.self)
            $0.storeBytes(of: index, toByteOffset: 44, as: UInt32.self)
        }
        guard IOConnectCallStructMethod(connection, 2, input, 80, &output, &length) == KERN_SUCCESS, output[40] == 0 else { return nil }
        return output
    }

    private static func word(_ bytes: [UInt8], _ offset: Int) -> UInt32 {
        bytes.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: UInt32.self) }
    }

    private static func code(_ name: String) -> UInt32 { name.utf8.reduce(0) { $0 << 8 | UInt32($1) } }
    private static func text(_ code: UInt32) -> String {
        String(decoding: [24, 16, 8, 0].map { UInt8(truncatingIfNeeded: code >> $0) }, as: UTF8.self)
    }
}

/// The chip's own report (IOReport): how long the traffic between the memory and the GPU, the cores
/// or everything stood at each rate, and the energy the GPU took. No header describes it, so its
/// functions are looked up by name, and an absent one leaves the report out.
private final class ChipReport {
    private typealias Copy = @convention(c) (CFString, CFString?, UInt64, UInt64, UInt64) -> Unmanaged<CFDictionary>?
    private typealias Merge = @convention(c) (CFMutableDictionary, CFDictionary, CFTypeRef?) -> Void
    private typealias Subscribe = @convention(c) (UnsafeMutableRawPointer?, CFMutableDictionary, UnsafeMutablePointer<Unmanaged<CFMutableDictionary>?>, UInt64, CFTypeRef?) -> Unmanaged<CFTypeRef>?
    private typealias Sample = @convention(c) (CFTypeRef, CFMutableDictionary?, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias Delta = @convention(c) (CFDictionary, CFDictionary, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias Text = @convention(c) (CFDictionary) -> Unmanaged<CFString>?
    private typealias Whole = @convention(c) (CFDictionary, Int32) -> Int64
    private typealias Count = @convention(c) (CFDictionary) -> Int32
    private typealias StateName = @convention(c) (CFDictionary, Int32) -> Unmanaged<CFString>?

    private let sample: Sample, delta: Delta, subgroup: Text, name: Text, unit: Text
    private let whole: Whole, count: Count, stateName: StateName, residency: Whole
    private let copy: Copy, merge: Merge, subscribe: Subscribe, group: Text
    private let subscription: CFTypeRef, channels: CFMutableDictionary
    private var before: (CFDictionary, ContinuousClock.Instant)?
    /// The whole report, asked for only once every figure is.
    private var fullReport: (CFTypeRef, CFMutableDictionary)?
    private var fullBefore: CFDictionary?

    init?() {
        guard let library = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW) else { return nil }
        func find<T>(_ symbol: String, as: T.Type) -> T? { dlsym(library, symbol).map { unsafeBitCast($0, to: T.self) } }
        guard let copy = find("IOReportCopyChannelsInGroup", as: Copy.self), let merge = find("IOReportMergeChannels", as: Merge.self),
              let subscribe = find("IOReportCreateSubscription", as: Subscribe.self), let sample = find("IOReportCreateSamples", as: Sample.self),
              let delta = find("IOReportCreateSamplesDelta", as: Delta.self), let group = find("IOReportChannelGetGroup", as: Text.self),
              let subgroup = find("IOReportChannelGetSubGroup", as: Text.self),
              let name = find("IOReportChannelGetChannelName", as: Text.self), let unit = find("IOReportChannelGetUnitLabel", as: Text.self),
              let whole = find("IOReportSimpleGetIntegerValue", as: Whole.self), let count = find("IOReportStateGetCount", as: Count.self),
              let stateName = find("IOReportStateGetNameForIndex", as: StateName.self), let residency = find("IOReportStateGetResidency", as: Whole.self)
        else { return nil }
        (self.sample, self.delta, self.subgroup, self.name, self.unit) = (sample, delta, subgroup, name, unit)
        (self.whole, self.count, self.stateName, self.residency) = (whole, count, stateName, residency)
        (self.copy, self.merge, self.subscribe, self.group) = (copy, merge, subscribe, group)
        guard let (subscription, channels) = Self.subscription(to: [("PMP", "DCS BW"), ("PMP", "Energy"), ("GPU Stats", "GPU Performance States"), ("Energy Model", nil)],
                                                               copy, merge, subscribe) else { return nil }
        (self.subscription, self.channels) = (subscription, channels)
    }

    private static func subscription(to groups: [(String, String?)], _ copy: Copy, _ merge: Merge, _ subscribe: Subscribe)
        -> (CFTypeRef, CFMutableDictionary)? {
        let found = groups.compactMap { copy($0.0 as CFString, $0.1 as CFString?, 0, 0, 0)?.takeRetainedValue() }
        guard let first = found.first, let wanted = CFDictionaryCreateMutableCopy(nil, 0, first) else { return nil }
        for other in found.dropFirst() { merge(wanted, other, nil) }
        var subscribed: Unmanaged<CFMutableDictionary>?
        guard let subscription = subscribe(nil, wanted, &subscribed, 0, nil)?.takeRetainedValue(), let channels = subscribed?.takeRetainedValue() else { return nil }
        return (subscription, channels)
    }

    /// Every channel of the report's groups on power, traffic and speeds, since the last time it was
    /// asked: a count as it is, a rate as its mean, and a set of states as the one held longest.
    func everything() -> [Metric] {
        if fullReport == nil {
            fullReport = Self.subscription(to: [("PMP", nil), ("GPU Stats", nil), ("CPU Stats", nil), ("Energy Model", nil), ("ANS2", nil)], copy, merge, subscribe)
        }
        guard let (subscription, channels) = fullReport, let now = sample(subscription, channels, nil)?.takeRetainedValue() else { return [] }
        defer { fullBefore = now }
        guard let before = fullBefore, let change = delta(before, now, nil)?.takeRetainedValue(),
              let list = (change as NSDictionary)["IOReportChannels"] as? [NSDictionary] else { return [] }
        var seen: Set<String> = []
        return list.compactMap { item in
            let channel = item as CFDictionary
            let parts = [group(channel), subgroup(channel), name(channel)].compactMap { $0?.takeUnretainedValue() as String? }.filter { !$0.isEmpty }
            let title = parts.joined(separator: " › ").lowercased()
            guard !title.contains("stack"), seen.insert(title).inserted else { return nil }
            let states = count(channel)
            if states > 0 {
                for unit in ["GB/s", "W"] { if let mean = average(channel, unit: unit), states > 1 { return Metric(.chip, title, "\(String(format: "%.2f", mean.0)) \(unit)") } }
                let times = (0..<states).map { max(0, residency(channel, $0)) }, total = times.reduce(0, +)
                guard total > 0, let longest = times.indices.max(by: { times[$0] < times[$1] }),
                      let state = stateName(channel, Int32(longest))?.takeUnretainedValue() as String? else { return nil }
                return Metric(.chip, title, "\(state.trimmingCharacters(in: .whitespaces)) \(Int(Double(times[longest]) / Double(total) * 100))%")
            }
            let value = whole(channel, 0)
            guard value != .min, value != 0 else { return nil }
            return Metric(.chip, title, "\(value.formatted()) \((unit(channel)?.takeUnretainedValue() as String?)?.trimmingCharacters(in: .whitespaces) ?? "")")
        }
    }

    func read(into machine: inout Machine) {
        guard let now = sample(subscription, channels, nil)?.takeRetainedValue() else { return }
        let at = ContinuousClock.now
        defer { before = (now, at) }
        guard let before, let change = delta(before.0, now, nil)?.takeRetainedValue(),
              let list = (change as NSDictionary)["IOReportChannels"] as? [NSDictionary] else { return }
        let elapsed = before.1.duration(to: at) / .seconds(1)
        guard elapsed > 0 else { return }
        var traffic: [String: (Double, Double)] = [:], cores: Double?
        for item in list {
            let channel = item as CFDictionary
            guard let name = name(channel)?.takeUnretainedValue() as String? else { continue }
            switch subgroup(channel)?.takeUnretainedValue() as String? {
            // How long the GPU was off, of the time it was in any state. The driver's own figure of its
            // load stays at 0 on an M6.
            case "GPU Performance States" where name == "GPUPH":
                let times = (0..<count(channel)).map { max(0, residency(channel, $0)) }, total = times.reduce(0, +)
                if total > 0 { machine.gpuLoad = 1 - Double(times[0]) / Double(total) }
            case "DCS BW": traffic[name] = average(channel, unit: "GB/s")
            case "Energy" where name.hasPrefix("EACC") || name.hasPrefix("PACC"):
                if let watts = average(channel, unit: "W") { cores = (cores ?? 0) + watts.0 }
            case nil, "":
                guard name == "GPU Energy" else { continue }
                let scale = switch (unit(channel)?.takeUnretainedValue() as String?)?.trimmingCharacters(in: .whitespaces) {
                case "nJ": 1e-9
                case "uJ": 1e-6
                case "mJ": 1e-3
                default: 0.0
                }
                if scale > 0 { machine.gpuPower = Double(whole(channel, 0)) * scale / elapsed }
            default: break
            }
        }
        machine.cpuPower = cores
        func flow(_ wanted: (String) -> Bool) -> Machine.Flow? {
            let reads = traffic.filter { wanted($0.key) && $0.key.hasSuffix(" RD") }, writes = traffic.filter { wanted($0.key) && $0.key.hasSuffix(" WR") }
            guard !reads.isEmpty || !writes.isEmpty else { return nil }
            return .init(read: reads.values.reduce(0) { $0 + $1.0 } * 1e9, write: writes.values.reduce(0) { $0 + $1.0 } * 1e9,
                         capped: (reads.values.map(\.1) + writes.values.map(\.1)).contains { $0 > 0.1 })
        }
        machine.gpuTraffic = flow { $0.hasPrefix("AGX") }
        machine.cpuTraffic = flow { $0.hasPrefix("EACC") || $0.hasPrefix("PACC") }
        machine.memoryTraffic = flow { $0.hasPrefix("AMCC") }
    }

    /// The mean of a channel that counts the time spent in bands of `unit`, each named by its top
    /// (" 12GB/s"), a band taken at its middle, the first at none; and the share of the time in the last band, whose
    /// top is no limit of what is counted there.
    private func average(_ channel: CFDictionary, unit: String) -> (Double, Double)? {
        var total = 0.0, sum = 0.0, last = 0.0, lower = 0.0
        for index in 0..<count(channel) {
            guard let label = stateName(channel, index)?.takeUnretainedValue() as String?,
                  let top = Double(label.trimmingCharacters(in: .whitespaces).replacing(unit, with: "")) else { return nil }
            let time = Double(residency(channel, index))
            total += time
            // An idle part stands in the first band all the time, and counts as none there.
            if index > 0 { sum += time * (lower + top) / 2 }
            last = time
            lower = top
        }
        // A part asleep the whole time counts none.
        return total > 0 ? (sum / total, last / total) : (0, 0)
    }
}
