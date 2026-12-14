import Darwin
import Foundation

/// One reading of the Mac's resources. Memory figures follow Activity Monitor's definitions.
struct SystemSnapshot: Sendable, Equatable {
    enum Pressure: String, Sendable {
        case normal, warning, critical
    }

    var memoryTotal: UInt64
    /// App memory + wired + compressed, as Activity Monitor's "Memory Used".
    var memoryUsed: UInt64
    var memoryCompressed: UInt64
    var swapUsed: UInt64
    var pressure: Pressure
    /// Share of all CPU time that was busy since the previous sample (0…1), nil on the first sample.
    var cpuUsage: Double?
    var thermal: ProcessInfo.ThermalState
    /// The image worker process's physical footprint (what Activity Monitor shows as its Memory).
    var workerFootprint: UInt64?
    /// The chat worker's, when it runs.
    var chatFootprint: UInt64? = nil
}

/// Reads system statistics with Mach and sysctl calls. Cheap enough to run every couple of seconds.
struct SystemSampler {
    private let host = mach_host_self()
    private var previousTicks: (busy: UInt64, total: UInt64)?

    mutating func sample(workerPID: Int32?, chatPID: Int32? = nil) -> SystemSnapshot {
        let memory = memoryCounts()
        return SystemSnapshot(
            memoryTotal: ProcessInfo.processInfo.physicalMemory,
            memoryUsed: memory.used,
            memoryCompressed: memory.compressed,
            swapUsed: Self.swapUsed(),
            pressure: Self.pressure(),
            cpuUsage: cpuUsage(),
            thermal: ProcessInfo.processInfo.thermalState,
            workerFootprint: workerPID.flatMap(Self.footprint(of:)),
            chatFootprint: chatPID.flatMap(Self.footprint(of:))
        )
    }

    private func memoryCounts() -> (used: UInt64, compressed: UInt64) {
        var pageSize: vm_size_t = 0
        guard host_page_size(host, &pageSize) == KERN_SUCCESS else { return (0, 0) }
        var stats = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.stride / MemoryLayout<integer_t>.stride)
        let result = withUnsafeMutablePointer(to: &stats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return (0, 0) }
        let page = UInt64(pageSize)
        let app = UInt64(stats.internal_page_count) - min(UInt64(stats.purgeable_count), UInt64(stats.internal_page_count))
        let wired = UInt64(stats.wire_count)
        let compressed = UInt64(stats.compressor_page_count)
        return ((app + wired + compressed) * page, compressed * page)
    }

    private mutating func cpuUsage() -> Double? {
        var info = host_cpu_load_info()
        var count = mach_msg_type_number_t(MemoryLayout<host_cpu_load_info>.stride / MemoryLayout<integer_t>.stride)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics(host, HOST_CPU_LOAD_INFO, $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        let user = UInt64(info.cpu_ticks.0), system = UInt64(info.cpu_ticks.1)
        let idle = UInt64(info.cpu_ticks.2), nice = UInt64(info.cpu_ticks.3)
        let busy = user + system + nice
        let total = busy + idle
        defer { previousTicks = (busy, total) }
        guard let previous = previousTicks, total > previous.total else { return nil }
        return Double(busy &- previous.busy) / Double(total - previous.total)
    }

    private static func swapUsed() -> UInt64 {
        var usage = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        guard sysctlbyname("vm.swapusage", &usage, &size, nil, 0) == 0 else { return 0 }
        return usage.xsu_used
    }

    private static func pressure() -> SystemSnapshot.Pressure {
        var level: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0 else { return .normal }
        switch level {
        case 4...: return .critical
        case 2...: return .warning
        default: return .normal
        }
    }

    static func footprint(of pid: Int32) -> UInt64? {
        var info = rusage_info_v4()
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(pid, RUSAGE_INFO_V4, $0)
            }
        }
        return result == 0 ? info.ri_phys_footprint : nil
    }
}

/// Memory as Activity Monitor shows it: binary gigabytes, labelled "GB", one decimal.
enum MemoryText {
    static func bytes(_ bytes: Double) -> String {
        (bytes / 1_073_741_824).formatted(.number.precision(.fractionLength(1))) + " GB"
    }

    /// The worker's `*_gb` fields are decimal gigabytes (PROTOCOL.md).
    static func worker(gb: Double) -> String { bytes(gb * 1e9) }

    /// A download or folder size in decimal units, as Hugging Face and Finder show them: "6.0 GB", "200 KB".
    static func disk(_ bytes: Int64) -> String {
        bytes.formatted(.byteCount(style: .file, spellsOutZero: false))
    }

    /// A download size in decimal gigabytes with one decimal, as the Chat screen's offers write it: "6.0 GB".
    static func gigabytes(_ bytes: Int64) -> String {
        (Double(bytes) / 1e9).formatted(.number.precision(.fractionLength(1))) + " GB"
    }

    /// "4.1 of 6.0 GB": both in the larger number's unit, with one decimal.
    static func disk(_ done: Int64, of total: Int64) -> String {
        let gigabytes = Double(max(done, total)) >= 1e9
        let scale = gigabytes ? 1e9 : 1e6
        let format = FloatingPointFormatStyle<Double>.number.precision(.fractionLength(gigabytes ? 1 : 0))
        return "\((Double(done) / scale).formatted(format)) of \((Double(total) / scale).formatted(format)) \(gigabytes ? "GB" : "MB")"
    }
}

extension ProcessInfo.ThermalState {
    var label: String {
        switch self {
        case .nominal: "Nominal"
        case .fair: "Fair"
        case .serious: "Serious"
        case .critical: "Critical"
        @unknown default: "Unknown"
        }
    }
}
