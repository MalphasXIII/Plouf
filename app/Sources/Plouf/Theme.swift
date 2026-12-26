import SwiftUI

/// The app's look: white, grays, black and one gold, after btop: panels whose title sits in their
/// border, meters of small squares, graphs of dots, figures in a terminal's type.
enum Theme {
    /// The ground panels and pages stand on.
    static let ground = Color(nsColor: dynamic(light: (1, 1, 1), dark: (0.055, 0.055, 0.06)))
    /// Gold for text and lines: dark enough on white to read.
    static let gold = Color(nsColor: goldColor)
    /// Gold for fills: brighter, as nothing is read in it.
    static let fill = Color(nsColor: dynamic(light: (0.80, 0.60, 0.14), dark: (0.93, 0.75, 0.30)))
    /// The lighter gold beside `fill`, for a second share of one thing.
    static let pale = Color(nsColor: dynamic(light: (0.91, 0.79, 0.47), dark: (0.62, 0.49, 0.20)))
    static let ink = Color.primary
    static let gray = Color(nsColor: dynamic(light: (0.45, 0.45, 0.47), dark: (0.62, 0.62, 0.64)))
    static let silver = Color(nsColor: dynamic(light: (0.70, 0.70, 0.72), dark: (0.40, 0.40, 0.42)))
    /// A square, or a dot, with nothing in it.
    static let empty = Color(nsColor: dynamic(light: (0.905, 0.905, 0.915), dark: (0.17, 0.17, 0.18)))
    static let line = Color(nsColor: dynamic(light: (0.80, 0.80, 0.82), dark: (0.29, 0.29, 0.31)))

    static let goldColor = dynamic(light: (0.58, 0.42, 0.03), dark: (0.93, 0.75, 0.30))

    static func dynamic(light: (CGFloat, CGFloat, CGFloat), dark: (CGFloat, CGFloat, CGFloat)) -> NSColor {
        NSColor(name: nil) { appearance in
            let (r, g, b) = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? dark : light
            return NSColor(displayP3Red: r, green: g, blue: b, alpha: 1)
        }
    }
}

extension View {
    /// The app's tint, which a hosting view of its own does not take from around it.
    func ploufLook() -> some View { tint(Theme.gold) }
}

/// The button of what to do next: gold, its words white on white's gold and black on black's.
struct GoldButton: ButtonStyle {
    @Environment(\.isEnabled) private var enabled
    @Environment(\.colorScheme) private var scheme
    @Environment(\.controlSize) private var size

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .fontWeight(.medium)
            .foregroundStyle(scheme == .dark ? Color.black : .white)
            .padding(.horizontal, size == .large ? 14 : 10)
            .frame(minHeight: size == .large ? 28 : 22)
            .background(Theme.gold.opacity(configuration.isPressed ? 0.8 : 1), in: .rect(cornerRadius: 6))
            .opacity(enabled ? 1 : 0.35)
            .contentShape(.rect)
    }
}

extension ButtonStyle where Self == GoldButton {
    static var gold: GoldButton { GoldButton() }
}

/// A box whose title sits in its border, with the figure that sums it up at the other end.
struct Panel<Content: View>: View {
    let title: String
    var detail: String?
    var help = ""
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 8) { content }
            .padding(.horizontal, 12)
            .padding(.top, 16)
            .padding(.bottom, 12)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .overlay { RoundedRectangle(cornerRadius: 7).strokeBorder(Theme.line) }
            .overlay(alignment: .topLeading) {
                Text(title).font(.callout.weight(.semibold)).foregroundStyle(Theme.gold)
                    .padding(.horizontal, 5).background(Theme.ground).offset(x: 10, y: -8)
                    .help(help)
                    .accessibilityAddTraits(.isHeader)
            }
            .overlay(alignment: .topTrailing) {
                if let detail {
                    Text(detail).font(.subheadline).fontDesign(.monospaced).foregroundStyle(.secondary).lineLimit(1)
                        .padding(.horizontal, 5).background(Theme.ground).offset(x: -10, y: -8)
                }
            }
            .padding(.top, 8)
    }
}

/// A line of small squares, filled as far as `fraction`: gray at its start, gold at its end.
struct SquareMeter: View {
    let fraction: Double?
    var height: CGFloat = 8
    var label = ""

    var body: some View {
        let share = min(1, max(0, fraction ?? 0))
        Raster(key: share) { context, size in
            let step = height + 2, count = max(1, Int((size.width + 2) / step))
            // Anything at all fills one square.
            let filled = share > 0 ? max(1, Int((share * Double(count)).rounded())) : 0
            for index in 0..<count {
                let square = CGRect(x: CGFloat(index) * step, y: (size.height - height) / 2, width: height, height: height)
                context.fill(square, index < filled ? Theme.silver : Theme.empty, corner: 1.5)
                if index < filled { context.fill(square, Theme.fill.opacity(Double(index + 1) / Double(count) * 0.8 + 0.2), corner: 1.5) }
            }
        }
        .frame(height: height)
        .accessibilityElement()
        .accessibilityLabel(label)
        .accessibilityValue(fraction.map { "\(Int($0 * 100)) percent" } ?? "Unknown")
    }
}

/// One share of what a `SquareMap` shows.
struct SquarePart: Identifiable {
    let name: String
    let value: Double
    let color: Color
    var help = ""
    var id: String { name }
}

/// A field of small squares, each an equal piece of `total`, in the colors of the parts that hold
/// them; the rest is empty.
struct SquareMap: View {
    let parts: [SquarePart]
    let total: Double
    var rows = 6
    var side: CGFloat = 9

    var body: some View {
        Raster(key: parts.map(\.value) + [total]) { context, size in
            let step = side + 2, columns = max(1, Int((size.width + 2) / step))
            let owners = Self.owners(parts.map(\.value), total: total, cells: columns * rows)
            for (cell, owner) in owners.enumerated() {
                let square = CGRect(x: CGFloat(cell / rows) * step, y: CGFloat(cell % rows) * step, width: side, height: side)
                context.fill(square, owner.map { parts[$0].color } ?? Theme.empty, corner: 1.5)
            }
        }
        .frame(height: CGFloat(rows) * (side + 2) - 2)
        .accessibilityHidden(true)
    }

    /// Which part holds each of `cells` equal pieces of `total`; nil for what none does. A part
    /// too small for a piece still shows one, while there is room.
    static func owners(_ values: [Double], total: Double, cells: Int) -> [Int?] {
        guard total > 0, cells > 0 else { return Array(repeating: nil, count: max(0, cells)) }
        var owners: [Int?] = [], sum = 0.0
        for (index, value) in values.enumerated() where value > 0 {
            sum += value
            let end = min(cells, max(owners.count + 1, Int((sum / total * Double(cells)).rounded())))
            while owners.count < end { owners.append(index) }
        }
        return owners + Array(repeating: nil, count: cells - owners.count)
    }
}

/// The names, colors and figures of a `SquareMap`'s parts.
struct SquareLegend: View {
    let parts: [SquarePart]
    let format: (Double) -> String
    var columns = 2

    var body: some View {
        LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 14), count: columns), alignment: .leading, spacing: 3) {
            ForEach(parts) { part in
                HStack(spacing: 6) {
                    RoundedRectangle(cornerRadius: 1.5).fill(part.color).frame(width: 8, height: 8)
                    Text(part.name).foregroundStyle(.secondary)
                    Spacer(minLength: 4)
                    Text(format(part.value)).fontDesign(.monospaced)
                }
                .font(.subheadline)
                .lineLimit(1)
                .help(part.help)
                .accessibilityElement(children: .combine)
            }
        }
    }
}

/// A graph of dots, the latest at its end, columns filled from the foot; no column where there was
/// nothing to measure.
struct DotGraph: View {
    let values: [Double?]
    /// What the top stands for; the most shown where nil.
    var ceiling: Double?
    var color = Theme.fill
    var pitch: CGFloat = 4

    var body: some View {
        Raster(key: values + [ceiling]) { context, size in
            let columns = max(1, Int(size.width / pitch)), rows = max(1, Int(size.height / pitch))
            let shown = Array(values.suffix(columns))
            let top = ceiling ?? max(shown.compactMap { $0 }.max() ?? 1, 0.001)
            let dot = pitch - 1.4
            var bright: [CGRect] = [], dim: [CGRect] = []
            for (index, value) in shown.enumerated() {
                guard let value else { continue }
                let x = size.width - CGFloat(shown.count - index) * pitch
                // Measured, and nothing: not the same as not measured.
                if value <= 0 { context.fill(CGRect(x: x, y: size.height - pitch, width: dot, height: dot), Theme.silver, corner: dot / 2) }
                let filled = value > 0 ? max(1, Int((min(1, value / top) * Double(rows)).rounded())) : 0
                for row in 0..<filled {
                    let rect = CGRect(x: x, y: size.height - CGFloat(row + 1) * pitch, width: dot, height: dot)
                    if row >= filled - 2 { bright.append(rect) } else { dim.append(rect) }
                }
            }
            for (dots, shade) in [(dim, color.opacity(0.45)), (bright, color)] {
                context.setFillColor(NSColor(shade).cgColor)
                for rect in dots { context.addEllipse(in: rect) }
                context.fillPath()
            }
            context.fill(CGRect(x: 0, y: size.height - 1, width: size.width, height: 1), Theme.empty)
        }
        .accessibilityHidden(true)
    }
}
