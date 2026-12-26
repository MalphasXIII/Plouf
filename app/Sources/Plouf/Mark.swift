import AppKit
import SwiftUI

/// Plouf's mark in one color, for small sizes: the app icon's diver (app/AppIcon.icon/Assets/mark.svg)
/// on a coarser grid, head first into the water. `spread` is how much of the diver shows, from 0,
/// the water alone, to 1, the icon's pose; the mark keeps its place and size at every spread.
struct PloufMark: Shape {
    var spread = 1.0

    var animatableData: Double {
        get { spread }
        set { spread = newValue }
    }

    /// The grid: `w` is water, `#` the diver and `o` a drop.
    private static let grid = """
        .......##.................
        ........##................
        .........##...............
        ..###....##...............
        .####....##.........#.#...
        ....##...###........###...
        ....##....####.....###....
        .....##########...###.....
        .....###########.###......
        ......##########.##.......
        .........#######.##.......
        ..........######.##.......
        ...........######.........
        ...........#####......o...
        .....o......###.####......
        ............##.######..o..
        .......ww....#.######.....
        ........ww.....######.w...
        ..www....www....####.ww...
        .wwwww..wwwwww.....www.ww.
        ww...wwww....wwwwwww.wwwww
        ......ww......www.....ww..
        """.split(separator: "\n").map(Array.init)
    private static let columns = 26

    func path(in rect: CGRect) -> Path {
        let grid = Self.grid
        let side = min(rect.width / CGFloat(Self.columns), rect.height / CGFloat(grid.count))
        let left = rect.midX - side * CGFloat(Self.columns) / 2, top = rect.midY - side * CGFloat(grid.count) / 2
        // The diver shows from the head up; the drops come last.
        let hidden = Int((Double(grid.count) * (1 - min(max(spread, 0), 1))).rounded())
        return Path { path in
            for (y, row) in grid.enumerated() {
                var x = 0
                while x < row.count {
                    let start = x
                    while x < row.count, row[x] == "w" || (row[x] == "#" && y >= hidden) || (row[x] == "o" && spread > 0.9) { x += 1 }
                    // A run of cells is one rectangle, so that no seam shows between them.
                    if x > start {
                        path.addRect(CGRect(x: left + side * CGFloat(start), y: top + side * CGFloat(y),
                                            width: side * CGFloat(x - start), height: side * 1.02))
                    }
                    x = max(x, start + 1)
                }
            }
        }
    }

    /// The mark as the menu bar shows the app: in the menu bar's own color, faint until a model
    /// serves.
    static func menuBarImage(serving: Bool) -> NSImage {
        let image = NSImage(size: NSSize(width: 20, height: 16), flipped: true) { rect in
            NSColor.black.withAlphaComponent(serving ? 1 : 0.45).setFill()
            NSBezierPath(cgPath: PloufMark().path(in: rect.insetBy(dx: 1, dy: 1)).cgPath).fill()
            return true
        }
        image.isTemplate = true
        return image
    }
}

extension ShapeStyle where Self == Color {
    /// The mark's color: the icon's gold, deepened on a light ground so that it stands out there.
    static var plouf: Color {
        Theme.gold
    }
}

/// What the server does, as the mark shows it (`StatusMark`).
enum MarkLook: Equatable {
    case off, loading, on, asleep, failed
}

/// The server's state in the mark, in a slot of its own size: the water alone, grey, while nothing
/// runs; the diver coming and going while a model starts, or while the engine starts again
/// after failing; whole, in the icon's color, while one serves; faint while it sleeps; a warning
/// sign when it failed. It moves only then, never while the model answers. The words beside it say
/// what it shows.
struct StatusMark: View {
    let look: MarkLook
    /// When the model began to start, where the slide starts lined up.
    let since: Date
    var size: CGFloat = 14
    /// The look it shows, which follows `look` on an animation of its own.
    @State private var shown: MarkLook

    init(look: MarkLook, since: Date, size: CGFloat = 14) {
        self.look = look
        self.since = since
        self.size = size
        _shown = State(initialValue: look)
    }

    var body: some View {
        Group {
            if shown == .failed {
                Image(systemName: "exclamationmark.triangle.fill")
                    .symbolRenderingMode(.multicolor)
                    .font(.system(size: size - 1))
            } else {
                TimelineView(.animation(minimumInterval: 1.0 / 30, paused: shown != .loading || Motion.reduced)) { context in
                    let spread = spread(at: context.date)
                    ZStack {
                        PloufMark(spread: spread)
                            .fill(shown == .off ? HierarchicalShapeStyle.tertiary : .secondary)
                            .opacity(shown == .on || shown == .asleep ? 0 : 1)
                        PloufMark(spread: spread)
                            .fill(.plouf)
                            .opacity(shown == .on ? 1 : shown == .asleep ? 0.4 : 0)
                    }
                    .frame(width: size, height: size)
                }
            }
        }
        .frame(width: size + 2, height: size + 2)
        // Its pose and color change on an animation of their own in the update after the one
        // that changes its look, where its place changes with the views beside it, as they do:
        // animated in that same update, the mark moved on its look's animation, and trailed the
        // composer's words as a switch moved them, over their first letter. Its own animation, not
        // one around it, so that a pose changes as smoothly where what is around it changes at
        // once, as the Server's control bar does.
        .animation(Motion.glide ?? Motion.quick, value: shown)
        .onChange(of: look) { _, look in shown = look }
        .accessibilityHidden(true)
    }

    /// How much of the diver shows at `date`: there and back every 1.6 s while loading, whole while
    /// serving, the water alone otherwise; whole throughout with Reduce Motion.
    private func spread(at date: Date) -> Double {
        if Motion.reduced { return 1 }
        switch shown {
        case .loading:
            let wave = sin(Double.pi * date.timeIntervalSince(since) / 1.6)
            return wave * wave
        case .on, .asleep: return 1
        case .off, .failed: return 0
        }
    }
}
