import AppKit
import SwiftUI

/// Plouf's mark, as the app icon draws it (app/AppIcon.icon/Assets/mark.svg): someone falling
/// backwards into the water, limbs in the air. `spread` is how far the fall has come, from 0, the
/// water alone, to 1, the icon's pose; the mark keeps its place and size at every spread.
struct PloufMark: Shape {
    var spread = 1.0

    var animatableData: Double {
        get { spread }
        set { spread = newValue }
    }

    // On the icon's 1024-point canvas, drawn in strokes with round ends.
    private static let water = Path { path in
        path.move(to: CGPoint(x: 150, y: 836))
        path.addCurve(to: CGPoint(x: 350, y: 836), control1: CGPoint(x: 216, y: 792), control2: CGPoint(x: 284, y: 792))
        path.addCurve(to: CGPoint(x: 512, y: 836), control1: CGPoint(x: 404, y: 872), control2: CGPoint(x: 460, y: 872))
        path.addCurve(to: CGPoint(x: 674, y: 836), control1: CGPoint(x: 564, y: 800), control2: CGPoint(x: 620, y: 800))
        path.addCurve(to: CGPoint(x: 874, y: 836), control1: CGPoint(x: 740, y: 880), control2: CGPoint(x: 808, y: 880))
    }.strokedPath(line(64))

    /// The one who falls: the head, the body, two legs and two arms.
    private static let figure: Path = {
        var figure = Path(ellipseIn: CGRect(x: 598, y: 176, width: 148, height: 148))
        for (width, points) in [
            (92, [(604, 384), (506, 584)]),
            (60, [(502, 590), (352, 492), (300, 322)]), (60, [(502, 594), (300, 596), (186, 486)]),
            (54, [(604, 384), (470, 316), (436, 190)]), (54, [(608, 390), (742, 456), (838, 384)]),
        ] as [(CGFloat, [(Double, Double)])] {
            let limb = Path { $0.addLines(points.map { CGPoint(x: $0.0, y: $0.1) }) }
            figure = figure.union(limb.strokedPath(line(width)))
        }
        return figure
    }()

    /// What the fall throws up, on each side.
    private static let spray: Path = {
        let curls = Path { path in
            path.move(to: CGPoint(x: 356, y: 742))
            path.addCurve(to: CGPoint(x: 300, y: 698), control1: CGPoint(x: 340, y: 716), control2: CGPoint(x: 322, y: 704))
            path.move(to: CGPoint(x: 660, y: 742))
            path.addCurve(to: CGPoint(x: 744, y: 664), control1: CGPoint(x: 676, y: 700), control2: CGPoint(x: 704, y: 676))
        }
        return curls.strokedPath(line(50))
            .union(Path(ellipseIn: CGRect(x: 164, y: 674, width: 64, height: 64)))
            .union(Path(ellipseIn: CGRect(x: 796, y: 658, width: 64, height: 64)))
    }()

    /// The icon's pose, by which the mark is placed.
    private static let bounds = CGRect(x: 118, y: 163, width: 788, height: 738)

    private static func line(_ width: CGFloat) -> StrokeStyle { StrokeStyle(lineWidth: width, lineCap: .round, lineJoin: .round) }

    /// `path` at `size` of its own, from `anchor`.
    private static func grown(_ path: Path, to size: CGFloat, from anchor: CGPoint) -> Path {
        path.applying(CGAffineTransform(translationX: anchor.x, y: anchor.y).scaledBy(x: size, y: size)
            .translatedBy(x: -anchor.x, y: -anchor.y))
    }

    func path(in rect: CGRect) -> Path {
        var mark = Self.water
        // The figure comes first, and the spray as it lands.
        let fall = min(max(spread / 0.75, 0), 1), splash = min(max((spread - 0.6) / 0.4, 0), 1)
        if fall > 0 { mark = mark.union(Self.grown(Self.figure, to: fall, from: CGPoint(x: 506, y: 620))) }
        if splash > 0 { mark = mark.union(Self.grown(Self.spray, to: splash, from: CGPoint(x: 512, y: 800))) }
        // Placed as the icon's pose fits rect, centred.
        let bounds = Self.bounds
        let scale = min(rect.width / bounds.width, rect.height / bounds.height)
        return mark.applying(CGAffineTransform(translationX: -bounds.midX, y: -bounds.midY)
            .concatenating(CGAffineTransform(scaleX: scale, y: scale))
            .concatenating(CGAffineTransform(translationX: rect.midX, y: rect.midY)))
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
/// runs; the figure coming and going while a model starts, or while the engine starts again
/// after failing; fallen, in the icon's color, while one serves; faint while it sleeps; a warning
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

    /// How far the fall has come at `date`: there and back every 1.6 s while loading, done while
    /// serving, the water alone otherwise; done throughout with Reduce Motion.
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
