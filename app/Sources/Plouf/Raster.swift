import AppKit
import SwiftUI

/// A drawing the CPU makes: Core Graphics fills a bitmap in memory, which the window then shows as
/// a picture. SwiftUI's `Canvas` may draw with Metal, on the GPU the model answers with; this never
/// does. macOS still puts the windows together on the GPU, as for any app. It draws only as
/// `key`, its size or the appearance changes.
struct Raster<Key: Equatable>: NSViewRepresentable {
    let key: Key
    /// Draws in a context whose origin is at the top, `y` down.
    let draw: (CGContext, CGSize) -> Void

    func makeNSView(context: Context) -> RasterView { RasterView() }

    func updateNSView(_ view: RasterView, context: Context) {
        view.paint = draw
        if view.key as? Key != key {
            view.key = key
            view.needsLayout = true
        }
    }
}

final class RasterView: NSView {
    var paint: ((CGContext, CGSize) -> Void)?
    var key: Any?

    init() {
        super.init(frame: .zero)
        wantsLayer = true
        layerContentsRedrawPolicy = .never
        layer?.contentsGravity = .topLeft
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError() }

    override var isFlipped: Bool { true }
    override var wantsUpdateLayer: Bool { true }
    override func updateLayer() {}
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
    override func viewDidChangeEffectiveAppearance() { needsLayout = true }
    override func viewDidChangeBackingProperties() { needsLayout = true }

    override func layout() {
        super.layout()
        let scale = window?.backingScaleFactor ?? 2, size = bounds.size
        let width = Int((size.width * scale).rounded(.up)), height = Int((size.height * scale).rounded(.up))
        guard width > 0, height > 0, let space = CGColorSpace(name: CGColorSpace.displayP3),
              let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        else { return }
        context.translateBy(x: 0, y: CGFloat(height))
        context.scaleBy(x: scale, y: -scale)
        effectiveAppearance.performAsCurrentDrawingAppearance { paint?(context, size) }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        layer?.contentsScale = scale
        layer?.contents = context.makeImage()
        CATransaction.commit()
    }
}

extension CGContext {
    /// Fills `rect` with `color`, its corners rounded by `corner`.
    func fill(_ rect: CGRect, _ color: Color, corner: CGFloat = 0) {
        guard rect.width > 0, rect.height > 0 else { return }
        setFillColor(NSColor(color).cgColor)
        if corner > 0 {
            addPath(CGPath(roundedRect: rect, cornerWidth: min(corner, rect.width / 2), cornerHeight: min(corner, rect.height / 2), transform: nil))
            fillPath()
        } else {
            fill(rect)
        }
    }
}
