import SwiftUI

/// The image being edited, with the mask painted over it in translucent red. Strokes are stored in 0…1
/// image coordinates (EditModel), so the mask doesn't depend on the window size.
struct MaskCanvas: View {
    @Environment(AppModel.self) private var app
    let image: NSImage
    /// False when the model can't use masks: the image is shown without painting.
    var paintable: Bool
    @State private var dragging = false

    var body: some View {
        let form = app.edit
        GeometryReader { geometry in
            let rect = Self.fitted(image.size, in: geometry.size)
            ZStack {
                Image(nsImage: image)
                    .resizable()
                    .interpolation(.high)
                    .background { Checkerboard() }
                Canvas { context, size in
                    context.drawLayer { layer in
                        for stroke in form.strokes {
                            draw(stroke, in: &layer, size: size)
                        }
                    }
                }
                .opacity(0.45)
                .allowsHitTesting(false)
            }
            .frame(width: rect.width, height: rect.height)
            .contentShape(Rectangle())
            .gesture(paintGesture(size: rect.size), including: paintable ? .all : .none)
            .position(x: rect.midX, y: rect.midY)
        }
        .shadow(color: .black.opacity(0.15), radius: 6, y: 2)
    }

    private func paintGesture(size: CGSize) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { value in
                let point = CGPoint(x: value.location.x / size.width, y: value.location.y / size.height)
                if dragging {
                    app.edit.extendStroke(to: point)
                } else {
                    dragging = true
                    app.edit.beginStroke(at: point)
                }
            }
            .onEnded { _ in dragging = false }
    }

    private func draw(_ stroke: MaskStroke, in layer: inout GraphicsContext, size: CGSize) {
        layer.blendMode = stroke.erases ? .clear : .normal
        let width = stroke.width * size.width
        let points = stroke.points.map { CGPoint(x: $0.x * size.width, y: $0.y * size.height) }
        if points.count == 1, let center = points.first {
            let dot = CGRect(x: center.x - width / 2, y: center.y - width / 2, width: width, height: width)
            layer.fill(Path(ellipseIn: dot), with: .color(.red))
        } else {
            var path = Path()
            path.addLines(points)
            layer.stroke(path, with: .color(.red), style: StrokeStyle(lineWidth: width, lineCap: .round, lineJoin: .round))
        }
    }

    /// The largest rect with the image's aspect ratio that fits, centred.
    static func fitted(_ imageSize: CGSize, in space: CGSize) -> CGRect {
        guard imageSize.width > 0, imageSize.height > 0, space.width > 0, space.height > 0 else { return .zero }
        let scale = min(space.width / imageSize.width, space.height / imageSize.height)
        let size = CGSize(width: imageSize.width * scale, height: imageSize.height * scale)
        return CGRect(x: (space.width - size.width) / 2, y: (space.height - size.height) / 2, width: size.width, height: size.height)
    }
}
