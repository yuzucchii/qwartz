import AppKit
import SwiftUI

/// An image fitted to the space, with a checkerboard behind transparent areas.
struct CheckeredImage: View {
    let image: NSImage

    var body: some View {
        Image(nsImage: image)
            .resizable()
            .interpolation(.high)
            .scaledToFit()
            .background { Checkerboard() }
            .shadow(color: .black.opacity(0.15), radius: 6, y: 2)
    }
}

struct Checkerboard: View {
    var square: CGFloat = 10

    var body: some View {
        Canvas { context, size in
            context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Color(white: 0.92)))
            let columns = Int((size.width / square).rounded(.up))
            let rows = Int((size.height / square).rounded(.up))
            var dark = Path()
            for row in 0..<rows {
                for column in 0..<columns where (row + column).isMultiple(of: 2) {
                    dark.addRect(CGRect(x: CGFloat(column) * square, y: CGFloat(row) * square, width: square, height: square))
                }
            }
            context.fill(dark, with: .color(Color(white: 0.78)))
        }
    }
}

/// A finished image with its actions: drag out, Copy, Reveal in Finder, Use as Init Image.
struct ResultImage: View {
    @Environment(AppModel.self) private var app
    let result: JobQueue.Result
    let image: NSImage

    var body: some View {
        VStack(spacing: 8) {
            CheckeredImage(image: image)
                .onDrag { NSItemProvider(contentsOf: result.url) ?? NSItemProvider() }
                .contextMenu { actions }
            HStack(spacing: 12) {
                Text(caption).font(.caption).foregroundStyle(.secondary).lineLimit(1).textSelection(.enabled)
                Spacer()
                actions
            }
            .buttonStyle(.borderless)
            .controlSize(.small)
        }
    }

    @ViewBuilder private var actions: some View {
        Button("Copy", systemImage: "doc.on.doc") { copy() }
        Button("Reveal in Finder", systemImage: "folder") {
            NSWorkspace.shared.activateFileViewerSelecting([result.url])
        }
        if app.model(app.generate.modelKey)?.supportsImageToImage == true {
            Button("Use as Init Image", systemImage: "photo.on.rectangle") {
                app.generate.initImage = result.url
            }
        }
    }

    private var caption: String {
        let params = result.job.params
        var parts = [result.job.model.label, "seed \(params.seed)", "\(params.width) × \(params.height)"]
        parts.append("\(result.seconds.formatted(.number.precision(.fractionLength(1)))) s")
        if let peak = result.peakMemoryGB {
            parts.append("peak \(MemoryText.worker(gb: peak))")
        }
        return parts.joined(separator: " · ")
    }

    private func copy() {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.writeObjects([result.url as NSURL, image])
    }
}
