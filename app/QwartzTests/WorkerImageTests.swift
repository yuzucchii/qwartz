import CoreGraphics
import Foundation
import Testing
import UniformTypeIdentifiers

@testable import Qwartz

/// PNG copies of images the worker's Pillow can't open (HEIC): their size, their cache folder, and damaged
/// copies.
struct WorkerImageTests {
    @Test func bigPhotosAreCappedForTheWorker() throws {
        let folder = try TestSupport.temporaryDirectory()
        let photo = folder.appending(path: "big.heic")
        try TestSupport.writeImage(width: 5000, height: 3000, to: photo, type: .heic)
        let copy = try WorkerImage.readable(photo.path, folder: folder.appending(path: "converted"))
        let size = try #require(WorkerImage.pixelSize(at: URL(filePath: copy)))
        #expect(max(size.width, size.height) == CGFloat(WorkerImage.maxSide) && size.width > size.height)
    }

    @Test func aDamagedCopyIsMadeAgain() throws {
        let folder = try TestSupport.temporaryDirectory()
        let photo = folder.appending(path: "IMG_0002.HEIC")
        try TestSupport.writeImage(width: 64, height: 48, to: photo, type: .heic)
        let converted = folder.appending(path: "converted")
        let first = try WorkerImage.readable(photo.path, folder: converted)
        try Data("half a png".utf8).write(to: URL(filePath: first))  // as if the app quit mid-write
        let second = try WorkerImage.readable(photo.path, folder: converted)
        #expect(WorkerImage.pixelSize(at: URL(filePath: second)) == CGSize(width: 64, height: 48))
    }

    @Test func oldCopiesArePruned() throws {
        let folder = try TestSupport.temporaryDirectory()
        let converted = folder.appending(path: "converted")
        try FileManager.default.createDirectory(at: converted, withIntermediateDirectories: true)
        let stale = converted.appending(path: "old-0123456789ab.png")
        let recent = converted.appending(path: "recent-0123456789ab.png")
        try Data().write(to: stale)
        try Data().write(to: recent)
        try FileManager.default.setAttributes(
            [.modificationDate: Date.now.addingTimeInterval(-40 * 86_400)], ofItemAtPath: stale.path)
        let photo = folder.appending(path: "IMG_0003.HEIC")
        try TestSupport.writeImage(width: 32, height: 32, to: photo, type: .heic)
        _ = try WorkerImage.readable(photo.path, folder: converted)
        #expect(!FileManager.default.fileExists(atPath: stale.path))
        #expect(FileManager.default.fileExists(atPath: recent.path))
    }

    @Test func aCopyInUseIsntPruned() throws {
        let folder = try TestSupport.temporaryDirectory()
        let converted = folder.appending(path: "converted")
        let first = folder.appending(path: "A.HEIC")
        let second = folder.appending(path: "B.HEIC")
        try TestSupport.writeImage(width: 32, height: 32, to: first, type: .heic)
        try TestSupport.writeImage(width: 32, height: 32, to: second, type: .heic)
        let old = try WorkerImage.readable(first.path, folder: converted)
        try FileManager.default.setAttributes([.modificationDate: Date.now.addingTimeInterval(-31 * 86_400)], ofItemAtPath: old)
        // One edit with both: A's month-old copy is reused, then B's conversion prunes the folder.
        let reused = try WorkerImage.readable(first.path, folder: converted)
        _ = try WorkerImage.readable(second.path, folder: converted)
        #expect(reused == old && FileManager.default.fileExists(atPath: reused))
    }

    @Test func aSymlinkedPhotoFollowsItsTarget() throws {
        let folder = try TestSupport.temporaryDirectory()
        let converted = folder.appending(path: "converted")
        let target = folder.appending(path: "IMG_0004.HEIC")
        let link = folder.appending(path: "link.HEIC")
        try TestSupport.writeImage(width: 64, height: 48, to: target, type: .heic)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)
        let first = try WorkerImage.readable(link.path, folder: converted)
        #expect(WorkerImage.pixelSize(at: URL(filePath: first)) == CGSize(width: 64, height: 48))
        try TestSupport.writeImage(width: 30, height: 40, to: target, type: .heic)
        try FileManager.default.setAttributes([.modificationDate: Date.now.addingTimeInterval(5)], ofItemAtPath: target.path)
        let second = try WorkerImage.readable(link.path, folder: converted)
        #expect(WorkerImage.pixelSize(at: URL(filePath: second)) == CGSize(width: 30, height: 40))
    }
}
