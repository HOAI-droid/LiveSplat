// autoreleasepool exists only with the Objective-C runtime (Apple platforms);
// on Linux the body simply runs.

import Foundation

@inline(__always)
func drainingPool<Result>(_ body: () throws -> Result) rethrows -> Result {
    #if canImport(ObjectiveC)
    return try autoreleasepool(invoking: body)
    #else
    return try body()
    #endif
}
