#pragma once
#import <Foundation/Foundation.h>
#include <wx/string.h>

namespace dewarper::gui {
inline NSString *nativeText(const wxString &text) {
    const auto utf8 = text.utf8_str();
    return [[[NSString alloc] initWithBytes:utf8.data()
                                     length:utf8.length()
                                   encoding:NSUTF8StringEncoding] autorelease];
}
inline wxString wxText(NSString *text) {
    return text ? wxString::FromUTF8([text UTF8String],
                                     [text lengthOfBytesUsingEncoding:NSUTF8StringEncoding])
                : wxString{};
}
} // namespace dewarper::gui
