#include "accessible_items.hpp"
#include "macos_text.hpp"
#import <AppKit/AppKit.h>
#import <objc/runtime.h>

using dewarper::gui::AccessibleItem;
using dewarper::gui::AccessibleItems;
using dewarper::gui::AccessibleSelection;
using dewarper::gui::nativeText;
using dewarper::gui::wxText;

@interface DewarperAccessibleItems : NSAccessibilityElement
- (instancetype)initWithItems:(std::weak_ptr<AccessibleItems>)items
                        index:(NSInteger)index
                     identity:(wxString)identity;
- (void)notifyFocus;
@end

@implementation DewarperAccessibleItems {
    std::weak_ptr<AccessibleItems> items_;
    NSInteger index_;
    wxString identity_;
    NSMutableArray *children_;
    wxString announced_focus_;
}
- (instancetype)initWithItems:(std::weak_ptr<AccessibleItems>)items
                        index:(NSInteger)index
                     identity:(wxString)identity {
    if ((self = [super init])) {
        items_ = std::move(items);
        index_ = index;
        identity_ = std::move(identity);
        children_ = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc {
    [children_ release];
    [super dealloc];
}
- (std::optional<AccessibleItem>)item {
    const auto items = items_.lock();
    const auto value = items && index_ >= 0 ? items->get(index_) : std::nullopt;
    return value && value->identity == identity_ ? value : std::nullopt;
}
- (BOOL)isAccessibilityElement {
    return YES;
}
- (NSString *)accessibilityRole {
    const auto items = items_.lock();
    if (index_ < 0)
        return items && items->list ? NSAccessibilityListRole : NSAccessibilityGroupRole;
    return items && items->list ? NSAccessibilityRowRole : NSAccessibilityHandleRole;
}
- (NSString *)accessibilityLabel {
    if (index_ < 0) {
        const auto items = items_.lock();
        return items ? nativeText(items->name) : @"";
    }
    const auto item = [self item];
    return item ? nativeText(item->name) : @"";
}
- (id)accessibilityValue {
    const auto item = [self item];
    return item ? nativeText(item->value) : nil;
}
- (BOOL)isAccessibilityEnabled {
    const auto items = items_.lock();
    if (index_ < 0)
        return items && items->window && items->window->IsEnabled();
    const auto item = [self item];
    return item && item->enabled;
}
- (BOOL)isAccessibilitySelected {
    const auto item = [self item];
    return item && item->selected;
}
- (BOOL)isAccessibilityFocused {
    const auto items = items_.lock();
    const auto item = [self item];
    return items && items->window && items->window->HasFocus() &&
           (index_ < 0 || (item && item->focused));
}
- (BOOL)select:(AccessibleSelection)selection {
    const auto items = items_.lock();
    return items && index_ >= 0 && items->activate(index_, identity_, selection);
}
- (BOOL)accessibilityPerformPress {
    return [self select:AccessibleSelection::Replace];
}
- (BOOL)accessibilityPerformShowMenu {
    return index_ >= 0 && dewarper::gui::queueAccessibleMenu(items_.lock(), index_, identity_);
}
- (void)setAccessibilitySelected:(BOOL)selected {
    [self select:selected ? AccessibleSelection::Add : AccessibleSelection::Remove];
}
- (void)setAccessibilityFocused:(BOOL)focused {
    if (focused)
        [self select:AccessibleSelection::Focus];
}
- (void)setAccessibilityValue:(id)value {
    const auto items = items_.lock();
    if (items && index_ >= 0 && [value isKindOfClass:[NSString class]])
        items->change(index_, identity_, wxText(value));
}
- (BOOL)isAccessibilitySelectorAllowed:(SEL)selector {
    if (selector == @selector(accessibilityPerformShowMenu)) {
        const auto items = items_.lock();
        return items && items->show_menu && index_ >= 0 && [self isAccessibilityEnabled];
    }
    if (selector == @selector(setAccessibilityValue:)) {
        const auto items = items_.lock();
        return items && items->set_value && index_ >= 0 && [self isAccessibilityEnabled];
    }
    return [super isAccessibilitySelectorAllowed:selector];
}
- (NSRect)accessibilityFrame {
    const auto items = items_.lock();
    if (!items || !items->window)
        return NSZeroRect;
    const auto item = [self item];
    const auto bounds =
        index_ < 0 ? items->window->GetClientRect() : (item ? item->bounds : wxRect());
    NSView *view = static_cast<NSView *>(items->window->GetHandle());
    NSRect local = NSMakeRect(bounds.x, bounds.y, bounds.width, bounds.height);
    if (!view.isFlipped)
        local.origin.y = view.bounds.size.height - NSMaxY(local);
    return [view.window convertRectToScreen:[view convertRect:local toView:nil]];
}
- (NSArray *)accessibilityChildren {
    const auto items = items_.lock();
    if (index_ >= 0 || !items || !items->window)
        return @[];
    const auto count = items->count();
    while (children_.count > count)
        [children_ removeLastObject];
    for (std::size_t index = 0; index < count; ++index) {
        const auto item = items->get(index);
        if (!item)
            break;
        DewarperAccessibleItems *child = index < children_.count ? children_[index] : nil;
        if (!child || ![child item]) {
            child = [[[DewarperAccessibleItems alloc] initWithItems:items_
                                                              index:index
                                                           identity:item->identity] autorelease];
            [child setAccessibilityParent:self];
            if (index < children_.count)
                children_[index] = child;
            else
                [children_ addObject:child];
        }
    }
    return children_;
}
- (void)notifyFocus {
    const auto items = items_.lock();
    const auto focused = items ? items->focusedIndex() : std::nullopt;
    if (!focused) {
        announced_focus_.clear();
        return;
    }
    const auto identity = items->get(*focused)->identity;
    if (announced_focus_ != identity) {
        announced_focus_ = identity;
        NSArray *children = [self accessibilityChildren];
        if (*focused < children.count)
            NSAccessibilityPostNotification(children[*focused],
                                            NSAccessibilityFocusedUIElementChangedNotification);
    }
}
- (NSArray *)accessibilityRows {
    return [self accessibilityChildren];
}
- (NSArray *)accessibilitySelectedChildren {
    NSMutableArray *selection = [NSMutableArray array];
    for (DewarperAccessibleItems *child in [self accessibilityChildren])
        if ([child isAccessibilitySelected])
            [selection addObject:child];
    return selection;
}
- (NSArray *)accessibilitySelectedRows {
    return [self accessibilitySelectedChildren];
}
- (void)setAccessibilitySelectedRows:(NSArray *)rows {
    if (rows.count == 0) {
        for (DewarperAccessibleItems *child in [self accessibilitySelectedRows])
            [child select:AccessibleSelection::Remove];
        return;
    }
    BOOL first = YES;
    for (DewarperAccessibleItems *child in rows) {
        if (![child isKindOfClass:[DewarperAccessibleItems class]] ||
            child.accessibilityParent != self)
            continue;
        if ([child select:first ? AccessibleSelection::Replace : AccessibleSelection::Add])
            first = NO;
    }
}
@end

namespace dewarper::gui {
namespace {
char accessibleItemsKey;
void listChildren(NSView *view, id collection) {
    NSMutableArray *children = [NSMutableArray arrayWithObject:collection];
    for (NSView *subview in view.subviews)
        if (!subview.hidden)
            [children addObjectsFromArray:NSAccessibilityUnignoredChildren(@[ subview ])];
    [view setAccessibilityChildren:children];
}
} // namespace
void installAccessibleItems(const std::shared_ptr<AccessibleItems> &items) {
    NSView *view = static_cast<NSView *>(items->window->GetHandle());
    auto *collection = [[[DewarperAccessibleItems alloc] initWithItems:items index:-1
                                                              identity:{}] autorelease];
    [collection setAccessibilityParent:view];
    objc_setAssociatedObject(view, &accessibleItemsKey, collection,
                             OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    [view setAccessibilityElement:NO];
    listChildren(view, collection);
}
void notifyAccessibleItems(const std::shared_ptr<AccessibleItems> &items, bool structure) {
    if (!items || !items->window)
        return;
    NSView *view = static_cast<NSView *>(items->window->GetHandle());
    id collection = [objc_getAssociatedObject(view, &accessibleItemsKey) retain];
    if (collection) {
        if (structure)
            listChildren(view, collection);
        NSAccessibilityPostNotification(
            collection, structure ? NSAccessibilityLayoutChangedNotification
                                  : NSAccessibilitySelectedChildrenChangedNotification);
        [collection notifyFocus];
        [collection release];
    }
}
} // namespace dewarper::gui
