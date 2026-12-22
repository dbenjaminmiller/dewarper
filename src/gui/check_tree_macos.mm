#include "check_tree.hpp"
#include "macos_text.hpp"
#import <AppKit/AppKit.h>
#import <objc/runtime.h>
#include <wx/nativewin.h>

using dewarper::gui::CheckGroups;
using dewarper::gui::nativeText;

@interface DewarperCheckRow : NSObject {
  @public
    CheckGroups::Position position;
}
@property(nonatomic, retain) NSArray<DewarperCheckRow *> *rows;
@property(nonatomic, retain) NSButton *checkBox;
@end

@implementation DewarperCheckRow
- (void)dealloc {
    [_rows release];
    [_checkBox release];
    [super dealloc];
}
@end

@interface DewarperCheckList : NSObject <NSOutlineViewDataSource, NSOutlineViewDelegate>
- (instancetype)initWithGroups:(std::shared_ptr<CheckGroups>)groups;
- (void)showStates;
- (void)pressRow:(DewarperCheckRow *)row;
@end

@implementation DewarperCheckList {
    std::shared_ptr<CheckGroups> groups_;
    NSMutableArray<DewarperCheckRow *> *headings_;
}
- (DewarperCheckRow *)rowAt:(CheckGroups::Position)position label:(const wxString &)label {
    DewarperCheckRow *row = [[[DewarperCheckRow alloc] init] autorelease];
    row->position = position;
    row.checkBox = [NSButton checkboxWithTitle:nativeText(label)
                                        target:self
                                        action:@selector(checkBoxPressed:)];
    row.checkBox.allowsMixedState = !position.row;
    row.checkBox.refusesFirstResponder = YES;
    row.checkBox.translatesAutoresizingMaskIntoConstraints = NO;
    return row;
}
- (instancetype)initWithGroups:(std::shared_ptr<CheckGroups>)groups {
    if ((self = [super init])) {
        groups_ = std::move(groups);
        headings_ = [[NSMutableArray alloc] init];
        std::size_t index = 0;
        for (const auto &group : groups_->groups()) {
            DewarperCheckRow *heading = [self rowAt:{index, {}} label:group.label];
            NSMutableArray<DewarperCheckRow *> *rows = [NSMutableArray array];
            for (std::size_t row = 0; row < group.rows.size(); ++row)
                [rows addObject:[self rowAt:{index, row} label:group.rows[row].label]];
            heading.rows = rows;
            [headings_ addObject:heading];
            ++index;
        }
        [self showStates];
        groups_->shown = [self] { [self showStates]; };
    }
    return self;
}
- (void)dealloc {
    groups_->shown = nullptr;
    [headings_ release];
    [super dealloc];
}
- (void)showState:(DewarperCheckRow *)row {
    const auto state = groups_->state(row->position);
    row.checkBox.state = state == wxCHK_CHECKED     ? NSControlStateValueOn
                         : state == wxCHK_UNCHECKED ? NSControlStateValueOff
                                                    : NSControlStateValueMixed;
}
- (void)showStates {
    for (DewarperCheckRow *heading in headings_) {
        [self showState:heading];
        for (DewarperCheckRow *row in heading.rows)
            [self showState:row];
    }
}
- (void)pressRow:(DewarperCheckRow *)row {
    groups_->press(row->position);
}
- (void)checkBoxPressed:(NSButton *)sender {
    for (DewarperCheckRow *heading in headings_) {
        if (heading.checkBox == sender)
            return [self pressRow:heading];
        for (DewarperCheckRow *row in heading.rows)
            if (row.checkBox == sender)
                return [self pressRow:row];
    }
}
- (NSArray<DewarperCheckRow *> *)rowsOf:(DewarperCheckRow *)item {
    return item ? item.rows : headings_;
}
- (NSInteger)outlineView:(NSOutlineView *)view numberOfChildrenOfItem:(id)item {
    return static_cast<NSInteger>([self rowsOf:item].count);
}
- (id)outlineView:(NSOutlineView *)view child:(NSInteger)index ofItem:(id)item {
    return [self rowsOf:item][static_cast<NSUInteger>(index)];
}
- (BOOL)outlineView:(NSOutlineView *)view isItemExpandable:(id)item {
    return [self rowsOf:item].count > 0;
}
- (NSView *)outlineView:(NSOutlineView *)view
     viewForTableColumn:(NSTableColumn *)column
                   item:(DewarperCheckRow *)item {
    NSTableCellView *cell = [[[NSTableCellView alloc] init] autorelease];
    NSButton *box = item.checkBox;
    [cell addSubview:box];
    [NSLayoutConstraint activateConstraints:@[
        [box.leadingAnchor constraintEqualToAnchor:cell.leadingAnchor constant:2.],
        [box.trailingAnchor constraintLessThanOrEqualToAnchor:cell.trailingAnchor],
        [box.centerYAnchor constraintEqualToAnchor:cell.centerYAnchor]
    ]];
    return cell;
}
- (NSString *)outlineView:(NSOutlineView *)view
    typeSelectStringForTableColumn:(NSTableColumn *)column
                              item:(DewarperCheckRow *)item {
    return item.checkBox.title;
}
@end

@interface DewarperCheckOutline : NSOutlineView {
  @public
    wxWindow *window;
}
@end

@implementation DewarperCheckOutline
- (void)cancelOperation:(id)sender {
    wxKeyEvent escape(wxEVT_CHAR_HOOK);
    escape.m_keyCode = WXK_ESCAPE;
    escape.SetEventObject(window);
    window->HandleWindowEvent(escape);
}
- (void)keyDown:(NSEvent *)event {
    DewarperCheckRow *row = [self itemAtRow:self.selectedRow];
    if (row && [event.charactersIgnoringModifiers isEqualToString:@" "])
        [static_cast<DewarperCheckList *>(self.delegate) pressRow:row];
    else if ([event.charactersIgnoringModifiers isEqualToString:@"\x1b"])
        [self cancelOperation:self];
    else
        [super keyDown:event];
}
@end

namespace dewarper::gui {
static char kCheckListKey;

wxWindow *createCheckTree(wxWindow *parent, const wxSize &size,
                          const std::shared_ptr<CheckGroups> &groups) {
    const NSRect frame = NSMakeRect(0., 0., size.x, size.y);
    NSScrollView *scroll = [[NSScrollView alloc] initWithFrame:frame];
    scroll.borderType = NSBezelBorder;
    scroll.hasVerticalScroller = YES;
    scroll.autohidesScrollers = YES;
    DewarperCheckOutline *outline = [[DewarperCheckOutline alloc] initWithFrame:scroll.bounds];
    NSTableColumn *column = [[NSTableColumn alloc] initWithIdentifier:@"settings"];
    [outline addTableColumn:column];
    outline.outlineTableColumn = column;
    [column release];
    outline.headerView = nil;
    outline.columnAutoresizingStyle = NSTableViewLastColumnOnlyAutoresizingStyle;
    outline.usesAlternatingRowBackgroundColors = YES;
    outline.rowSizeStyle = NSTableViewRowSizeStyleDefault;
    if (@available(macOS 11.0, *))
        outline.style = NSTableViewStyleFullWidth;
    DewarperCheckList *list = [[DewarperCheckList alloc] initWithGroups:groups];
    objc_setAssociatedObject(outline, &kCheckListKey, list, OBJC_ASSOCIATION_RETAIN);
    outline.dataSource = list;
    outline.delegate = list;
    [list release];
    scroll.documentView = outline;
    [outline reloadData];
    [outline expandItem:nil expandChildren:YES];
    [outline sizeLastColumnToFit];
    [outline release];
    auto *window = new wxNativeWindow(parent, wxID_ANY, scroll);
    [scroll release];
    outline->window = window;
    window->SetMinSize(size);
    return window;
}
} // namespace dewarper::gui
