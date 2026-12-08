#include "number_field.hpp"
#include "macos_text.hpp"
#include "numeric_values.hpp"
#import <AppKit/AppKit.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

@interface DewarperNumberTextField : NSTextField <NSTextFieldDelegate> {
  @public
    dewarper::gui::NumberField *owner_;
    bool changing_;
    bool pending_selection_;
    NSRange selection_;
}
- (void)numberAction:(id)sender;
@end

namespace {
using dewarper::gui::wxText;
DewarperNumberTextField *native(const dewarper::gui::NumberField *field) {
    return static_cast<DewarperNumberTextField *>(field->GetHandle());
}
void textEvent(dewarper::gui::NumberField *field, wxEventType type) {
    if (!field)
        return;
    wxCommandEvent event(type, field->GetId());
    event.SetEventObject(field);
    event.SetString(field->GetValue());
    field->HandleWindowEvent(event);
}
void focusEvent(dewarper::gui::NumberField *field, wxEventType type) {
    if (!field)
        return;
    wxFocusEvent event(type, field->GetId());
    event.SetEventObject(field);
    field->HandleWindowEvent(event);
}
NSRange clampedRange(NSRange range, NSUInteger length) {
    range.location = std::min(range.location, length);
    range.length = std::min(range.length, length - range.location);
    return range;
}
wxString invariantNumber(double value, bool decimal) {
    if (decimal)
        return dewarper::gui::canonicalNumber(value);
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << std::fixed << std::setprecision(0) << value;
    return output ? wxString::FromUTF8(output.str()) : wxString("-");
}
wxString displayValue(const dewarper::gui::NumberField *field, const wxString &canonical) {
    if (canonical.empty())
        return {};
    double value = 0;
    if (!canonical.ToCDouble(&value) || !std::isfinite(value))
        return "-";
    auto *formatter = static_cast<NSNumberFormatter *>(native(field).formatter);
    if (!formatter.allowsFloats && std::trunc(value) != value)
        return "-";
    if (native(field).currentEditor) {
        double current = 0;
        if (field->canonicalValue().ToCDouble(&current) && current == value)
            return field->GetValue();
    }
    return wxText([formatter stringFromNumber:[NSNumber numberWithDouble:value]]);
}
} // namespace

@implementation DewarperNumberTextField
- (void)controlTextDidChange:(NSNotification *)notification {
    (void)notification;
    if (!changing_)
        textEvent(owner_, wxEVT_TEXT);
}
- (BOOL)becomeFirstResponder {
    const BOOL accepted = [super becomeFirstResponder];
    if (!accepted)
        return NO;
    if (pending_selection_) {
        auto *editor = static_cast<NSTextView *>(self.currentEditor);
        editor.selectedRange = clampedRange(selection_, editor.string.length);
        pending_selection_ = false;
    }
    focusEvent(owner_, wxEVT_SET_FOCUS);
    return YES;
}
- (void)controlTextDidEndEditing:(NSNotification *)notification {
    (void)notification;
    auto *editor = static_cast<NSTextView *>(self.currentEditor);
    if (editor)
        selection_ = editor.selectedRange;
    focusEvent(owner_, wxEVT_KILL_FOCUS);
}
- (void)numberAction:(id)sender {
    (void)sender;
    if (owner_ && owner_->HasFlag(wxTE_PROCESS_ENTER))
        textEvent(owner_, wxEVT_TEXT_ENTER);
}
- (BOOL)control:(NSControl *)control
               textView:(NSTextView *)textView
    doCommandBySelector:(SEL)command {
    (void)control;
    (void)textView;
    NSEvent *nativeEvent = NSApp.currentEvent;
    if (!owner_)
        return NO;
    const int key =
        command == @selector(pageUp:) || command == @selector(scrollPageUp:)       ? WXK_PAGEUP
        : command == @selector(pageDown:) || command == @selector(scrollPageDown:) ? WXK_PAGEDOWN
        : command == @selector(scrollToBeginningOfDocument:)                       ? WXK_HOME
        : command == @selector(scrollToEndOfDocument:)                             ? WXK_END
                                                                                   : WXK_NONE;
    if (key == WXK_NONE)
        return NO;
    wxKeyEvent event(wxEVT_CHAR_HOOK);
    event.SetId(owner_->GetId());
    event.SetEventObject(owner_);
    event.m_keyCode = key;
    const auto flags = nativeEvent.type == NSEventTypeKeyDown ? nativeEvent.modifierFlags : 0;
    event.m_shiftDown = (flags & NSEventModifierFlagShift) != 0;
    event.m_controlDown = (flags & NSEventModifierFlagCommand) != 0;
    event.m_rawControlDown = (flags & NSEventModifierFlagControl) != 0;
    event.m_altDown = (flags & NSEventModifierFlagOption) != 0;
    event.ResumePropagation(wxEVENT_PROPAGATE_MAX);
    return owner_->HandleWindowEvent(event);
}
@end

namespace dewarper::gui {
NumberField::NumberField(wxWindow *parent, const wxString &canonical, bool decimal, long style)
    : NumberField(parent, canonical, decimal ? Kind::Decimal : Kind::UnsignedInteger, style) {}

NumberField::NumberField(wxWindow *parent, const wxString &canonical, Kind kind, long style) {
    const bool decimal = kind == Kind::Decimal;
    auto *field = [[DewarperNumberTextField alloc] initWithFrame:NSMakeRect(0, 0, 100, 22)];
    field.font =
        [NSFont systemFontOfSize:[NSFont systemFontSizeForControlSize:NSControlSizeRegular]];
    field.bezeled = YES;
    field.editable = YES;
    field.selectable = YES;
    field.drawsBackground = YES;
    field.cell.scrollable = YES;
    field.cell.usesSingleLineMode = YES;
    auto *formatter = [[NSNumberFormatter alloc] init];
    formatter.formatterBehavior = NSNumberFormatterBehavior10_4;
    formatter.numberStyle = NSNumberFormatterDecimalStyle;
    formatter.locale = [NSLocale currentLocale];
    formatter.lenient = NO;
    formatter.usesGroupingSeparator = NO;
    formatter.allowsFloats = decimal;
    formatter.partialStringValidationEnabled = YES;
    formatter.nilSymbol = @"";
    formatter.minimumFractionDigits = 0;
    formatter.maximumFractionDigits = decimal ? 17 : 0;
    formatter.usesSignificantDigits = decimal;
    formatter.minimumSignificantDigits = 1;
    formatter.maximumSignificantDigits = std::numeric_limits<double>::max_digits10;
    formatter.maximumIntegerDigits = 309;
    if (kind != Kind::SignedInteger)
        formatter.minimum = @0;
    field.formatter = formatter;
    [formatter release];
    if (!Create(parent, wxID_ANY, field)) {
        [field release];
        throw std::runtime_error("Could not create the native numeric field");
    }
    Disown();
    SetWindowStyleFlag(style);
    field->owner_ = this;
    field.delegate = field;
    field.target = field;
    field.action = @selector(numberAction:);
    changeCanonicalValue(canonical);
}
NumberField::~NumberField() {
    auto *field = native(this);
    field->owner_ = nullptr;
    field.delegate = nil;
    field.target = nil;
    [field abortEditing];
}
wxString NumberField::GetValue() const {
    auto *field = native(this);
    NSText *editor = field.currentEditor;
    return wxText(editor ? editor.string : field.stringValue);
}
void NumberField::ChangeValue(const wxString &value) {
    if (GetValue() == value)
        return;
    auto *field = native(this);
    field->changing_ = true;
    NSString *text = nativeText(value);
    field.stringValue = text;
    auto *editor = static_cast<NSTextView *>(field.currentEditor);
    if (editor) {
        editor.string = text;
        editor.selectedRange = NSMakeRange(0, 0);
    }
    field->selection_ = NSMakeRange(0, 0);
    field->pending_selection_ = false;
    field->changing_ = false;
}
void NumberField::SetValue(const wxString &value) {
    ChangeValue(value);
    textEvent(this, wxEVT_TEXT);
}
wxString NumberField::canonicalValue() const {
    auto *field = native(this);
    NSText *editor = field.currentEditor;
    NSString *text = editor ? editor.string : field.stringValue;
    text = [text stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (text.length == 0)
        return {};
    auto *formatter = static_cast<NSNumberFormatter *>(field.formatter);
    id parsed = nil;
    NSRange range = NSMakeRange(0, text.length);
    const bool complete = [formatter getObjectValue:&parsed
                                          forString:text
                                              range:&range
                                              error:nullptr] &&
                          range.location == 0 && range.length == text.length &&
                          [parsed isKindOfClass:[NSNumber class]];
    const double value = complete ? [static_cast<NSNumber *>(parsed) doubleValue]
                                  : std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(value) || (!formatter.allowsFloats && std::trunc(value) != value))
        return "-";
    return invariantNumber(value, formatter.allowsFloats);
}
void NumberField::changeCanonicalValue(const wxString &value) {
    ChangeValue(displayValue(this, value));
}
void NumberField::setCanonicalValue(const wxString &value) { SetValue(displayValue(this, value)); }
void NumberField::SetHint(const wxString &hint) {
    native(this).placeholderString = nativeText(hint);
}
wxString NumberField::GetHint() const { return wxText(native(this).placeholderString); }
void NumberField::GetSelection(long *from, long *to) const {
    auto *field = native(this);
    auto *editor = static_cast<NSTextView *>(field.currentEditor);
    const auto range = editor ? editor.selectedRange : field->selection_;
    if (from)
        *from = static_cast<long>(range.location);
    if (to)
        *to = static_cast<long>(NSMaxRange(range));
}
void NumberField::SetSelection(long from, long to) {
    auto *field = native(this);
    const NSUInteger length = nativeText(GetValue()).length;
    if (from == -1 && to == -1) {
        from = 0;
        to = static_cast<long>(length);
    }
    from = std::max(0L, from);
    to = to < 0 ? static_cast<long>(length) : std::max(from, to);
    field->selection_ = clampedRange(NSMakeRange(from, to - from), length);
    auto *editor = static_cast<NSTextView *>(field.currentEditor);
    if (editor)
        editor.selectedRange = field->selection_;
    field->pending_selection_ = editor == nil;
}
void NumberField::SelectAll() { SetSelection(-1, -1); }
void NumberField::Cut() { [static_cast<NSTextView *>(native(this).currentEditor) cut:nil]; }
void NumberField::Copy() { [static_cast<NSTextView *>(native(this).currentEditor) copy:nil]; }
void NumberField::Paste() { [static_cast<NSTextView *>(native(this).currentEditor) paste:nil]; }
bool NumberField::CanUndo() const {
    return static_cast<NSTextView *>(native(this).currentEditor).undoManager.canUndo;
}
bool NumberField::CanRedo() const {
    return static_cast<NSTextView *>(native(this).currentEditor).undoManager.canRedo;
}
void NumberField::Undo() {
    NSUndoManager *undo = static_cast<NSTextView *>(native(this).currentEditor).undoManager;
    if (undo.canUndo)
        [undo undo];
}
void NumberField::Redo() {
    NSUndoManager *undo = static_cast<NSTextView *>(native(this).currentEditor).undoManager;
    if (undo.canRedo)
        [undo redo];
}
wxSize NumberField::DoGetBestSize() const {
    return wxSize(100, static_cast<int>(std::ceil(native(this).fittingSize.height)));
}
} // namespace dewarper::gui
