#include "../src/gui/number_field.hpp"
#include "../src/gui/spin_keys.hpp"
#include <wx/app.h>
#include <wx/frame.h>
#include <wx/spinctrl.h>
#import <AppKit/AppKit.h>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class NumberFieldTestApp final : public wxApp {
  public:
    bool OnInit() override { return true; }
};
wxIMPLEMENT_APP_NO_MAIN(NumberFieldTestApp);

namespace {
using dewarper::gui::NumberField;
int checks = 0;
void require(bool value, const char *message) {
    ++checks;
    if (!value)
        throw std::runtime_error(message);
}
NSTextField *native(NumberField *field) { return static_cast<NSTextField *>(field->GetHandle()); }
NSNumberFormatter *formatter(NumberField *field) {
    return static_cast<NSNumberFormatter *>([native(field) formatter]);
}
void locale(NumberField *field, NSString *identifier) {
    formatter(field).locale = [NSLocale localeWithLocaleIdentifier:identifier];
}
void roundTrip(NumberField *field, const char *text) {
    const wxString canonical = wxString::FromUTF8(text);
    double expected = 0, actual = 0;
    require(canonical.ToCDouble(&expected), "invalid round-trip fixture");
    field->changeCanonicalValue(canonical);
    require(field->canonicalValue().ToCDouble(&actual) && actual == expected,
            "native numeric display lost canonical precision");
}
bool containsStepper(NSView *view) {
    if ([view isKindOfClass:[NSStepper class]])
        return true;
    for (NSView *child in view.subviews)
        if (containsStepper(child))
            return true;
    return false;
}
void jobsStepper(wxFrame *frame) {
    auto *jobs = new wxSpinCtrl(frame, wxID_ANY, "", wxDefaultPosition, wxDefaultSize,
                                wxSP_ARROW_KEYS | wxTE_PROCESS_ENTER, 1, 32, 4);
    dewarper::gui::enableSpinArrowKeys(jobs);
    require(containsStepper(static_cast<NSView *>(jobs->GetHandle())),
            "simultaneous-images control lost its native stepper");
    wxTextCtrl *text = nullptr;
    for (wxWindow *child : jobs->GetChildren())
        if (auto *candidate = dynamic_cast<wxTextCtrl *>(child))
            text = candidate;
    require(text != nullptr, "native spin control has no text entry");
    auto *field = static_cast<NSTextField *>(text->GetHandle());
    [field selectText:nil];
    auto *editor = static_cast<NSTextView *>(field.currentEditor);
    require(editor != nil, "jobs native field editor unavailable");
    auto key_down = std::make_shared<int>(0), character = std::make_shared<int>(0);
    text->Bind(wxEVT_KEY_DOWN, [key_down](wxKeyEvent &event) {
        ++*key_down;
        event.Skip();
    });
    text->Bind(wxEVT_CHAR, [character](wxKeyEvent &event) {
        ++*character;
        event.Skip();
    });
    auto notifications = std::make_shared<int>(0);
    jobs->Bind(wxEVT_SPINCTRL, [notifications](wxSpinEvent &event) {
        ++*notifications;
        event.Skip();
    });
    const auto arrowKey = [&](unichar key, int value, int changes,
                              NSEventModifierFlags modifiers = 0, bool repeat = false) {
        NSString *characters = [NSString stringWithCharacters:&key length:1];
        const int before = *notifications;
        NSEvent *arrow = [NSEvent keyEventWithType:NSEventTypeKeyDown
                                          location:NSZeroPoint
                                     modifierFlags:modifiers | NSEventModifierFlagFunction |
                                                   NSEventModifierFlagNumericPad
                                         timestamp:0
                                      windowNumber:field.window.windowNumber
                                           context:nil
                                        characters:characters
                       charactersIgnoringModifiers:characters
                                         isARepeat:repeat
                                           keyCode:key == NSUpArrowFunctionKey ? 126 : 125];
        [editor keyDown:arrow];
        std::cout << "jobs native arrow: value=" << jobs->GetValue() << ",key_down=" << *key_down
                  << ",char=" << *character << ",notifications=" << *notifications - before << '\n';
        require(jobs->GetValue() == value, "native spin control lost Up/Down stepping");
        require(*notifications - before == changes,
                "native spin key lost or duplicated change notifications");
    };
    arrowKey(NSUpArrowFunctionKey, 5, 1);
    arrowKey(NSDownArrowFunctionKey, 4, 1);
    arrowKey(NSUpArrowFunctionKey, 5, 1, 0, true);
    arrowKey(NSUpArrowFunctionKey, 6, 1, 0, true);
    arrowKey(NSUpArrowFunctionKey, 6, 0, NSEventModifierFlagShift);
    jobs->SetValue(1);
    arrowKey(NSDownArrowFunctionKey, 1, 0);
    jobs->SetValue(32);
    arrowKey(NSUpArrowFunctionKey, 32, 0);
    jobs->SetValue(4);
    editor = static_cast<NSTextView *>(field.currentEditor);
    require(editor != nil, "jobs editor was lost before the typed-value test");
    [editor selectAll:nil];
    [editor insertText:@"10" replacementRange:editor.selectedRange];
    require(text->GetValue() == "10" && [[editor string] isEqualToString:@"10"],
            "typed jobs fixture did not enter 10 in the actual editor");
    arrowKey(NSUpArrowFunctionKey, 11, 1);

    jobs->SetValue(4);
    editor = static_cast<NSTextView *>(field.currentEditor);
    [editor selectAll:nil];
    [editor deleteBackward:nil];
    require(text->GetValue().empty(), "blank jobs fixture did not clear the actual editor");
    arrowKey(NSUpArrowFunctionKey, 5, 1);
    jobs->SetValue(4);
    [editor selectAll:nil];
    [editor insertText:@"99" replacementRange:editor.selectedRange];
    require(text->GetValue() == "99", "out-of-range jobs fixture was not entered");
    arrowKey(NSDownArrowFunctionKey, 31, 1);

    const auto enters = std::make_shared<int>(0), saved = std::make_shared<int>(0);
    jobs->Bind(wxEVT_TEXT_ENTER, [jobs, enters, saved](wxCommandEvent &) {
        dewarper::gui::commitSpinText(jobs);
        *saved = jobs->GetValue();
        ++*enters;
        jobs->SetSelection(-1, -1);
    });
    const auto enterText = [&](NSString *input, int expected) {
        jobs->SetValue(4);
        [field selectText:nil];
        editor = static_cast<NSTextView *>(field.currentEditor);
        require(editor != nil, "jobs editor unavailable before Return");
        [editor selectAll:nil];
        if (input.length)
            [editor insertText:input replacementRange:editor.selectedRange];
        else
            [editor deleteBackward:nil];
        require([[editor string] isEqualToString:input],
                "jobs Return fixture did not enter the requested text");
        const int before = *enters;
        NSEvent *enter = [NSEvent keyEventWithType:NSEventTypeKeyDown
                                          location:NSZeroPoint
                                     modifierFlags:0
                                         timestamp:0
                                      windowNumber:field.window.windowNumber
                                           context:nil
                                        characters:@"\r"
                       charactersIgnoringModifiers:@"\r"
                                         isARepeat:NO
                                           keyCode:36];
        [editor keyDown:enter];
        require(*enters == before + 1, "native jobs Return was not consumed exactly once");
        require(jobs->GetValue() == expected && *saved == expected &&
                    text->GetValue() == wxString::Format("%d", expected),
                "native jobs Return discarded typed text or saved a stale value");
        require(field.currentEditor == editor && editor.selectedRange.location == 0 &&
                    editor.selectedRange.length == editor.string.length,
                "native jobs Return lost focus or did not select the committed number");
    };
    enterText(@"10", 10);
    enterText(@"99", 32);
    enterText(@"0", 1);
    enterText(@"", 4);
    [field.window makeFirstResponder:nil];
}
void conversion(NumberField *decimal, NumberField *whole) {
    require([native(decimal) isKindOfClass:[NSTextField class]], "not a native text field");
    require([[native(decimal) formatter] isKindOfClass:[NSNumberFormatter class]],
            "not an actual NSNumberFormatter");
    require([native(decimal) delegate] == static_cast<id>(native(decimal)),
            "wx native delegate was replaced");
    require(!containsStepper(native(decimal)), "number field contains a stepper");
    for (NSString *identifier in @[ @"en_US", @"de_DE" ]) {
        locale(decimal, identifier);
        locale(whole, identifier);
        for (const char *value :
             {"1.25", "1.2345678901234567", "1e-12", "1e-30", "1e100", "1e300", "0"})
            roundTrip(decimal, value);
        roundTrip(whole, "3000");
        roundTrip(whole, "123456789");
        decimal->changeCanonicalValue("-1.25");
        whole->changeCanonicalValue("-5");
        require(decimal->canonicalValue() == "-" && whole->canonicalValue() == "-",
                "an unsigned number field took a negative value");
        decimal->changeCanonicalValue("1.25");
        require(decimal->GetValue() == ([identifier isEqualToString:@"de_DE"] ? "1,25" : "1.25"),
                "display did not use native locale");
        decimal->changeCanonicalValue("");
        require(decimal->GetValue().empty() && decimal->canonicalValue().empty(),
                "optional blank became a number");
        whole->changeCanonicalValue("");
        require(whole->canonicalValue().empty(), "whole-number blank became zero");
        decimal->changeCanonicalValue("1,25");
        require(decimal->canonicalValue() == "-",
                "invalid canonical draft acquired a locale value");
    }
    locale(decimal, @"en_US");
    decimal->changeCanonicalValue("0.7");
    require(decimal->GetValue() == "0.7" && decimal->canonicalValue() == "0.7",
            "a ratio's canonical text had more digits than it needs");
    const auto changes = std::make_shared<int>(0);
    decimal->Bind(wxEVT_TEXT, [changes](wxCommandEvent &) { ++*changes; });
    decimal->changeCanonicalValue("12.5");
    require(*changes == 0, "ChangeValue emitted a text event");
    decimal->setCanonicalValue("13.5");
    require(*changes == 1, "SetValue did not emit one text event");
}
struct EditingState {
    std::string text;
    bool editing = false;
    bool next = false;
    NSRange selection = NSMakeRange(0, 0);
    bool operator==(const EditingState &other) const {
        return text == other.text && editing == other.editing && next == other.next &&
               (!editing || NSEqualRanges(selection, other.selection));
    }
};
EditingState commandState(NSTextField *field, NSTextField *next, const char *command) {
    [field setStringValue:@"12.5"];
    field.nextKeyView = next;
    [field selectText:nil];
    auto *editor = static_cast<NSTextView *>(field.currentEditor);
    require(editor != nil, "native reference field editor unavailable");
    editor.selectedRange = NSMakeRange(1, 1);
    if (std::string(command) == "invalid-insertion") {
        [editor selectAll:nil];
        [editor insertText:@"nonsense" replacementRange:editor.selectedRange];
    } else if (std::string(command) == "Return") {
        [editor doCommandBySelector:@selector(insertNewline:)];
    } else if (std::string(command) == "Tab") {
        [editor doCommandBySelector:@selector(insertTab:)];
    } else if (std::string(command) == "Return-key" || std::string(command) == "Tab-key") {
        const bool enter = std::string(command) == "Return-key";
        NSEvent *event = [NSEvent keyEventWithType:NSEventTypeKeyDown
                                          location:NSZeroPoint
                                     modifierFlags:0
                                         timestamp:0
                                      windowNumber:field.window.windowNumber
                                           context:nil
                                        characters:enter ? @"\r" : @"\t"
                       charactersIgnoringModifiers:enter ? @"\r" : @"\t"
                                         isARepeat:NO
                                           keyCode:enter ? 36 : 48];
        [editor keyDown:event];
    }
    editor = static_cast<NSTextView *>(field.currentEditor);
    EditingState state;
    state.text = [(editor ? editor.string : field.stringValue) UTF8String];
    state.editing = editor != nil;
    state.next = next.currentEditor != nil;
    if (editor)
        state.selection = editor.selectedRange;
    [editor setString:@"12.5"];
    [[field window] makeFirstResponder:nil];
    return state;
}
void nativeReference(NumberField *decimal, NumberField *whole) {
    locale(decimal, @"en_US");
    auto *reference = [[NSTextField alloc] initWithFrame:NSMakeRect(0, 80, 200, 28)];
    auto *numbers = [[NSNumberFormatter alloc] init];
    numbers.numberStyle = NSNumberFormatterDecimalStyle;
    numbers.locale = [NSLocale localeWithLocaleIdentifier:@"en_US"];
    numbers.lenient = NO;
    numbers.usesGroupingSeparator = NO;
    numbers.allowsFloats = YES;
    numbers.partialStringValidationEnabled = YES;
    numbers.usesSignificantDigits = YES;
    numbers.maximumSignificantDigits = 17;
    numbers.minimum = @0;
    reference.formatter = numbers;
    [numbers release];
    [[native(decimal) superview] addSubview:reference];
    bool exact = true;
    for (const char *command : {"invalid-insertion", "Return", "Tab", "Return-key", "Tab-key"}) {
        const auto expected = commandState(reference, native(whole), command);
        const auto actual = commandState(native(decimal), native(whole), command);
        std::cout << command << ": plain=[" << expected.text << ",edit=" << expected.editing
                  << ",next=" << expected.next << ",selection=" << expected.selection.location
                  << ':' << expected.selection.length << "] wx=[" << actual.text
                  << ",edit=" << actual.editing << ",next=" << actual.next
                  << ",selection=" << actual.selection.location << ':' << actual.selection.length
                  << "]\n";
        exact = exact && actual == expected;
    }
    [reference removeFromSuperview];
    [reference release];
    require(exact,
            "native edit/Return/Tab behavior differs from plain NSTextField + NSNumberFormatter");
}
void nativeEditing(wxFrame *frame, NumberField *decimal, NumberField *whole) {
    locale(decimal, @"en_US");
    locale(whole, @"en_US");
    decimal->changeCanonicalValue("12.5");
    [native(decimal) selectText:nil];
    auto *editor = static_cast<NSTextView *>([native(decimal) currentEditor]);
    require(editor != nil, "hidden native field editor could not be acquired");
    [editor setSelectedRange:NSMakeRange(1, 2)];
    long from = 0, to = 0;
    decimal->GetSelection(&from, &to);
    require(from == 1 && to == 3, "wx selection lost native positions");
    require(decimal->canonicalValue() == "12.5" &&
                NSEqualRanges(editor.selectedRange, NSMakeRange(1, 2)),
            "canonical read changed native selection");
    [editor selectAll:nil];
    [editor insertText:@"8.75" replacementRange:editor.selectedRange];
    require(decimal->canonicalValue() == "8.75", "native select-all replacement failed");

    NSPasteboard *pasteboard = [NSPasteboard pasteboardWithUniqueName];
    [pasteboard declareTypes:@[ NSPasteboardTypeString ] owner:nil];
    [pasteboard setString:@"9.25" forType:NSPasteboardTypeString];
    [editor selectAll:nil];
    require([editor readSelectionFromPasteboard:pasteboard type:NSPasteboardTypeString],
            "native numeric paste failed");
    require(decimal->canonicalValue() == "9.25", "native paste changed the number");
    [pasteboard releaseGlobally];

    NSUndoManager *undo = editor.undoManager;
    require(undo != nil && editor.allowsUndo, "native numeric editor has no undo support");
    [undo removeAllActions];
    [undo beginUndoGrouping];
    [editor selectAll:nil];
    [editor insertText:@"4.25" replacementRange:editor.selectedRange];
    [undo endUndoGrouping];
    require(decimal->CanUndo() && decimal->canonicalValue() == "4.25",
            "native edit did not enter undo");
    decimal->Undo();
    require(decimal->canonicalValue() == "9.25" && decimal->CanRedo(),
            "native undo lost previous text");
    decimal->Redo();
    require(decimal->canonicalValue() == "4.25", "native redo lost replacement text");

    const auto refresh_events = std::make_shared<int>(0);
    decimal->Bind(wxEVT_TEXT, [refresh_events](wxCommandEvent &) { ++*refresh_events; });
    [editor setString:@"1.500"];
    editor.selectedRange = NSMakeRange(2, 1);
    decimal->changeCanonicalValue("1.5");
    require([[editor string] isEqualToString:@"1.500"] &&
                NSEqualRanges(editor.selectedRange, NSMakeRange(2, 1)) && *refresh_events == 0,
            "equal numeric refresh rewrote an active edit or selection");
    decimal->changeCanonicalValue("1");
    require([[editor string] isEqualToString:@"1"] && decimal->canonicalValue() == "1" &&
                *refresh_events == 0,
            "reset did not update active editor synchronously without events");
    require([[native(decimal) window] makeFirstResponder:native(whole)] &&
                decimal->canonicalValue() == "1" && *refresh_events == 0,
            "focus loss restored the value from before reset");
    [native(decimal) selectText:nil];
    editor = static_cast<NSTextView *>([native(decimal) currentEditor]);

    [editor setString:@"12x"];
    [editor setSelectedRange:NSMakeRange(1, 1)];
    require(decimal->canonicalValue() == "-" && [[editor string] isEqualToString:@"12x"] &&
                NSEqualRanges(editor.selectedRange, NSMakeRange(1, 1)),
            "rejected native draft was applied or altered");
    [editor setString:@"10.5"];
    require([[native(decimal) window] makeFirstResponder:native(whole)],
            "valid native field refused focus transfer");
    require(decimal->canonicalValue() == "10.5", "native focus commit lost the value");
    [native(whole) selectText:nil];
    editor = static_cast<NSTextView *>([native(whole) currentEditor]);
    require(editor != nil, "whole-number field editor unavailable");
    [editor setString:@"12.5"];
    require(whole->canonicalValue() == "-", "whole-number control accepted a fractional draft");
    [editor setString:@"512"];
    require([[native(whole) window] makeFirstResponder:nil], "valid whole-number commit failed");

    decimal->changeCanonicalValue("2.5");
    wxKeyEvent enter(wxEVT_CHAR);
    enter.m_keyCode = WXK_RETURN;
    enter.SetEventObject(decimal);
    decimal->GetEventHandler()->ProcessEvent(enter);
    require(decimal->canonicalValue() == "2.5", "Return changed a valid value");
    require(!frame->IsShown(), "native test unexpectedly showed a window");
}
void focusNotifications(NumberField *decimal, NumberField *whole) {
    [[native(decimal) window] makeFirstResponder:nil];
    const auto gained = std::make_shared<int>(0), lost = std::make_shared<int>(0);
    decimal->Bind(wxEVT_SET_FOCUS, [gained](wxFocusEvent &) { ++*gained; });
    decimal->Bind(wxEVT_KILL_FOCUS, [lost](wxFocusEvent &) { ++*lost; });
    require([[native(decimal) window] makeFirstResponder:native(decimal)],
            "native decimal focus request failed");
    require([[native(whole) window] makeFirstResponder:native(whole)],
            "native whole-number focus request failed");
    std::cout << "focus events: gained=" << *gained << ",lost=" << *lost << '\n';
    require(*gained == 1 && *lost == 1,
            "native focus transition produced missing or duplicate wx events");
    [[native(whole) window] makeFirstResponder:nil];
}
void nativeEnterAndBlank(wxFrame *frame, NumberField *whole) {
    auto *field = new NumberField(frame, "25", false, wxTE_PROCESS_ENTER);
    const auto enters = std::make_shared<int>(0);
    field->Bind(wxEVT_TEXT_ENTER, [enters](wxCommandEvent &) { ++*enters; });
    require([[native(field) window] makeFirstResponder:native(field)],
            "Enter-test field could not receive focus");
    [static_cast<NSTextView *>(native(field).currentEditor)
        doCommandBySelector:@selector(insertNewline:)];
    require(*enters == 1 && field->canonicalValue() == "25",
            "native Return did not deliver one wx text-enter action");
    field->changeCanonicalValue("");
    require([[native(field) window] makeFirstResponder:native(whole)] &&
                field->canonicalValue().empty(),
            "native blank commit failed or became zero");
    [[native(whole) window] makeFirstResponder:nil];
}
void pageNavigation(wxFrame *frame, NumberField *field) {
    auto received = std::make_shared<std::vector<int>>();
    frame->Bind(wxEVT_CHAR_HOOK,
                [received](wxKeyEvent &event) { received->push_back(event.GetKeyCode()); });
    field->changeCanonicalValue("125");
    require([[native(field) window] makeFirstResponder:native(field)],
            "navigation field could not receive focus");
    auto *editor = static_cast<NSTextView *>(native(field).currentEditor);
    for (const auto command : {
             @selector(pageUp:), @selector(pageDown:), @selector(scrollToBeginningOfDocument:),
                 @selector(scrollToEndOfDocument:)
         })
        [editor doCommandBySelector:command];
    require(*received == std::vector<int>{WXK_PAGEUP, WXK_PAGEDOWN, WXK_HOME, WXK_END},
            "native number field did not forward page navigation to its window");
    require(field->canonicalValue() == "125", "page navigation altered numeric input");
    [[native(field) window] makeFirstResponder:nil];
}
} // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            require(wxEntryStart(argc, argv) && wxTheApp->CallOnInit(), "wx initialization failed");
            wxTheApp->SetExitOnFrameDelete(false);
            std::string failure;
            wxTheApp->CallAfter([&] {
                try {
                    auto frame =
                        std::make_unique<wxFrame>(nullptr, wxID_ANY, "Native number-field test");
                    auto *decimal = new NumberField(frame.get(), "", true);
                    auto *whole = new NumberField(frame.get(), "", false);
                    auto *coordinate =
                        new NumberField(frame.get(), "-20", NumberField::Kind::SignedInteger);
                    require(coordinate->canonicalValue() == "-20" &&
                                !formatter(coordinate).allowsFloats,
                            "native signed coordinate lost its integer formatter");
                    roundTrip(coordinate, "-2147483648");
                    roundTrip(coordinate, "2147483647");
                    decimal->SetSize(0, 0, 200, 28);
                    whole->SetSize(0, 40, 200, 28);
                    jobsStepper(frame.get());
                    conversion(decimal, whole);
                    nativeReference(decimal, whole);
                    nativeEditing(frame.get(), decimal, whole);
                    focusNotifications(decimal, whole);
                    nativeEnterAndBlank(frame.get(), whole);
                    pageNavigation(frame.get(), whole);
                    require(!frame->IsShown(), "native test unexpectedly showed a window");
                } catch (const std::exception &error) {
                    failure = error.what();
                }
                wxTheApp->ExitMainLoop();
            });
            wxTheApp->OnRun();
            wxTheApp->OnExit();
            wxEntryCleanup();
            if (!failure.empty())
                throw std::runtime_error(failure);
            std::cout << "native number-field checks passed: " << checks << '\n';
            return 0;
        } catch (const std::exception &error) {
            std::cerr << "native number-field check failed: " << error.what() << '\n';
            return 1;
        }
    }
}
