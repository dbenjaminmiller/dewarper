#include "../src/gui/crop_editor.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace dewarper::gui;
using Part = CropEditor::Part;
namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
bool near(double a, double b, double tolerance = 1e-9) { return std::abs(a - b) <= tolerance; }
std::string text(const CropBounds &box) {
    return std::to_string(box[0]) + "," + std::to_string(box[1]) + " " + std::to_string(box[2]) +
           "," + std::to_string(box[3]);
}
bool same(const CropBounds &a, const CropBounds &b, double tolerance = 1e-9) {
    for (int side = 0; side < 4; ++side)
        if (!near(a[side], b[side], tolerance))
            return false;
    return true;
}
CropViewMap preview(double zoom, int turns, double width, double height) {
    return CropViewMap([=](cv::Point2d view) {
        const cv::Point2d shown = (view - cv::Point2d(40, 30)) / zoom;
        switch ((turns % 4 + 4) % 4) {
        case 1:
            return cv::Point2d(width - shown.y, shown.x);
        case 2:
            return cv::Point2d(width - shown.x, height - shown.y);
        case 3:
            return cv::Point2d(shown.y, height - shown.x);
        default:
            return shown;
        }
    });
}
void drag(CropEditor &editor, const CropViewMap &map, Part part, cv::Point2d from, cv::Point2d to,
          CropEditor::Modifiers modifiers = {}) {
    editor.beginDrag(part, from);
    editor.dragTo(to, map, modifiers);
    editor.endDrag();
}
} // namespace

int main() {
    try {
        CropEditor::Setup setup;
        setup.extent = {0, 0, 100, 200};
        setup.start = {10, 20, 90, 180};
        setup.ppu = setup.yppu = 4;
        const auto map = preview(2, 0, 100, 200);
        {
            const cv::Point2d page(12.5, 77.25);
            require(cv::norm(map.page(map.view(page)) - page) < 1e-9 &&
                        cv::norm(map.view(page) - cv::Point2d(65, 184.5)) < 1e-9,
                    "the view map is not exact");
        }
        CropEditor editor(setup);
        require(same(editor.box(), setup.start) && !editor.changed(),
                "the box does not begin where it should");
        const auto rect = editor.boxRect(map);
        require(near(rect.left, 60) && near(rect.top, 70) && near(rect.right, 220.5) &&
                    near(rect.bottom, 390.5),
                "the box is drawn elsewhere");
        require(editor.partAt({60, 70}, map, 8, 16) == Part::TopLeft &&
                    editor.partAt({220, 390}, map, 8, 16) == Part::BottomRight &&
                    editor.partAt({221, 230}, map, 8, 16) == Part::Right &&
                    editor.partAt({140, 66}, map, 8, 16) == Part::Top &&
                    editor.partAt({140, 230}, map, 8, 16) == Part::Inside &&
                    editor.partAt({20, 230}, map, 8, 16) == Part::Outside,
                "the box's parts are not where they are drawn");
        drag(editor, map, Part::Right, {90, 100}, {95, 100});
        require(same(editor.box(), {10, 20, 95, 180}),
                "a side was not dragged: " + text(editor.box()));
        drag(editor, map, Part::Right, {95, 100}, {130, 100});
        require(near(editor.box()[2], 100), "a side left the page: " + text(editor.box()));
        drag(editor, map, Part::Left, {10, 100}, {99, 100});
        require(near(editor.box()[0], 96), "a box became too small: " + text(editor.box()));
        editor.undo();
        require(same(editor.box(), {10, 20, 100, 180}), "undo did not restore the box");
        editor.undo();
        editor.undo();
        require(same(editor.box(), setup.start) && !editor.canUndo() && editor.canRedo(),
                "undo did not go back to the start");
        editor.redo();
        require(same(editor.box(), {10, 20, 95, 180}), "redo did not redo the drag");
        editor.reset();
        require(same(editor.box(), setup.start) && !editor.changed(), "reset did not reset");
        drag(editor, map, Part::Inside, {50, 100}, {70, 150});
        require(same(editor.box(), {20, 40, 100, 200}),
                "a move left the page: " + text(editor.box()));
        editor.reset();
        drag(editor, map, Part::Inside, {50, 100}, {45, 130}, {true, false});
        require(same(editor.box(), {10, 40, 90, 200}),
                "Shift did not keep a move to one axis: " + text(editor.box()));
        editor.reset();
        drag(editor, map, Part::BottomRight, {90, 180}, {70, 150}, {true, false});
        const auto box = editor.box();
        require(near((box[2] - box[0]) / (box[3] - box[1]), 80. / 160.) && near(box[0], 10) &&
                    near(box[1], 20),
                "Shift did not keep the box's shape: " + text(box));
        editor.reset();
        drag(editor, map, Part::Right, {90, 100}, {95, 100}, {false, true});
        require(same(editor.box(), {5, 20, 95, 180}), "Option did not resize from the centre");
        editor.reset();
        drag(editor, map, Part::TopLeft, {10, 20}, {-10, -10}, {true, true});
        require(same(editor.box(), {0, 0, 100, 200}),
                "Shift-Option did not keep the shape within the page: " + text(editor.box()));
        editor.reset();
        drag(editor, map, Part::Outside, {30, 60}, {50, 70});
        require(same(editor.box(), {30, 60, 50, 70}),
                "a new box was not drawn: " + text(editor.box()));
        drag(editor, map, Part::Outside, {30, 60}, {50, 70}, {true, false});
        require(same(editor.box(), {30, 60, 50, 80}), "a new Shift box is not square");
        drag(editor, map, Part::Outside, {30, 60}, {30.5, 60.5});
        require(near(editor.box()[2] - editor.box()[0], 4) &&
                    near(editor.box()[3] - editor.box()[1], 4),
                "a tiny new box is not made the smallest box");
        editor.reset();
        editor.nudge({1, 0});
        editor.nudge({1, 0});
        editor.nudge({0, -30});
        require(same(editor.box(), {12, 0, 92, 160}),
                "the nudges went wrong: " + text(editor.box()));
        editor.undo();
        require(same(editor.box(), setup.start), "a run of nudges was not one undo step");
        editor.setBox({10.1, 20, 90, 180});
        require(!editor.changed() && same(editor.box(), setup.start),
                "a tenth of a unit counted as a change");
        editor.setBox({10.2, 20, 90, 180});
        require(editor.changed(), "a fifth of a unit did not count as a change");
        editor.restartHere();
        require(!editor.changed(), "the box applied is not where it begins from");
        CropEditor turned(setup);
        const auto quarter = preview(2, 1, 100, 200);
        const auto shown = turned.boxRect(quarter);
        require(turned.partAt({shown.right, (shown.top + shown.bottom) / 2}, quarter, 8, 16) ==
                        Part::Right &&
                    turned.partAt({(shown.left + shown.right) / 2, shown.top}, quarter, 8, 16) ==
                        Part::Top,
                "a turned box's sides are not where they are drawn");
        drag(turned, quarter, Part::Right, {50, 180}, {50, 190});
        drag(turned, quarter, Part::Top, {90, 100}, {95, 100});
        require(same(turned.box(), {10, 20, 95, 190}),
                "a turned box's sides moved the wrong edges: " + text(turned.box()));
        drag(turned, quarter, Part::Top, {95, 100}, {140, 100});
        require(turned.directions(Part::Top, quarter) == 1 &&
                    turned.directions(Part::Right, quarter) == 3,
                "a side at the page's edge shows it can grow");
        auto beyond = setup;
        beyond.start = {-5, 20, 90, 205};
        CropEditor wide(beyond);
        require(!wide.changed() && same(wide.box(), beyond.start),
                "a box beginning beyond the page was moved into it");
        drag(wide, map, Part::Inside, {50, 100}, {40, 90});
        require(near(wide.box()[0], -5) && near(wide.box()[1], 10), "the box left its extent");
        CropEditor reset(setup);
        drag(reset, map, Part::Inside, {50, 100}, {60, 110});
        const auto dragged = reset.box();
        reset.restartAt({-3, 15, 97, 190});
        require(same(reset.box(), {-3, 15, 97, 190}) && !reset.changed() &&
                    same(reset.setup().start, reset.box()) && near(reset.setup().extent[0], -3),
                "the box did not begin anew at the automatic crop: " + text(reset.box()));
        reset.undo();
        require(same(reset.box(), dragged) && reset.changed(),
                "undo did not return the box from the automatic crop");
        std::cout << "crop editor checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "crop editor check: " << error.what() << '\n';
        return 1;
    }
}
