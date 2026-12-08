#include "accessible_items.hpp"
#include <wx/translation.h>
#include <gtk/gtk.h>
#include <map>
#include <string>
#include <vector>
#include <utility>

namespace {
using namespace dewarper::gui;
struct ItemState {
    std::weak_ptr<AccessibleItems> items;
    int index = -1;
    wxString identity;
    std::string name, description, action_name;
    std::vector<AtkObject *> children;
    bool observed = false, synchronizing = false, notify_pending = false, structure_dirty = true;
    int focused = -1;
    wxString focused_identity;
};
struct DewarperAccessible {
    AtkObject parent;
    ItemState *state;
};
struct DewarperAccessibleClass {
    AtkObjectClass parent;
};
void componentInterface(AtkComponentIface *);
void actionInterface(AtkActionIface *);
void selectionInterface(AtkSelectionIface *);
G_DEFINE_TYPE_WITH_CODE(DewarperAccessible, dewarper_accessible, ATK_TYPE_OBJECT,
                        G_IMPLEMENT_INTERFACE(ATK_TYPE_COMPONENT, componentInterface)
                            G_IMPLEMENT_INTERFACE(ATK_TYPE_ACTION, actionInterface)
                                G_IMPLEMENT_INTERFACE(ATK_TYPE_SELECTION, selectionInterface))

ItemState &state(gpointer object) { return *reinterpret_cast<DewarperAccessible *>(object)->state; }
std::optional<AccessibleItem> item(gpointer object) {
    const auto &node = state(object);
    const auto items = node.items.lock();
    const auto value = items && node.index >= 0 ? items->get(node.index) : std::nullopt;
    return value && value->identity == node.identity ? value : std::nullopt;
}
bool activate(gpointer object, AccessibleSelection selection) {
    const auto &node = state(object);
    const auto items = node.items.lock();
    return items && node.index >= 0 && items->activate(node.index, node.identity, selection);
}
AtkObject *makeObject(const std::shared_ptr<AccessibleItems> &items, int index) {
    auto *object = ATK_OBJECT(g_object_new(dewarper_accessible_get_type(), nullptr));
    auto &node = state(object);
    node.items = items;
    node.index = index;
    if (index >= 0)
        node.identity = items->item(index).identity;
    atk_object_set_role(object, index < 0
                                    ? (items->list ? ATK_ROLE_LIST : ATK_ROLE_PANEL)
                                    : (items->list ? ATK_ROLE_LIST_ITEM : ATK_ROLE_PUSH_BUTTON));
    return object;
}
AtkObject *controlsOf(AtkObject *object) {
    const auto &node = state(object);
    const auto items = node.items.lock();
    if (node.index >= 0 || !items || !items->window || items->window->GetChildren().empty())
        return nullptr;
    auto *own = GTK_WIDGET(items->window->GetHandle());
    auto *holder = gtk_widget_get_parent(
        GTK_WIDGET(items->window->GetChildren().GetFirst()->GetData()->GetHandle()));
    return holder && holder != own && gtk_widget_get_parent(holder) == own
               ? gtk_widget_get_accessible(holder)
               : nullptr;
}
void releaseChild(AtkObject *child) {
    atk_object_set_parent(child, nullptr);
    g_object_unref(child);
}
void synchronizeChildren(AtkObject *object, bool notify = false) {
    const std::unique_ptr<AtkObject, decltype(&g_object_unref)> keepalive(
        ATK_OBJECT(g_object_ref(object)), g_object_unref);
    auto &node = state(object);
    node.notify_pending = node.notify_pending || notify;
    if (node.synchronizing)
        return;
    const auto current = node.items.lock();
    const auto count = current && current->window && node.index < 0 ? current->count() : 0;
    if (!node.structure_dirty && !node.notify_pending && count == node.children.size())
        return;
    struct Synchronizing {
        bool &value;
        explicit Synchronizing(bool &value) : value(value) { value = true; }
        ~Synchronizing() { value = false; }
    } synchronizing(node.synchronizing);
    do {
        const bool announce = std::exchange(node.notify_pending, false);
        node.structure_dirty = false;
        const auto items = node.items.lock();
        const auto count = items && items->window && node.index < 0 ? items->count() : 0;
        std::vector<AtkObject *> next;
        std::vector<std::pair<std::size_t, AtkObject *>> removed, added;
        next.reserve(count);
        for (std::size_t index = 0; index < node.children.size(); ++index)
            if (index >= count || !item(node.children[index]))
                removed.emplace_back(index, node.children[index]);
        for (std::size_t index = 0; index < count; ++index) {
            if (index < node.children.size() && item(node.children[index])) {
                next.push_back(node.children[index]);
                continue;
            }
            auto *child = makeObject(items, static_cast<int>(index));
            atk_object_set_parent(child, object);
            next.push_back(child);
            added.emplace_back(index, child);
        }
        node.children = std::move(next);
        for (auto entry = removed.rbegin(); entry != removed.rend(); ++entry) {
            atk_object_set_parent(entry->second, nullptr);
            if (announce)
                g_signal_emit_by_name(object, "children-changed::remove",
                                      static_cast<guint>(entry->first), entry->second);
            g_object_unref(entry->second);
        }
        if (announce)
            for (const auto &entry : added)
                g_signal_emit_by_name(object, "children-changed::add",
                                      static_cast<guint>(entry.first), entry.second);
    } while (node.notify_pending);
}

void notifyFocus(AtkObject *object) {
    const std::unique_ptr<AtkObject, decltype(&g_object_unref)> keepalive(
        ATK_OBJECT(g_object_ref(object)), g_object_unref);
    auto &node = state(object);
    if (!node.observed)
        return;
    synchronizeChildren(object);
    const auto items = node.items.lock();
    const auto index = items ? items->focusedIndex() : std::nullopt;
    const auto value =
        index && *index < node.children.size() ? item(node.children[*index]) : std::nullopt;
    const int focused = value ? static_cast<int>(*index) : -1;
    const auto identity = value ? value->identity : wxString();
    if (node.focused == focused && node.focused_identity == identity)
        return;
    const int previous = std::exchange(node.focused, focused);
    const auto previous_identity = std::exchange(node.focused_identity, identity);
    const std::unique_ptr<AtkObject, decltype(&g_object_unref)> target(
        focused < 0 ? nullptr : ATK_OBJECT(g_object_ref(node.children[focused])), g_object_unref);
    if (previous >= 0 && static_cast<std::size_t>(previous) < node.children.size())
        if (const auto value = item(node.children[previous]);
            value && value->identity == previous_identity)
            atk_object_notify_state_change(node.children[previous], ATK_STATE_FOCUSED, false);
    if (target)
        if (const auto value = item(target.get()); value && value->focused)
            atk_object_notify_state_change(target.get(), ATK_STATE_FOCUSED, true);
}
void dewarper_accessible_init(DewarperAccessible *object) { object->state = new ItemState; }
void dewarper_accessible_class_init(DewarperAccessibleClass *klass) {
    G_OBJECT_CLASS(klass)->finalize = [](GObject *object) {
        auto &node = state(object);
        for (auto *child : node.children)
            releaseChild(child);
        delete &node;
        G_OBJECT_CLASS(dewarper_accessible_parent_class)->finalize(object);
    };
    auto *accessible = ATK_OBJECT_CLASS(klass);
    accessible->get_name = [](AtkObject *object) -> const gchar * {
        auto &node = state(object);
        const auto items = node.items.lock();
        const auto value = item(object);
        node.name = (node.index < 0 && items ? items->name
                     : value                 ? value->name
                                             : wxString())
                        .utf8_str()
                        .data();
        return node.name.c_str();
    };
    accessible->get_description = [](AtkObject *object) -> const gchar * {
        auto &node = state(object);
        const auto value = item(object);
        node.description = value ? value->value.utf8_str().data() : "";
        return node.description.c_str();
    };
    accessible->get_n_children = [](AtkObject *object) -> gint {
        auto &node = state(object);
        node.observed = true;
        synchronizeChildren(object);
        return static_cast<int>(node.children.size()) + (controlsOf(object) ? 1 : 0);
    };
    accessible->ref_child = [](AtkObject *object, gint index) -> AtkObject * {
        auto &node = state(object);
        node.observed = true;
        if (index >= 0 && static_cast<std::size_t>(index) < node.children.size() &&
            !item(node.children[index]))
            node.structure_dirty = true;
        synchronizeChildren(object);
        const auto &children = node.children;
        if (index >= 0 && static_cast<std::size_t>(index) < children.size())
            return ATK_OBJECT(g_object_ref(children[index]));
        auto *controls = controlsOf(object);
        return controls && static_cast<std::size_t>(index) == children.size()
                   ? ATK_OBJECT(g_object_ref(controls))
                   : nullptr;
    };
    accessible->get_index_in_parent = [](AtkObject *object) -> gint {
        const auto &node = state(object);
        if (node.index >= 0)
            return item(object) ? node.index : -1;
        auto *parent = atk_object_get_parent(object);
        if (!parent)
            return -1;
        for (int index = 0; index < atk_object_get_n_accessible_children(parent); ++index) {
            auto *child = atk_object_ref_accessible_child(parent, index);
            const bool found = child == object;
            if (child)
                g_object_unref(child);
            if (found)
                return index;
        }
        return -1;
    };
    accessible->get_parent = [](AtkObject *object) -> AtkObject * {
        const auto &node = state(object);
        if (node.index >= 0)
            return ATK_OBJECT_CLASS(dewarper_accessible_parent_class)->get_parent(object);
        const auto items = node.items.lock();
        if (!items || !items->window)
            return nullptr;
        auto *parent = gtk_widget_get_parent(GTK_WIDGET(items->window->GetHandle()));
        return parent ? gtk_widget_get_accessible(parent) : nullptr;
    };
    accessible->ref_state_set = [](AtkObject *object) -> AtkStateSet * {
        auto *result = atk_state_set_new();
        const auto &node = state(object);
        const auto items = node.items.lock();
        const auto value = item(object);
        if (!items || !items->window || (node.index >= 0 && !value)) {
            atk_state_set_add_state(result, ATK_STATE_DEFUNCT);
            return result;
        }
        atk_state_set_add_state(result, ATK_STATE_FOCUSABLE);
        if (items->window->IsShownOnScreen())
            atk_state_set_add_state(result, ATK_STATE_VISIBLE);
        if (items->window->IsShownOnScreen() &&
            (node.index < 0 || (value && items->window->GetClientRect().Intersects(value->bounds))))
            atk_state_set_add_state(result, ATK_STATE_SHOWING);
        if (items->window->IsEnabled() && (node.index < 0 || (value && value->enabled))) {
            atk_state_set_add_state(result, ATK_STATE_ENABLED);
            atk_state_set_add_state(result, ATK_STATE_SENSITIVE);
        }
        if (value) {
            atk_state_set_add_state(result, ATK_STATE_SELECTABLE);
            if (value->selected)
                atk_state_set_add_state(result, ATK_STATE_SELECTED);
            if (value->focused && items->window->HasFocus())
                atk_state_set_add_state(result, ATK_STATE_FOCUSED);
        }
        return result;
    };
}
void componentInterface(AtkComponentIface *iface) {
    iface->get_extents = [](AtkComponent *object, gint *x, gint *y, gint *width, gint *height,
                            AtkCoordType coordinates) {
        *x = *y = *width = *height = 0;
        const auto &node = state(object);
        const auto items = node.items.lock();
        const auto value = item(object);
        if (!items || !items->window || (node.index >= 0 && !value))
            return;
        auto rect = value ? value->bounds : items->window->GetClientRect();
        auto position = items->window->ClientToScreen(rect.GetPosition());
        if (coordinates == ATK_XY_WINDOW)
            position = wxGetTopLevelParent(items->window)->ScreenToClient(position);
#if ATK_CHECK_VERSION(2, 30, 0)
        else if (coordinates == ATK_XY_PARENT)
            position =
                value ? rect.GetPosition() : items->window->GetParent()->ScreenToClient(position);
#endif
        *x = position.x;
        *y = position.y;
        *width = rect.width;
        *height = rect.height;
    };
    iface->grab_focus = [](AtkComponent *object) -> gboolean {
        const auto &node = state(object);
        if (node.index < 0) {
            const auto items = node.items.lock();
            if (!items || !items->window || !items->window->IsEnabled())
                return false;
            items->window->SetFocus();
            return true;
        }
        return activate(object, AccessibleSelection::Focus);
    };
}
void actionInterface(AtkActionIface *iface) {
    iface->get_n_actions = [](AtkAction *object) -> gint {
        const auto items = state(object).items.lock();
        return item(object) ? (items && items->show_menu ? 2 : 1) : 0;
    };
    iface->get_name = [](AtkAction *object, gint index) -> const gchar * {
        if (index < 0 || index >= atk_action_get_n_actions(object))
            return nullptr;
        return index == 0 ? "select" : "popup";
    };
    iface->get_localized_name = [](AtkAction *object, gint index) -> const gchar * {
        if (index < 0 || index >= atk_action_get_n_actions(object))
            return nullptr;
        auto &action = state(object).action_name;
        if (index == 0)
            action = _("Select").utf8_str().data();
        else
            action = _("Show context menu").utf8_str().data();
        return action.c_str();
    };
    iface->do_action = [](AtkAction *object, gint index) -> gboolean {
        if (index == 0)
            return activate(object, AccessibleSelection::Replace);
        const auto &node = state(object);
        return index == 1 && node.index >= 0 &&
               queueAccessibleMenu(node.items.lock(), node.index, node.identity);
    };
}
void selectionInterface(AtkSelectionIface *iface) {
    iface->clear_selection = [](AtkSelection *object) -> gboolean {
        const auto items = state(object).items.lock();
        if (!items || !items->window || !items->list)
            return false;
        for (std::size_t index = 0; index < items->count(); ++index) {
            const auto value = items->get(index);
            if (value && value->selected &&
                !items->activate(index, value->identity, AccessibleSelection::Remove))
                return false;
        }
        return true;
    };
    iface->select_all_selection = [](AtkSelection *object) -> gboolean {
        const auto items = state(object).items.lock();
        if (!items || !items->window || !items->list)
            return false;
        for (std::size_t index = 0; index < items->count(); ++index) {
            const auto value = items->get(index);
            if (value && !value->selected &&
                !items->activate(index, value->identity, AccessibleSelection::Add))
                return false;
        }
        return true;
    };
    iface->add_selection = [](AtkSelection *object, gint index) -> gboolean {
        auto *child = atk_object_ref_accessible_child(ATK_OBJECT(object), index);
        const bool result = child && activate(child, AccessibleSelection::Add);
        if (child)
            g_object_unref(child);
        return result;
    };
    iface->is_child_selected = [](AtkSelection *object, gint index) -> gboolean {
        const auto items = state(object).items.lock();
        const auto value = items && index >= 0 ? items->get(index) : std::nullopt;
        return value && value->selected;
    };
    iface->get_selection_count = [](AtkSelection *object) -> gint {
        const auto items = state(object).items.lock();
        int count = 0;
        if (items && items->window)
            for (std::size_t index = 0; index < items->count(); ++index)
                count += items->item(index).selected;
        return count;
    };
    iface->ref_selection = [](AtkSelection *object, gint selected) -> AtkObject * {
        const auto items = state(object).items.lock();
        if (items && items->window && selected >= 0)
            for (std::size_t index = 0; index < items->count(); ++index)
                if (items->item(index).selected && selected-- == 0)
                    return atk_object_ref_accessible_child(ATK_OBJECT(object), index);
        return nullptr;
    };
    iface->remove_selection = [](AtkSelection *object, gint selected) -> gboolean {
        auto *child = atk_selection_ref_selection(object, selected);
        const bool result = child && activate(child, AccessibleSelection::Remove);
        if (child)
            g_object_unref(child);
        return result;
    };
}

using GetAccessible = AtkObject *(*)(GtkWidget *);
std::map<GType, GetAccessible> originalProviders;
constexpr const char *providerKey = "dewarper-accessible-items";
AtkObject *accessibleFor(GtkWidget *widget) {
    if (auto *object = g_object_get_data(G_OBJECT(widget), providerKey))
        return ATK_OBJECT(object);
    for (GType type = G_OBJECT_TYPE(widget); type; type = g_type_parent(type))
        if (const auto found = originalProviders.find(type); found != originalProviders.end())
            return found->second(widget);
    return nullptr;
}
} // namespace

namespace dewarper::gui {
void installAccessibleItems(const std::shared_ptr<AccessibleItems> &items) {
    auto *widget = GTK_WIDGET(items->window->GetHandle());
    auto *klass = GTK_WIDGET_GET_CLASS(widget);
    if (klass->get_accessible != accessibleFor) {
        originalProviders.emplace(G_OBJECT_TYPE(widget), klass->get_accessible);
        klass->get_accessible = accessibleFor;
    }
    g_object_set_data_full(G_OBJECT(widget), providerKey, makeObject(items, -1), g_object_unref);
}
void notifyAccessibleItems(const std::shared_ptr<AccessibleItems> &items, bool structure) {
    if (!items || !items->window)
        return;
    auto *widget = GTK_WIDGET(items->window->GetHandle());
    auto *object = static_cast<AtkObject *>(g_object_get_data(G_OBJECT(widget), providerKey));
    if (!object)
        return;
    const std::unique_ptr<AtkObject, decltype(&g_object_unref)> keepalive(
        ATK_OBJECT(g_object_ref(object)), g_object_unref);
    if (structure) {
        state(object).structure_dirty = true;
        if (state(object).observed)
            synchronizeChildren(object, true);
        g_signal_emit_by_name(object, "visible-data-changed");
    } else
        g_signal_emit_by_name(object, "selection-changed");
    notifyFocus(object);
}
} // namespace dewarper::gui
