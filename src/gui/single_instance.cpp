#include "single_instance.hpp"
#include "desktop_integration.hpp"

#include <wx/log.h>
#include <wx/utils.h>
#ifdef __WXGTK__
#include <glib.h>
#endif

#include <utility>

namespace dewarper::gui {
namespace {
const wxString kTopic = "open";

#ifdef __WXGTK__
wxString folder() { return wxString::FromUTF8(g_get_user_runtime_dir()) + "/"; }
#else
wxString folder() { return {}; }
#endif

wxString instanceName() { return "dewarper-" + wxGetUserId(); }

class Connection final : public wxConnection {
  public:
    explicit Connection(SingleInstance::Opened opened) : opened_(std::move(opened)) {}

    bool OnExecute(const wxString &, const void *data, size_t size, wxIPCFormat format) override {
        auto lines = wxSplit(GetTextFromData(data, size, format), '\n', '\0');
        const wxString activation = lines.empty() ? wxString() : lines[0];
        if (!lines.empty())
            lines.RemoveAt(0);
        opened_(lines, activation);
        return true;
    }

  private:
    SingleInstance::Opened opened_;
};

class Server final : public wxServer {
  public:
    explicit Server(SingleInstance::Opened opened) : opened_(std::move(opened)) {}

    wxConnectionBase *OnAcceptConnection(const wxString &topic) override {
        return topic == kTopic ? new Connection(opened_) : nullptr;
    }

  private:
    SingleInstance::Opened opened_;
};
} // namespace

SingleInstance::SingleInstance() {
    wxLogNull quiet;
    checker_.Create(instanceName() + ".lock", folder());
}

bool SingleInstance::handOver(const wxArrayString &files) {
    if (!checker_.IsAnotherRunning())
        return false;
    wxArrayString lines(files);
    lines.Insert(launchActivation(), 0);
    wxLogNull quiet;
    wxClient client;
    for (int attempt = 0; attempt < 100; ++attempt, wxMilliSleep(100))
        if (const std::unique_ptr<wxConnectionBase> connection{
                client.MakeConnection("localhost", folder() + instanceName(), kTopic)})
            return connection->Execute(wxJoin(lines, '\n', '\0'));
    return false;
}

void SingleInstance::serve(Opened opened) {
    if (checker_.IsAnotherRunning())
        return;
    wxLogNull quiet;
    server_ = std::make_unique<Server>(std::move(opened));
    if (!server_->Create(folder() + instanceName()))
        server_.reset();
}
} // namespace dewarper::gui
