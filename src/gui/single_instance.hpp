#pragma once

#include <wx/arrstr.h>
#include <wx/ipc.h>
#include <wx/snglinst.h>

#include <functional>
#include <memory>

namespace dewarper::gui {
class SingleInstance {
  public:
    using Opened = std::function<void(const wxArrayString &files, const wxString &activation)>;

    SingleInstance();
    bool handOver(const wxArrayString &files);
    void serve(Opened opened);

  private:
    wxSingleInstanceChecker checker_;
    std::unique_ptr<wxServer> server_;
};
} // namespace dewarper::gui
