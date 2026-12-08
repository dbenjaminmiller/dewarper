#include "../src/gui/update_feeds.hpp"
#include <iostream>

int main() {
    using dewarper::gui::updates::feed;
    if (feed(false) != "https://example.com/updates/appcast-windows.xml" ||
        feed(true) != "https://example.com/updates/appcast-windows-beta.xml") {
        std::cerr << "the feeds read back as " << feed(false) << " and " << feed(true) << '\n';
        return 1;
    }
    std::cout << "Windows update feeds: the releases' without pre-releases, the other with them\n";
    return 0;
}
