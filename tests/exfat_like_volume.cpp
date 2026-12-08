#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern "C" __attribute__((visibility("default"))) const int dewarper_exfat_like_volume = 1;

namespace {
bool refuses(const char *what) {
    const char *refused = getenv("DEWARPER_TEST_REFUSE");
    return refused && strstr(refused, what);
}
int refuse(int error) {
    errno = error;
    return -1;
}
int exfatRenamex(const char *from, const char *to, unsigned int flags) {
    return (flags & RENAME_EXCL) && refuses("rename-excl") ? refuse(ENOTSUP)
                                                           : renamex_np(from, to, flags);
}
int exfatLink(const char *from, const char *to) {
    return refuses("link") ? refuse(ENOTSUP) : link(from, to);
}
int exfatLinkat(int from_folder, const char *from, int to_folder, const char *to, int flags) {
    return refuses("link") ? refuse(ENOTSUP) : linkat(from_folder, from, to_folder, to, flags);
}
int exfatRename(const char *from, const char *to) {
    return refuses("replace") ? refuse(EIO) : rename(from, to);
}
int exfatRenameat(int from_folder, const char *from, int to_folder, const char *to) {
    return refuses("replace") ? refuse(EIO) : renameat(from_folder, from, to_folder, to);
}
} // namespace

struct Interposition {
    const void *replacement;
    const void *replaced;
};
__attribute__((used, section("__DATA,__interpose"))) static Interposition interpositions[] = {
    {reinterpret_cast<const void *>(&exfatRenamex), reinterpret_cast<const void *>(&renamex_np)},
    {reinterpret_cast<const void *>(&exfatLink), reinterpret_cast<const void *>(&link)},
    {reinterpret_cast<const void *>(&exfatLinkat), reinterpret_cast<const void *>(&linkat)},
    {reinterpret_cast<const void *>(&exfatRename), reinterpret_cast<const void *>(&rename)},
    {reinterpret_cast<const void *>(&exfatRenameat), reinterpret_cast<const void *>(&renameat)}};
