#pragma once

namespace dewarper::detail {
struct ContentMaterial {
    int candidate = 0;
    int balance = 0;
    int overlap = 0;

    void observe(int label) {
        if (!label)
            return;
        if (!balance) {
            candidate = label;
            balance = 1;
        } else if (label == candidate)
            ++balance;
        else
            --balance;
    }

    void verify(int label) {
        if (candidate && label == candidate)
            ++overlap;
    }
};
} // namespace dewarper::detail
