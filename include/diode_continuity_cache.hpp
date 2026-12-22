#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace rlc2ss {

// Each key maps to one pair of slots. Only keys in the same pair compete
// for space, so a lookup checks at most two entries regardless of capacity.
// Multiple diode masks can be valid, so the warm start and eviction order
// must be part of the model state restored by DbgGui.
template <size_t Capacity = 1024>
class DiodeContinuityCache {
  public:
    // The key omits current magnitudes and component values. The caller
    // must revalidate a hit against the instantaneous circuit conditions.
    std::optional<uint64_t> find(uint64_t key) {
        auto& set = setFor(key);
        for (unsigned i = 0; i < 2; ++i) {
            auto const& entry = set.entries[i];
            if (entry.valid && entry.key.value() == key) {
                set.lru = 1 - i;
                return entry.mask.value();
            }
        }
        return std::nullopt;
    }

    void store(uint64_t key, uint64_t mask) {
        auto& set = setFor(key);
        unsigned i = set.lru;
        // Revalidation may reject a hit. Replace that key in place.
        auto const& other = set.entries[1 - i];
        if (other.valid && other.key.value() == key) {
            i = 1 - i;
        }
        set.entries[i] = {Word(key), Word(mask), true};
        set.lru = 1 - i;
    }

  private:
    static_assert(Capacity >= 2 && std::has_single_bit(Capacity));
    static constexpr size_t SET_COUNT = Capacity / 2;

    // Snapshot numbers pass through double. Store each 64-bit value in two
    // exactly representable halves, including masks with high diode bits set.
    struct Word {
        uint32_t low;
        uint32_t high;

        explicit Word(uint64_t value = 0)
            : low(static_cast<uint32_t>(value)), high(static_cast<uint32_t>(value >> 32)) {}

        uint64_t value() const { return (uint64_t{high} << 32) | low; }
    };

    struct Entry {
        Word key;
        Word mask;
        bool valid = false;
    };

    struct Set {
        Entry entries[2];
        // After using slot i, the other slot (1 - i) is either empty or
        // least recently used, making it the next replacement candidate.
        unsigned lru = 0;
    };

    Set m_sets[SET_COUNT];

    Set& setFor(uint64_t key) {
        // Use the high bits of a multiplicative hash to spread related switch masks.
        if constexpr (SET_COUNT == 1) {
            return m_sets[0];
        } else {
            return m_sets[(key * 0x9e3779b97f4a7c15ULL) >> (64 - std::countr_zero(SET_COUNT))];
        }
    }
};

} // namespace rlc2ss
