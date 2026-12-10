#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "rsc/math/vec.hpp"

namespace rsc {

struct MeshLocalFrame {
  Vec3A translation;
  std::vector<Vec3A> vertices;
};

std::optional<MeshLocalFrame>
goal_local_frame(uint32_t hash, const std::vector<uint8_t> &source,
                 const std::vector<Vec3A> &world);

}
