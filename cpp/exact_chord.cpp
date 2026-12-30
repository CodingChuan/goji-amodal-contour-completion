#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

struct Point {
    int x;
    int y;
    int component;
};

static bool inside(const int32_t* grid, int width, Point a, Point b) {
    int x = a.x;
    int y = a.y;
    const int nx = std::abs(b.x - x);
    const int ny = b.y - y;
    const int sx = (b.x > x) - (b.x < x);
    int ix = 0;
    int iy = 0;
    while (ix < nx || iy < ny) {
        if (ix == nx) {
            ++y;
            ++iy;
        } else if (iy == ny) {
            x += sx;
            ++ix;
        } else {
            const int vertical = (2 * ix + 1) * ny;
            const int horizontal = (2 * iy + 1) * nx;
            if (vertical < horizontal) {
                x += sx;
                ++ix;
            } else if (vertical > horizontal) {
                ++y;
                ++iy;
            } else {
                if (!grid[y * width + x + sx] || !grid[(y + 1) * width + x]) {
                    return false;
                }
                x += sx;
                ++y;
                ++ix;
                ++iy;
            }
        }
        if (!grid[y * width + x]) {
            return false;
        }
    }
    return true;
}

extern "C" int exact_chord(const int32_t* grid, int width, int height, int32_t* ends) {
    std::vector<Point> points;
    int count = 0;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int id = grid[y * width + x];
            if (id > 0) {
                points.push_back({x, y, id});
                count = std::max(count, id);
            }
        }
    }
    std::vector<std::vector<int>> components(count + 1);
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        components[points[i].component].push_back(i);
    }
    int maximum = 0;
    int best_i = -1;
    int best_j = -1;
    for (const auto& members : components) {
        const int n = static_cast<int>(members.size());
        if (n < 2) {
            continue;
        }
        std::vector<int> suffix_min_x(n);
        std::vector<int> suffix_max_x(n);
        suffix_min_x[n - 1] = suffix_max_x[n - 1] = points[members.back()].x;
        for (int k = n - 2; k >= 0; --k) {
            const int x = points[members[k]].x;
            suffix_min_x[k] = std::min(x, suffix_min_x[k + 1]);
            suffix_max_x[k] = std::max(x, suffix_max_x[k + 1]);
        }
        for (int k = 0; k < n - 1; ++k) {
            const int i = members[k];
            const auto a = points[i];
            const int dx = std::max(a.x - suffix_min_x[k + 1], suffix_max_x[k + 1] - a.x);
            const int dy = points[members.back()].y - a.y;
            if (dx * dx + dy * dy < maximum) {
                continue;
            }
            for (int m = n - 1; m > k; --m) {
                const int j = members[m];
                const auto b = points[j];
                const int delta_x = b.x - a.x;
                const int delta_y = b.y - a.y;
                const int squared = delta_x * delta_x + delta_y * delta_y;
                const bool earlier = i < best_i || (i == best_i && j < best_j);
                if (squared < maximum || (squared == maximum && !earlier)) {
                    continue;
                }
                if (inside(grid, width, a, b)) {
                    maximum = squared;
                    best_i = i;
                    best_j = j;
                }
            }
        }
    }
    if (best_i >= 0) {
        const auto a = points[best_i];
        const auto b = points[best_j];
        ends[0] = a.x;
        ends[1] = a.y;
        ends[2] = b.x;
        ends[3] = b.y;
    }
    return maximum;
}
