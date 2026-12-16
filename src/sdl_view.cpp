#include "paths.hpp"
/* Native window. It steps the same C++ match as the pygame --cpp path
   and draws the map with the sprite sheets in aoe2_revised/assets.
   It does not draw the pygame panels. Scrubbing lives in the pygame window.
   Without the sprite package it draws plain shapes in each owner's colour, and
   AOE2VIEW_SHOT=file.png renders one frame without opening a window. */
#include "json.hpp"
#include "live_api.h"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void* sdl = nullptr;

template <class T>
T sym(const char* name) {
    return reinterpret_cast<T>(dlsym(sdl, name));
}

using FnInit = int (*)(uint32_t);
using FnQuit = void (*)();
using FnWindow = void* (*)(const char*, int, int, int, int, uint32_t);
using FnRenderer = void* (*)(void*, int, uint32_t);
using FnTexture = void* (*)(void*, uint32_t, int, int, int);
using FnUpdate = int (*)(void*, const void*, const void*, int);
using FnClear = int (*)(void*);
using FnCopy = int (*)(void*, void*, const void*, const void*);
using FnPresent = void (*)(void*);
using FnPoll = int (*)(void*);
using FnDestroy = void (*)(void*);
using FnTitle = void (*)(void*, const char*);
using FnTicks = uint32_t (*)();
using FnError = const char* (*)();
using FnDelay = void (*)(uint32_t);

FnInit SDL_Init;
FnQuit SDL_Quit;
FnWindow SDL_CreateWindow;
FnRenderer SDL_CreateRenderer;
FnTexture SDL_CreateTexture;
FnUpdate SDL_UpdateTexture;
FnClear SDL_RenderClear;
FnCopy SDL_RenderCopy;
FnPresent SDL_RenderPresent;
FnPoll SDL_PollEvent;
FnDestroy SDL_DestroyTexture;
FnDestroy SDL_DestroyRenderer;
FnDestroy SDL_DestroyWindow;
FnTitle SDL_SetWindowTitle;
FnTicks SDL_GetTicks;
FnError SDL_GetError;
FnDelay SDL_Delay;

constexpr uint32_t SDL_INIT_VIDEO = 0x00000020u;
constexpr int SDL_WINDOWPOS_CENTERED = 0x2FFF0000;
constexpr uint32_t SDL_RENDERER_SOFTWARE = 0x00000001u;
constexpr int SDL_TEXTUREACCESS_STREAMING = 1;
constexpr uint32_t SDL_QUIT = 0x100;
constexpr uint32_t SDL_KEYDOWN = 0x300;
constexpr uint32_t SDL_MOUSEWHEEL = 0x403;
constexpr uint32_t PIXELFORMAT_ARGB8888 = 372645892u;

bool load_sdl() {
    sdl = dlopen("libSDL2-2.0.so.0", RTLD_NOW);
    if (!sdl) {
        std::cerr << "SDL2 library: " << dlerror() << "\n";
        return false;
    }
    SDL_Init = sym<FnInit>("SDL_Init");
    SDL_Quit = sym<FnQuit>("SDL_Quit");
    SDL_CreateWindow = sym<FnWindow>("SDL_CreateWindow");
    SDL_CreateRenderer = sym<FnRenderer>("SDL_CreateRenderer");
    SDL_CreateTexture = sym<FnTexture>("SDL_CreateTexture");
    SDL_UpdateTexture = sym<FnUpdate>("SDL_UpdateTexture");
    SDL_RenderClear = sym<FnClear>("SDL_RenderClear");
    SDL_RenderCopy = sym<FnCopy>("SDL_RenderCopy");
    SDL_RenderPresent = sym<FnPresent>("SDL_RenderPresent");
    SDL_PollEvent = sym<FnPoll>("SDL_PollEvent");
    SDL_DestroyTexture = sym<FnDestroy>("SDL_DestroyTexture");
    SDL_DestroyRenderer = sym<FnDestroy>("SDL_DestroyRenderer");
    SDL_DestroyWindow = sym<FnDestroy>("SDL_DestroyWindow");
    SDL_SetWindowTitle = sym<FnTitle>("SDL_SetWindowTitle");
    SDL_GetTicks = sym<FnTicks>("SDL_GetTicks");
    SDL_GetError = sym<FnError>("SDL_GetError");
    SDL_Delay = sym<FnDelay>("SDL_Delay");
    return SDL_Init && SDL_CreateWindow && SDL_CreateRenderer && SDL_CreateTexture && SDL_PollEvent;
}

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
};

int paeth(int a, int b, int c) {
    int p = a + b - c;
    int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

bool decode_png(const std::string& path, Image& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<uint8_t> file;
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n < 8) {
        std::fclose(f);
        return false;
    }
    file.resize(static_cast<size_t>(n));
    if (std::fread(file.data(), 1, file.size(), f) != file.size()) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    if (std::memcmp(file.data(), "\x89PNG\r\n\x1a\n", 8) != 0) return false;
    int width = 0, height = 0, bit = 0, color = 0, inter = 0;
    std::vector<uint8_t> idat;
    size_t i = 8;
    while (i + 8 <= file.size()) {
        uint32_t len = (file[i] << 24) | (file[i + 1] << 16) | (file[i + 2] << 8) | file[i + 3];
        std::string type(reinterpret_cast<char*>(file.data() + i + 4), 4);
        if (i + 12 + len > file.size()) return false;
        const uint8_t* data = file.data() + i + 8;
        if (type == "IHDR" && len >= 13) {
            width = (data[0] << 24) | (data[1] << 16) | (data[2] << 8) | data[3];
            height = (data[4] << 24) | (data[5] << 16) | (data[6] << 8) | data[7];
            bit = data[8];
            color = data[9];
            inter = data[12];
        } else if (type == "IDAT") {
            idat.insert(idat.end(), data, data + len);
        } else if (type == "IEND") {
            break;
        }
        i += 12 + len;
    }
    if (width <= 0 || height <= 0 || bit != 8 || inter != 0 || (color != 2 && color != 6)) return false;
    int bpp = color == 6 ? 4 : 3;
    uLongf bound = static_cast<uLongf>((width * bpp + 1) * height);
    std::vector<uint8_t> raw(bound);
    if (uncompress(raw.data(), &bound, idat.data(), idat.size()) != Z_OK) return false;
    out.w = width;
    out.h = height;
    out.rgba.assign(static_cast<size_t>(width * height * 4), 255);
    std::vector<uint8_t> prev(static_cast<size_t>(width * bpp), 0), cur(static_cast<size_t>(width * bpp), 0);
    size_t at = 0;
    for (int y = 0; y < height; ++y) {
        if (at >= bound) return false;
        int filter = raw[at++];
        if (at + static_cast<size_t>(width * bpp) > bound) return false;
        for (int x = 0; x < width * bpp; ++x) {
            int left = x >= bpp ? cur[x - bpp] : 0;
            int up = prev[x];
            int ul = x >= bpp ? prev[x - bpp] : 0;
            int v = raw[at++];
            if (filter == 1) v += left;
            else if (filter == 2) v += up;
            else if (filter == 3) v += (left + up) / 2;
            else if (filter == 4) v += paeth(left, up, ul);
            cur[x] = static_cast<uint8_t>(v);
        }
        for (int x = 0; x < width; ++x) {
            size_t d = static_cast<size_t>((y * width + x) * 4);
            size_t s = static_cast<size_t>(x * bpp);
            out.rgba[d] = cur[s];
            out.rgba[d + 1] = cur[s + 1];
            out.rgba[d + 2] = cur[s + 2];
            out.rgba[d + 3] = bpp == 4 ? cur[s + 3] : 255;
        }
        prev.swap(cur);
    }
    return true;
}

struct Frame {
    int x, y, w, h, ax, ay;
};

struct Sheet {
    Image image;
    std::vector<Frame> frames;
};

std::unordered_map<std::string, Sheet> sheets;
std::string assets;
aoe::Json manifest;

std::string sheet_id(const std::string& key, const char* anim_prefer) {
    return key + "|" + anim_prefer;
}

bool load_sheet(const std::string& key, const char* anim_prefer) {
    if (sheets.count(sheet_id(key, anim_prefer))) return true;
    if (!manifest.has(key)) return false;
    const aoe::Json& spec = manifest[key];
    Sheet sheet;
    if (!decode_png(assets + "/" + spec.str("file"), sheet.image)) return false;
    const aoe::Json* anims = spec.find("anims");
    if (!anims) return false;
    const aoe::Json* anim = anims->find(anim_prefer);
    if (!anim) anim = anims->find("idle");
    if (!anim) anim = anims->find("walk");
    if (!anim && !anims->o.empty()) anim = &anims->o[0].second;
    if (!anim) return false;
    const aoe::Json* dirs = anim->find("dirs");
    const aoe::Json* list = dirs ? dirs->find("0") : nullptr;
    if (!list) return false;
    for (const aoe::Json& fr : list->a) {
        if (fr.a.size() < 6) continue;
        sheet.frames.push_back(Frame{
            static_cast<int>(fr[0].n), static_cast<int>(fr[1].n), static_cast<int>(fr[2].n),
            static_cast<int>(fr[3].n), static_cast<int>(fr[4].n), static_cast<int>(fr[5].n)});
    }
    if (sheet.frames.empty()) return false;
    sheets.emplace(sheet_id(key, anim_prefer), std::move(sheet));
    return true;
}

void put(uint32_t* px, int W, int H, int x, int y, uint32_t color) {
    if (x < 0 || y < 0 || x >= W || y >= H) return;
    px[y * W + x] = color;
}

void diamond(uint32_t* px, int W, int H, int cx, int cy, int hw, int hh, uint32_t color) {
    if (hh < 1 || hw < 1) return;
    for (int y = -hh; y <= hh; ++y) {
        int span = hw * (hh - std::abs(y)) / hh;
        int yy = cy + y;
        if (yy < 0 || yy >= H) continue;
        int x0 = std::max(0, cx - span);
        int x1 = std::min(W - 1, cx + span);
        uint32_t* row = px + yy * W;
        for (int x = x0; x <= x1; ++x) row[x] = color;
    }
}

void blit(uint32_t* px, int W, int H, const Sheet& sheet, int frame, int dx, int dy, float scale, int shade) {
    if (sheet.frames.empty() || scale <= 0.05f) return;
    const Frame& fr = sheet.frames[frame % static_cast<int>(sheet.frames.size())];
    int dw = std::max(1, static_cast<int>(fr.w * scale));
    int dh = std::max(1, static_cast<int>(fr.h * scale));
    dx -= static_cast<int>(fr.ax * scale);
    dy -= static_cast<int>(fr.ay * scale);
    for (int y = 0; y < dh; ++y) {
        int sy = fr.y + y * fr.h / dh;
        for (int x = 0; x < dw; ++x) {
            int sx = fr.x + x * fr.w / dw;
            if (sx < 0 || sy < 0 || sx >= sheet.image.w || sy >= sheet.image.h) continue;
            size_t s = static_cast<size_t>((sy * sheet.image.w + sx) * 4);
            uint8_t a = sheet.image.rgba[s + 3];
            if (a < 16) continue;
            uint32_t color = (uint32_t(a) << 24) |
                             (uint32_t(sheet.image.rgba[s] * shade / 100) << 16) |
                             (uint32_t(sheet.image.rgba[s + 1] * shade / 100) << 8) |
                             uint32_t(sheet.image.rgba[s + 2] * shade / 100);
            put(px, W, H, dx + x, dy + y, color);
        }
    }
}

struct Rdr {
    const uint8_t* p;
    int n;
    int i = 0;
    bool ok() const { return i <= n; }
    uint8_t u8() { if (i + 1 > n) { i = n + 1; return 0; } return p[i++]; }
    uint16_t u16() { uint16_t v = u8() | (uint16_t(u8()) << 8); return v; }
    uint32_t u32() {
        uint32_t v = u8() | (uint32_t(u8()) << 8) | (uint32_t(u8()) << 16) | (uint32_t(u8()) << 24);
        return v;
    }
    int i32() { return static_cast<int>(u32()); }
    float f32() {
        uint32_t u = u32();
        float v = 0;
        std::memcpy(&v, &u, 4);
        return v;
    }
    double f64() {
        uint64_t u = 0;
        for (int k = 0; k < 8; ++k) u |= uint64_t(u8()) << (8 * k);
        double v = 0;
        std::memcpy(&v, &u, 8);
        return v;
    }
    std::string str() {
        int nch = u16();
        if (i + nch > n) { i = n + 1; return {}; }
        std::string s(reinterpret_cast<const char*>(p + i), nch);
        i += nch;
        return s;
    }
};

struct DrawEnt {
    float x, y;
    std::string sheet;
    int frame;
    float scale;
    int layer;
    int shade;
    // Drawn when there is no sprite sheet: 1 diamond footprint, 2 round token.
    int shape = 0;
    uint32_t color = 0;
    int w = 1, h = 1;
    // Seat that owns it (0 is Gaia, -1 draws no marker) and health, -1 when not shown.
    int owner = -1;
    float hp = -1;
    // 0 resource, 1 building, 2 villager or unit.
    int role = 0;
};

struct MiniDot {
    float x, y;
    int w, h;
    int owner;
};

void line(uint32_t* px, int W, int H, int x0, int y0, int x1, int y1, uint32_t color) {
    int dx = std::abs(x1 - x0), dy = -std::abs(y1 - y0);
    int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1, err = dx + dy;
    for (int guard = 0; guard < 4096; ++guard) {
        put(px, W, H, x0, y0, color);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

void screen_of(float wx, float wy, float camx, float camy, float zoom, int cx, int cy, int& sx, int& sy) {
    float tw = 32.f * zoom, th = 16.f * zoom;
    sx = cx + static_cast<int>(((wx - camx) - (wy - camy)) * tw / 2.f);
    sy = cy + static_cast<int>(((wx - camx) + (wy - camy)) * th / 2.f);
}

std::string building_key(const std::string& kind, int owner) {
    return "b_" + kind + (owner == 2 ? "_red" : "_blue");
}

// Seats 1 to 8 in the game's usual order, then Gaia. Every marker also
// carries the seat number, so colour is never the only cue.
uint32_t player_color(int owner) {
    static const uint32_t seat[9] = {
        0xffe8e4d8u,  // Gaia
        0xff3c78ffu,  // 1 blue
        0xffe53935u,  // 2 red
        0xff43a047u,  // 3 green
        0xfffdd835u,  // 4 yellow
        0xff26c6dau,  // 5 cyan
        0xff9c27b0u,  // 6 purple
        0xff9e9e9eu,  // 7 grey
        0xfffb8c00u,  // 8 orange
    };
    if (owner < 0 || owner > 8) return 0xffffffffu;
    return seat[owner];
}

uint32_t shade_color(uint32_t c, int pct) {
    auto ch = [&](int sh) { return std::min(255u, ((c >> sh) & 255u) * static_cast<unsigned>(pct) / 100u) << sh; };
    return 0xff000000u | ch(16) | ch(8) | ch(0);
}

uint32_t resource_color(const std::string& kind) {
    if (kind == "wood") return 0xff2e6b30u;
    if (kind == "gold") return 0xffe6c229u;
    if (kind == "stone") return 0xffa7a49cu;
    if (kind == "berries" || kind == "forage" || kind == "fish") return 0xffd4566fu;
    if (kind == "relic") return 0xfff5f0c8u;
    return 0xff9a6b3fu;  // animals and anything new
}

// 3x5 glyphs, one row per three bits, top row first.
const uint16_t* glyph_bits(char c) {
    static const uint16_t digits[10][5] = {
        {7, 5, 5, 5, 7}, {2, 6, 2, 2, 7}, {7, 1, 7, 4, 7}, {7, 1, 3, 1, 7}, {5, 5, 7, 1, 1},
        {7, 4, 7, 1, 7}, {7, 4, 7, 5, 7}, {7, 1, 1, 2, 2}, {7, 5, 7, 5, 7}, {7, 5, 7, 1, 7}};
    static const uint16_t letter_g[5] = {7, 4, 5, 5, 7};
    static const uint16_t letter_p[5] = {6, 5, 6, 4, 4};
    static const uint16_t slash[5] = {1, 1, 2, 4, 4};
    static const uint16_t colon[5] = {0, 2, 0, 2, 0};
    if (c >= '0' && c <= '9') return digits[c - '0'];
    if (c == 'G') return letter_g;
    if (c == 'P') return letter_p;
    if (c == '/') return slash;
    if (c == ':') return colon;
    return nullptr;
}

// Draws text with its top left corner at (x, y). Returns the width in pixels.
int text(uint32_t* px, int W, int H, int x, int y, const std::string& s, uint32_t color, int scale) {
    int pen = x;
    for (char c : s) {
        if (const uint16_t* g = glyph_bits(c)) {
            for (int row = 0; row < 5; ++row)
                for (int col = 0; col < 3; ++col)
                    if (g[row] & (4 >> col))
                        for (int dy = 0; dy < scale; ++dy)
                            for (int dx = 0; dx < scale; ++dx)
                                put(px, W, H, pen + col * scale + dx, y + row * scale + dy, color);
        }
        pen += 4 * scale;
    }
    return pen - x;
}

void fill_rect(uint32_t* px, int W, int H, int x, int y, int w, int h, uint32_t color) {
    for (int yy = std::max(0, y); yy < std::min(H, y + h); ++yy)
        for (int xx = std::max(0, x); xx < std::min(W, x + w); ++xx) px[yy * W + xx] = color;
}

void outline_rect(uint32_t* px, int W, int H, int x, int y, int w, int h, uint32_t color) {
    for (int i = 0; i < w; ++i) {
        put(px, W, H, x + i, y, color);
        put(px, W, H, x + i, y + h - 1, color);
    }
    for (int i = 0; i < h; ++i) {
        put(px, W, H, x, y + i, color);
        put(px, W, H, x + w - 1, y + i, color);
    }
}

void disc(uint32_t* px, int W, int H, int cx, int cy, int rx, int ry, uint32_t color) {
    rx = std::max(rx, 1);
    ry = std::max(ry, 1);
    for (int y = -ry; y <= ry; ++y)
        for (int x = -rx; x <= rx; ++x)
            if (x * x * ry * ry + y * y * rx * rx <= rx * rx * ry * ry) put(px, W, H, cx + x, cy + y, color);
}

// A seat number in a box of the seat's colour, with a dark edge so it reads on any ground.
void seat_tag(uint32_t* px, int W, int H, int cx, int top, int owner, int scale) {
    std::string label = owner == 0 ? "G" : std::to_string(owner);
    int tw = static_cast<int>(label.size()) * 4 * scale - scale;
    int bw = tw + 2 * scale + 2, bh = 5 * scale + 2 * scale + 2;
    int x = cx - bw / 2;
    fill_rect(px, W, H, x, top, bw, bh, player_color(owner));
    outline_rect(px, W, H, x, top, bw, bh, 0xff101010u);
    uint32_t ink = (owner == 4 || owner == 0 || owner == 5) ? 0xff101010u : 0xffffffffu;
    text(px, W, H, x + scale + 1, top + scale + 1, label, ink, scale);
}

void health_bar(uint32_t* px, int W, int H, int cx, int y, int width, float frac) {
    frac = std::max(0.f, std::min(1.f, frac));
    int x = cx - width / 2;
    fill_rect(px, W, H, x - 1, y - 1, width + 2, 5, 0xff101010u);
    fill_rect(px, W, H, x, y, width, 3, 0xff7a1c1cu);
    uint32_t good = frac > 0.5f ? 0xff35c435u : (frac > 0.25f ? 0xffe0c020u : 0xffe03020u);
    fill_rect(px, W, H, x, y, static_cast<int>(width * frac + 0.5f), 3, good);
}

bool town_center_at(const std::vector<uint8_t>& frame, int mw, int mh, float& x, float& y) {
    Rdr r{frame.data(), static_cast<int>(frame.size())};
    if (r.u32() != 0x31465246u || r.u32() != 1) return false;
    r.f64();
    r.i32();
    r.i32();
    int nplayers = r.i32();
    int cells = mw * mh;
    for (int p = 0; p < nplayers; ++p) {
        r.i32();
        r.f32(); r.f32(); r.f32(); r.f32();
        r.u8();
        r.f32();
        r.i32(); r.i32();
        int nq = r.u16();
        for (int q = 0; q < nq; ++q) {
            r.str();
            r.f32();
        }
        for (int i = 0; i < cells; ++i) r.u8();
    }
    int nres = r.i32();
    for (int i = 0; i < nres; ++i) {
        r.i32();
        r.str();
        r.f32(); r.f32(); r.f32(); r.f32(); r.f32();
        r.u8(); r.u8();
        r.str();
    }
    int nb = r.i32();
    for (int i = 0; i < nb; ++i) {
        r.i32();
        std::string kind = r.str();
        int bx = r.i32(), by = r.i32(), bw = r.i32(), bh = r.i32();
        r.i32();
        r.f32();
        r.i32();
        if (kind == "town_center") {
            x = bx + (bw - 1) / 2.f;
            y = by + (bh - 1) / 2.f;
            return true;
        }
    }
    return false;
}

// Seat legend with population, the game clock, and a minimap in the same
// diamond orientation as the main view.
void draw_overlay(uint32_t* px, int W, int H, const uint8_t* map, int mw, int mh, const std::vector<uint8_t>& fog,
                  const std::vector<std::array<int, 3>>& seats, const std::vector<MiniDot>& dots, double game_time,
                  float camx, float camy, float zoom) {
    int lx = 10, ly = 10;
    int minutes = static_cast<int>(game_time) / 60, secs = static_cast<int>(game_time) % 60;
    char clock_text[16];
    std::snprintf(clock_text, sizeof(clock_text), "%d:%02d", minutes, secs);
    fill_rect(px, W, H, lx - 4, ly - 4, 64, 18, 0xff101010u);
    text(px, W, H, lx, ly, clock_text, 0xffffffffu, 2);
    ly += 20;
    for (const auto& seat : seats) {
        // A seat view hides the other seats' numbers; skip their empty rows.
        if (seat[1] == 0 && seat[2] == 0) continue;
        fill_rect(px, W, H, lx - 4, ly - 3, 96, 19, 0xff101010u);
        seat_tag(px, W, H, lx + 8, ly - 1, seat[0], 2);
        text(px, W, H, lx + 22, ly + 2, std::to_string(seat[1]) + "/" + std::to_string(seat[2]), 0xffe8e8e8u, 2);
        ly += 21;
    }
    if (mw <= 0 || mh <= 0) return;
    // k pixels per tile step; the diamond is (mw + mh) * k wide and half as tall.
    float k = std::min(220.f / (mw + mh), 2.f);
    int mini_w = static_cast<int>((mw + mh) * k), mini_h = static_cast<int>((mw + mh) * k / 2);
    int ox = W - mini_w - 12, oy = H - mini_h - 12;
    fill_rect(px, W, H, ox - 4, oy - 4, mini_w + 8, mini_h + 8, 0xff101010u);
    auto seen = [&](int x, int y) { return fog.empty() ? 2 : int(fog[y * mw + x]); };
    for (int py = 0; py < mini_h; ++py) {
        for (int pxx = 0; pxx < mini_w; ++pxx) {
            float a = pxx / k - mh, b = py * 2 / k;
            int x = static_cast<int>(std::floor((a + b) / 2)), y = static_cast<int>(std::floor((b - a) / 2));
            if (x < 0 || y < 0 || x >= mw || y >= mh) continue;
            unsigned cell = map[y * mw + x];
            uint32_t color = 0xff6a8a48u;
            if (cell == 1) color = 0xff3a6ea8u;
            else if (cell == 2) color = 0xff4e9a88u;
            else if (cell == 3) color = 0xff7a7268u;
            int vis = seen(x, y);
            px[(oy + py) * W + ox + pxx] = vis == 0 ? 0xff202420u : shade_color(color, vis == 1 ? 62 : 100);
        }
    }
    auto to_mini = [&](float x, float y, int& mx, int& my) {
        mx = ox + static_cast<int>((x - y + mh) * k);
        my = oy + static_cast<int>((x + y) * k / 2);
    };
    for (const MiniDot& d : dots) {
        int mx, my;
        to_mini(d.x + d.w / 2.f, d.y + d.h / 2.f, mx, my);
        int size = d.w > 1 ? std::max(3, int(d.w * k)) : 2;
        fill_rect(px, W, H, mx - size / 2 - 1, my - size / 2 - 1, size + 2, size + 2, 0xff101010u);
        fill_rect(px, W, H, mx - size / 2, my - size / 2, size, size, player_color(d.owner));
    }
    // The main view's corners, mapped back to tiles.
    float tw = 32.f * zoom, th = 16.f * zoom;
    int corners[4][2] = {{0, 0}, {W, 0}, {W, H}, {0, H}};
    int pts[4][2];
    for (int i = 0; i < 4; ++i) {
        float a = (corners[i][0] - W / 2) / (tw / 2), b = (corners[i][1] - H / 2) / (th / 2);
        float wx = camx + (a + b) / 2 - 0.5f, wy = camy + (b - a) / 2 - 0.5f;
        to_mini(wx, wy, pts[i][0], pts[i][1]);
        pts[i][0] = std::max(ox, std::min(ox + mini_w - 1, pts[i][0]));
        pts[i][1] = std::max(oy, std::min(oy + mini_h - 1, pts[i][1]));
    }
    for (int i = 0; i < 4; ++i)
        line(px, W, H, pts[i][0], pts[i][1], pts[(i + 1) % 4][0], pts[(i + 1) % 4][1], 0xffffffffu);
}

void draw_frame(uint32_t* px, int W, int H, const uint8_t* map, int mw, int mh, const std::vector<uint8_t>& frame,
                float camx, float camy, float zoom, uint32_t clock) {
    std::fill(px, px + W * H, 0xff141814u);
    Rdr r{frame.data(), static_cast<int>(frame.size())};
    if (r.u32() != 0x31465246u || r.u32() != 1) return;
    double game_time = r.f64();
    r.i32();
    r.i32();
    int nplayers = r.i32();
    std::vector<uint8_t> fog;
    std::vector<std::array<int, 3>> seats;  // seat, population, cap
    for (int p = 0; p < nplayers; ++p) {
        int seat = r.i32();
        r.f32(); r.f32(); r.f32(); r.f32();
        r.u8();
        r.f32();
        int pop = r.i32(), cap = r.i32();
        seats.push_back({seat, pop, cap});
        int nq = r.u16();
        for (int q = 0; q < nq; ++q) {
            r.str();
            r.f32();
        }
        int cells = mw * mh;
        if (p == 0) {
            fog.resize(cells);
            for (int i = 0; i < cells; ++i) fog[i] = r.u8();
        } else {
            for (int i = 0; i < cells; ++i) r.u8();
        }
    }
    auto seen = [&](int x, int y) {
        if (fog.empty()) return 2;
        if (x < 0 || y < 0 || x >= mw || y >= mh) return 0;
        return int(fog[y * mw + x]);
    };
    int cx = W / 2, cy = H / 2;
    int hw = std::max(2, static_cast<int>(16 * zoom));
    int hh = std::max(1, static_cast<int>(8 * zoom));
    for (int y = 0; y < mh; ++y) {
        for (int x = 0; x < mw; ++x) {
            int sx, sy;
            screen_of(x + 0.5f, y + 0.5f, camx, camy, zoom, cx, cy, sx, sy);
            if (sx < -40 || sy < -40 || sx > W + 40 || sy > H + 40) continue;
            unsigned cell = map[y * mw + x];
            uint32_t color = 0xff6a8a48u;
            if (cell == 1) color = 0xff3a6ea8u;
            else if (cell == 2) color = 0xff4e9a88u;
            else if (cell == 3) color = 0xff7a7268u;
            int vis = seen(x, y);
            // Unexplored stays a dark map, not the same black as the window.
            int shade = vis == 0 ? 55 : (vis == 1 ? 78 : 100);
            int jitter = ((x * 13 + y * 29) & 7) - 3;
            auto chan = [&](uint32_t c) {
                int v = static_cast<int>(c) * shade / 100 + jitter;
                return static_cast<uint32_t>(std::max(0, std::min(255, v)));
            };
            uint32_t b = chan(color & 255);
            uint32_t g = chan((color >> 8) & 255);
            uint32_t rd = chan((color >> 16) & 255);
            color = 0xff000000u | (rd << 16) | (g << 8) | b;
            diamond(px, W, H, sx, sy, hw + 1, hh + 1, color);
        }
    }
    std::vector<DrawEnt> ents;
    std::vector<MiniDot> dots;
    auto fade = [](int vis) { return vis >= 2 ? 100 : (vis == 1 ? 70 : 48); };
    int nres = r.i32();
    for (int i = 0; i < nres; ++i) {
        r.i32();
        std::string kind = r.str();
        float x = r.f32(), y = r.f32();
        r.f32(); r.f32(); r.f32();
        int alive = r.u8();
        r.u8();
        std::string mode = r.str();
        if (mode == "aboard" || mode == "garrisoned") continue;
        int vis = seen(static_cast<int>(x), static_cast<int>(y));
        std::string key = kind;
        const char* anim = "idle";
        if (kind == "wood") { key = "tree"; anim = "oak0"; }
        else if (!alive) anim = "dead";
        else if (kind == "boar") anim = mode == "chase" ? "charge" : (mode == "wander" ? "walk" : "idle");
        else if (kind == "deer" || kind == "sheep" || kind == "wolf") anim = mode == "idle" ? "idle" : "walk";
        if (!load_sheet(key, anim)) {
            if (!alive) continue;
            DrawEnt e{x, y, "", 0, 0.f, int(x + y), fade(vis)};
            e.shape = kind == "wood" ? 1 : 2;
            e.color = resource_color(kind);
            ents.push_back(e);
            continue;
        }
        std::string id = sheet_id(key, anim);
        int nfr = static_cast<int>(sheets[id].frames.size());
        float tall = 1.15f;
        if (kind == "wood") tall = 2.5f;
        else if (kind == "boar") tall = 1.55f;
        else if (kind == "deer" || kind == "wolf") tall = 1.25f;
        else if (kind == "sheep") tall = 0.95f;
        else if (kind == "gold" || kind == "stone") tall = 1.15f;
        float tile_px = 16.f * zoom;
        float scale = tall * tile_px / std::max(sheets[id].frames[0].h, 1);
        int shade = vis >= 2 ? 100 : (vis == 1 ? 70 : 48);
        ents.push_back(DrawEnt{x, y, id, int((clock / 180 + i) % std::max(nfr, 1)), scale, int(x + y), shade});
    }
    int nb = r.i32();
    for (int i = 0; i < nb; ++i) {
        r.i32();
        std::string kind = r.str();
        int x = r.i32(), y = r.i32(), w = r.i32(), h = r.i32(), owner = r.i32();
        float progress = r.f32();
        r.i32();
        int vis = seen(x, y);
        std::string key = building_key(kind, owner);
        if (kind == "farm") key = "farm";
        const char* banim = "done";
        if (vis > 0) dots.push_back(MiniDot{float(x), float(y), w, h, owner});
        DrawEnt e{x + (w - 1) / 2.f, y + (h - 1) / 2.f, "", 0, 0.f, x + y + 2, fade(vis)};
        // Farms and wall pieces show their colour but carry no number tag; a
        // tag on every wall tile hides the map.
        bool small_piece = kind == "farm" || kind.find("wall") != std::string::npos ||
                           kind.find("palisade") != std::string::npos || kind.find("gate") != std::string::npos;
        e.owner = small_piece ? -1 : owner;
        e.w = w;
        e.h = h;
        e.role = 1;
        e.color = player_color(owner);
        // Unfinished buildings show their progress in the bar slot.
        if (progress < 1.f) e.hp = progress;
        if (load_sheet(key, banim)) {
            e.sheet = sheet_id(key, banim);
            float tile_px = 16.f * zoom;
            e.scale = std::max(w, h) * 0.72f * tile_px / std::max(sheets[e.sheet].frames[0].h, 1);
        } else {
            e.shape = 1;
            if (kind == "farm") e.color = 0xffb59a4au;
        }
        ents.push_back(e);
    }
    int nv = r.i32();
    for (int i = 0; i < nv; ++i) {
        int id = r.i32();
        float x = r.f32(), y = r.f32();
        float hp = r.f32(), max_hp = r.f32();
        r.f32();
        r.i32();
        int owner = r.u8();
        std::string mode = r.str();
        r.str();
        if (r.u8()) r.str();
        if (mode == "garrison" || mode == "aboard") continue;
        if (seen(static_cast<int>(x), static_cast<int>(y)) < 2) continue;
        dots.push_back(MiniDot{x, y, 1, 1, owner});
        DrawEnt e{x, y, "", 0, 0.f, int(x + y) + 3, 100};
        e.owner = owner;
        e.role = 2;
        e.color = player_color(owner);
        if (max_hp > 0 && hp < max_hp) e.hp = hp / max_hp;
        std::string key = (id % 2) ? "villager_f" : "villager_m";
        const char* vanim = mode == "idle" ? "idle" : "villager_walk";
        if (load_sheet(key, vanim)) {
            e.sheet = sheet_id(key, vanim);
            int nfr = static_cast<int>(sheets[e.sheet].frames.size());
            e.frame = int((clock / 140 + id) % std::max(nfr, 1));
            e.scale = 1.7f * 16.f * zoom / std::max(sheets[e.sheet].frames[0].h, 1);
        } else {
            e.shape = 2;
        }
        ents.push_back(e);
    }
    int nu = r.i32();
    for (int i = 0; i < nu; ++i) {
        int id = r.i32();
        std::string kind = r.str();
        float x = r.f32(), y = r.f32();
        float hp = r.f32(), max_hp = r.f32();
        r.i32();
        int owner = r.u8();
        std::string mode = r.str();
        if (mode == "aboard" || mode == "garrisoned") continue;
        if (seen(static_cast<int>(x), static_cast<int>(y)) < 2) continue;
        if (owner > 0) dots.push_back(MiniDot{x, y, 1, 1, owner});
        DrawEnt e{x, y, "", 0, 0.f, int(x + y) + 3, 100};
        e.owner = owner;
        e.role = 2;
        e.color = owner > 0 ? player_color(owner) : resource_color(kind);
        if (max_hp > 0 && hp < max_hp) e.hp = hp / max_hp;
        std::string key = kind == "scout" ? "scout" : kind;
        const char* anim = (kind == "wolf" && mode == "chase") ? "run" : (mode == "idle" ? "idle" : "walk");
        if (load_sheet(key, anim)) {
            e.sheet = sheet_id(key, anim);
            int nfr = static_cast<int>(sheets[e.sheet].frames.size());
            e.frame = int((clock / 140 + id) % std::max(nfr, 1));
            e.scale = 1.35f * 16.f * zoom / std::max(sheets[e.sheet].frames[0].h, 1);
        } else {
            e.shape = 2;
        }
        ents.push_back(e);
    }
    std::stable_sort(ents.begin(), ents.end(), [](const DrawEnt& a, const DrawEnt& b) { return a.layer < b.layer; });
    for (const DrawEnt& e : ents) {
        int sx, sy;
        screen_of(e.x + 0.5f, e.y + 0.5f, camx, camy, zoom, cx, cy, sx, sy);
        if (sx < -80 || sy < -120 || sx > W + 80 || sy > H + 40) continue;
        // Ownership ring on the ground under every unit that belongs to a seat.
        if (e.role == 2 && e.owner > 0) {
            disc(px, W, H, sx, sy, std::max(3, int(6 * zoom)) + 1, std::max(2, int(3 * zoom)) + 1, 0xff101010u);
            disc(px, W, H, sx, sy, std::max(3, int(6 * zoom)), std::max(2, int(3 * zoom)), shade_color(e.color, e.shade));
        }
        auto it = sheets.find(e.sheet);
        if (it != sheets.end()) {
            blit(px, W, H, it->second, e.frame, sx, sy, e.scale, e.shade);
        } else if (e.shape == 1) {
            float half = std::max(e.w, e.h) * 0.5f;
            int hw = std::max(2, int(16 * zoom * half * 0.9f)), hh = std::max(1, int(8 * zoom * half * 0.9f));
            diamond(px, W, H, sx, sy, hw + 1, hh + 1, 0xff101010u);
            diamond(px, W, H, sx, sy, hw, hh, shade_color(e.color, e.shade * (e.role == 1 ? 80 : 100) / 100));
        } else if (e.shape == 2) {
            int rad = std::max(2, int((e.role == 2 ? 4.5f : 3.5f) * zoom));
            disc(px, W, H, sx, sy - rad, rad + 1, rad + 1, 0xff101010u);
            disc(px, W, H, sx, sy - rad, rad, rad, shade_color(e.color, e.shade));
        }
    }
    // Tags and bars go on top so a tall sprite never hides them.
    for (const DrawEnt& e : ents) {
        int sx, sy;
        screen_of(e.x + 0.5f, e.y + 0.5f, camx, camy, zoom, cx, cy, sx, sy);
        if (sx < -80 || sy < -120 || sx > W + 80 || sy > H + 40) continue;
        int top = e.role == 1 ? sy - int(std::max(e.w, e.h) * 9 * zoom) - 10 : sy - int(26 * zoom) - 6;
        if (e.hp >= 0) health_bar(px, W, H, sx, top - 5, std::max(12, int((e.role == 1 ? 22 : 14) * zoom)), e.hp);
        if (e.role == 1 && e.owner >= 0) seat_tag(px, W, H, sx, top, e.owner, 2);
        else if (e.role == 2 && e.owner > 0 && zoom >= 0.7f) seat_tag(px, W, H, sx + int(8 * zoom) + 4, sy - 4, e.owner, 1);
    }
    draw_overlay(px, W, H, map, mw, mh, fog, seats, dots, game_time, camx, camy, zoom);
}

bool write_png(const char* path, const std::vector<uint32_t>& pixels, int W, int H) {
    std::vector<unsigned char> raw;
    raw.reserve(static_cast<size_t>(H) * (W * 3 + 1));
    for (int y = 0; y < H; ++y) {
        raw.push_back(0);
        for (int x = 0; x < W; ++x) {
            uint32_t pix = pixels[static_cast<size_t>(y) * W + x];
            raw.push_back(static_cast<unsigned char>((pix >> 16) & 255));
            raw.push_back(static_cast<unsigned char>((pix >> 8) & 255));
            raw.push_back(static_cast<unsigned char>(pix & 255));
        }
    }
    uLongf zn = compressBound(static_cast<uLong>(raw.size()));
    std::vector<unsigned char> z(zn);
    if (compress2(z.data(), &zn, raw.data(), static_cast<uLong>(raw.size()), 6) != Z_OK) return false;
    z.resize(zn);
    FILE* out = std::fopen(path, "wb");
    if (!out) return false;
    auto be32 = [&](uint32_t v) {
        unsigned char b[4] = {static_cast<unsigned char>(v >> 24), static_cast<unsigned char>(v >> 16),
                              static_cast<unsigned char>(v >> 8), static_cast<unsigned char>(v)};
        std::fwrite(b, 1, 4, out);
    };
    auto chunk = [&](const char* type, const unsigned char* data, size_t n) {
        be32(static_cast<uint32_t>(n));
        std::fwrite(type, 1, 4, out);
        if (n) std::fwrite(data, 1, n, out);
        uLong crc = crc32(0L, reinterpret_cast<const Bytef*>(type), 4);
        if (n) crc = crc32(crc, data, static_cast<uInt>(n));
        be32(static_cast<uint32_t>(crc));
    };
    static const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    std::fwrite(sig, 1, 8, out);
    unsigned char ihdr[13] = {static_cast<unsigned char>(W >> 24), static_cast<unsigned char>(W >> 16),
                              static_cast<unsigned char>(W >> 8), static_cast<unsigned char>(W),
                              static_cast<unsigned char>(H >> 24), static_cast<unsigned char>(H >> 16),
                              static_cast<unsigned char>(H >> 8), static_cast<unsigned char>(H),
                              8, 2, 0, 0, 0};
    chunk("IHDR", ihdr, 13);
    chunk("IDAT", z.data(), z.size());
    chunk("IEND", nullptr, 0);
    return std::fclose(out) == 0;
}

// Renders one frame without opening a window, for checks and images on a
// machine with no display. AOE2VIEW_SHOT=out.png is the file. Optional:
// AOE2VIEW_AT=seconds of game time, AOE2VIEW_SIZE=WxH, AOE2VIEW_ZOOM=z,
// AOE2VIEW_CENTER=x,y in tiles (default: seat 1's Town Center).
int headless_shot(void* match, const char* path, const uint8_t* cells, int mw, int mh, double tick) {
    double at = 0;
    int W = 1280, H = 760;
    float zoom = 0.6f;
    if (const char* e = std::getenv("AOE2VIEW_AT")) at = std::atof(e);
    if (const char* e = std::getenv("AOE2VIEW_SIZE")) std::sscanf(e, "%dx%d", &W, &H);
    if (const char* e = std::getenv("AOE2VIEW_ZOOM")) zoom = static_cast<float>(std::atof(e));
    W = std::max(160, std::min(W, 4096));
    H = std::max(120, std::min(H, 4096));
    long steps = tick > 0 ? static_cast<long>(std::ceil(at / tick - 1e-9)) : 0;
    for (long i = 0; i < steps; ++i) {
        int rc = aoe_live_step(match);
        if (rc < 0) {
            std::cerr << aoe_live_last_error() << "\n";
            return 1;
        }
        if (rc > 0) break;  // the game ended first
    }
    int fn = aoe_live_frame_size(match);
    std::vector<uint8_t> frame(std::max(fn, 0));
    if (fn <= 0 || aoe_live_copy_frame(match, frame.data(), fn) < 0) {
        std::cerr << "frame copy failed\n";
        return 1;
    }
    float camx = mw / 2.f, camy = mh / 2.f;
    town_center_at(frame, mw, mh, camx, camy);
    if (const char* e = std::getenv("AOE2VIEW_CENTER")) std::sscanf(e, "%f,%f", &camx, &camy);
    std::vector<uint32_t> pixels(static_cast<size_t>(W) * H);
    draw_frame(pixels.data(), W, H, cells, mw, mh, frame, camx, camy, zoom, 0);
    if (!write_png(path, pixels, W, H)) {
        std::cerr << "could not write " << path << "\n";
        return 1;
    }
    std::cerr << "wrote " << path << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int seed = 7, players = 1, map_size = 120, fog = 1;
    double tick = 0.25, rate = 4;
    std::string map, policy = "parametric";
    const char* mech = AOE2_REVISED_DIR "/data/mechanics.json";
    assets = AOE2_REVISED_DIR "/assets";
    if (const char* env = std::getenv("AOE2_ASSETS")) assets = env;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << flag << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (a == "--seed") seed = std::stoi(need("--seed"));
        else if (a == "--players") players = std::stoi(need("--players"));
        else if (a == "--map") map = need("--map");
        else if (a == "--tick") tick = std::stod(need("--tick"));
        else if (a == "--speed") rate = std::stod(need("--speed"));
        else if (a == "--policy") policy = need("--policy");
        else if (a == "--map-size") map_size = std::stoi(need("--map-size"));
        else if (a == "--no-fog") fog = 0;
        else if (a == "--help") {
            std::cerr << "aoe2view [--seed N] [--players 1|2] [--map name] [--policy parametric|boom] [--speed N] [--no-fog]\n"
                      << "WASD or arrows pan. Mouse wheel zooms. Space pauses. +/- changes speed. Esc quits.\n";
            return 0;
        }
    }
    for (char& c : map) if (c == '-') c = '_';
    try {
        manifest = aoe::load_json_file(assets + "/manifest.json");
    } catch (const std::exception& ex) {
        // Without the sprite package every object is drawn as a plain shape.
        std::cerr << "sprites: " << ex.what() << " (drawing shapes instead)\n";
    }
    void* match = aoe_live_create(seed, tick, players, map_size, map.c_str(), fog, 0, policy.c_str(), mech);
    if (!match) {
        std::cerr << "match: " << aoe_live_last_error() << "\n";
        return 1;
    }
    int map_n = aoe_live_map_size(match);
    std::vector<uint8_t> mapblob(map_n);
    if (aoe_live_copy_map(match, mapblob.data(), map_n) < 0) {
        std::cerr << "map copy failed\n";
        return 1;
    }
    int mw = int(mapblob[8] | (mapblob[9] << 8) | (mapblob[10] << 16) | (mapblob[11] << 24));
    int mh = int(mapblob[12] | (mapblob[13] << 8) | (mapblob[14] << 16) | (mapblob[15] << 24));
    const uint8_t* cells = mapblob.data() + 16;
    if (const char* shot = std::getenv("AOE2VIEW_SHOT")) {
        int code = headless_shot(match, shot, cells, mw, mh, tick);
        aoe_live_destroy(match);
        return code;
    }
    if (!load_sdl() || SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::cerr << "SDL_Init failed: " << (SDL_GetError ? SDL_GetError() : "") << "\n";
        aoe_live_destroy(match);
        return 1;
    }
    const int W = 1280, H = 760;
    void* window = SDL_CreateWindow("AoE2 native view", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, W, H, 0);
    void* renderer = window ? SDL_CreateRenderer(window, -1, SDL_RENDERER_SOFTWARE) : nullptr;
    void* texture = renderer ? SDL_CreateTexture(renderer, PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STREAMING, W, H) : nullptr;
    if (!texture) {
        std::cerr << "window: " << (SDL_GetError ? SDL_GetError() : "SDL failed") << "\n";
        aoe_live_destroy(match);
        SDL_Quit();
        return 1;
    }
    std::vector<uint32_t> pixels(static_cast<size_t>(W * H));
    int fn0 = aoe_live_frame_size(match);
    std::vector<uint8_t> frame0(std::max(fn0, 0));
    if (fn0 > 0) aoe_live_copy_frame(match, frame0.data(), fn0);
    float camx = mw / 2.f, camy = mh / 2.f;
    town_center_at(frame0, mw, mh, camx, camy);
    // About 40 tiles from top to bottom of the window.
    float zoom = std::max(0.45f, std::min(1.6f, H / (40.f * 16.f)));
    bool run = true, paused = false;
    uint32_t previous = SDL_GetTicks();
    double acc = 0;
    int frames_left = 0;
    if (const char* lim = std::getenv("AOE2VIEW_FRAMES")) frames_left = std::atoi(lim);
    while (run) {
        uint8_t ev[128];
        while (SDL_PollEvent(ev)) {
            uint32_t type = ev[0] | (ev[1] << 8) | (ev[2] << 16) | (ev[3] << 24);
            if (type == SDL_QUIT) run = false;
            else if (type == SDL_KEYDOWN) {
                uint32_t code = ev[16] | (ev[17] << 8) | (ev[18] << 16) | (ev[19] << 24);
                if (code == 41) run = false;
                else if (code == 44) paused = !paused;
                else if (code == 26 || code == 82) camy -= 8.f / zoom;
                else if (code == 22 || code == 81) camy += 8.f / zoom;
                else if (code == 4 || code == 80) camx -= 8.f / zoom;
                else if (code == 7 || code == 79) camx += 8.f / zoom;
                else if (code == 46) rate = std::min(64.0, rate * 2);
                else if (code == 45) rate = std::max(0.25, rate / 2);
            } else if (type == SDL_MOUSEWHEEL) {
                int y = int(ev[16] | (ev[17] << 8) | (ev[18] << 16) | (ev[19] << 24));
                if (y > 0) zoom = std::min(2.5f, zoom * 1.1f);
                else if (y < 0) zoom = std::max(0.35f, zoom / 1.1f);
            }
        }
        uint32_t now = SDL_GetTicks();
        double dt = std::min(0.05, (now - previous) / 1000.0);
        previous = now;
        if (!paused) {
            acc += dt * rate;
            int guard = 0;
            while (acc >= tick && guard < 48) {
                if (aoe_live_step(match) != 0) {
                    std::cerr << aoe_live_last_error() << "\n";
                    run = false;
                    break;
                }
                acc -= tick;
                ++guard;
            }
        }
        int fn = aoe_live_frame_size(match);
        std::vector<uint8_t> frame(std::max(fn, 0));
        if (fn > 0) aoe_live_copy_frame(match, frame.data(), fn);
        draw_frame(pixels.data(), W, H, cells, mw, mh, frame, camx, camy, zoom, now);
        SDL_UpdateTexture(texture, nullptr, pixels.data(), W * 4);
        SDL_RenderClear(renderer);
        SDL_RenderCopy(renderer, texture, nullptr, nullptr);
        SDL_RenderPresent(renderer);
        char title[160];
        std::snprintf(title, sizeof(title), "AoE2 native view  speed %.2gx  %s", rate, paused ? "paused" : "playing");
        SDL_SetWindowTitle(window, title);
        if (const char* shot = std::getenv("AOE2VIEW_PPM")) {
            FILE* out = std::fopen(shot, "wb");
            if (out) {
                std::fprintf(out, "P6\n%d %d\n255\n", W, H);
                for (uint32_t pix : pixels) {
                    unsigned char rgb[3] = {static_cast<unsigned char>((pix >> 16) & 255),
                                            static_cast<unsigned char>((pix >> 8) & 255),
                                            static_cast<unsigned char>(pix & 255)};
                    std::fwrite(rgb, 1, 3, out);
                }
                std::fclose(out);
            }
            unsetenv("AOE2VIEW_PPM");
        }
        if (frames_left > 0 && --frames_left == 0) run = false;
        SDL_Delay(8);
    }
    if (std::getenv("AOE2VIEW_FRAMES")) std::cerr << "sheets " << sheets.size() << "\n";
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    aoe_live_destroy(match);
    return 0;
}
