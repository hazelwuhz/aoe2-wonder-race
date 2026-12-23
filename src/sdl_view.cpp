#include "paths.hpp"
/* Native window. It steps the same C++ match as the pygame --cpp path
   and draws the map with the sprite sheets in aoe2_revised/assets.
   It does not draw the pygame panels. Scrubbing lives in the pygame window. */
#include "json.hpp"
#include "live_api.h"

#include <zlib.h>

#include <algorithm>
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
    const char* names[] = {
        "libSDL2-2.0.so.0",
        "libSDL2-2.0.0.dylib",
        "libSDL2.dylib",
        "/opt/homebrew/lib/libSDL2-2.0.0.dylib",
        "/usr/local/lib/libSDL2-2.0.0.dylib",
    };
    for (const char* name : names) {
        sdl = dlopen(name, RTLD_NOW);
        if (sdl) break;
    }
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
};

void screen_of(float wx, float wy, float camx, float camy, float zoom, int cx, int cy, int& sx, int& sy) {
    float tw = 32.f * zoom, th = 16.f * zoom;
    sx = cx + static_cast<int>(((wx - camx) - (wy - camy)) * tw / 2.f);
    sy = cy + static_cast<int>(((wx - camx) + (wy - camy)) * th / 2.f);
}

std::string building_key(const std::string& kind, int owner) {
    return "b_" + kind + (owner == 2 ? "_red" : "_blue");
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

void draw_frame(uint32_t* px, int W, int H, const uint8_t* map, int mw, int mh, const std::vector<uint8_t>& frame,
                float camx, float camy, float zoom, uint32_t clock) {
    std::fill(px, px + W * H, 0xff141814u);
    Rdr r{frame.data(), static_cast<int>(frame.size())};
    if (r.u32() != 0x31465246u || r.u32() != 1) return;
    double game_time = r.f64();
    (void)game_time;
    r.i32();
    r.i32();
    int nplayers = r.i32();
    std::vector<uint8_t> fog;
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
        if (vis <= 0) continue;
        std::string key = kind;
        const char* anim = "idle";
        if (kind == "wood") { key = "tree"; anim = "oak0"; }
        else if (!alive) anim = "dead";
        else if (kind == "boar") anim = mode == "chase" ? "charge" : (mode == "wander" ? "walk" : "idle");
        else if (kind == "deer" || kind == "sheep" || kind == "wolf") anim = mode == "idle" ? "idle" : "walk";
        if (!load_sheet(key, anim)) continue;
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
        r.f32();
        r.i32();
        int vis = seen(x, y);
        if (vis <= 0) continue;
        std::string key = building_key(kind, owner);
        if (kind == "farm") key = "farm";
        const char* banim = "done";
        if (!load_sheet(key, banim)) continue;
        std::string id = sheet_id(key, banim);
        float tile_px = 16.f * zoom;
        float scale = std::max(w, h) * 0.72f * tile_px / std::max(sheets[id].frames[0].h, 1);
        int shade = vis >= 2 ? 100 : (vis == 1 ? 70 : 48);
        ents.push_back(DrawEnt{x + (w - 1) / 2.f, y + (h - 1) / 2.f, id, 0, scale, x + y + 2, shade});
    }
    int nv = r.i32();
    for (int i = 0; i < nv; ++i) {
        int id = r.i32();
        float x = r.f32(), y = r.f32();
        r.f32(); r.f32(); r.f32();
        r.i32();
        int owner = r.u8();
        std::string mode = r.str();
        r.str();
        if (r.u8()) r.str();
        if (mode == "garrison" || mode == "aboard") continue;
        if (seen(static_cast<int>(x), static_cast<int>(y)) < 2) continue;
        std::string key = (id % 2) ? "villager_f" : "villager_m";
        const char* vanim = mode == "idle" ? "idle" : "villager_walk";
        if (!load_sheet(key, vanim)) continue;
        std::string idn = sheet_id(key, vanim);
        int nfr = static_cast<int>(sheets[idn].frames.size());
        float scale = 1.7f * 16.f * zoom / std::max(sheets[idn].frames[0].h, 1);
        ents.push_back(DrawEnt{x, y, idn, int((clock / 140 + id) % std::max(nfr, 1)), scale, int(x + y) + 3, 100});
        (void)owner;
    }
    int nu = r.i32();
    for (int i = 0; i < nu; ++i) {
        int id = r.i32();
        std::string kind = r.str();
        float x = r.f32(), y = r.f32();
        r.f32(); r.f32();
        r.i32();
        r.u8();
        std::string mode = r.str();
        if (seen(static_cast<int>(x), static_cast<int>(y)) < 2) continue;
        std::string key = kind == "scout" ? "scout" : kind;
        const char* anim = (kind == "wolf" && mode == "chase") ? "run" : (mode == "idle" ? "idle" : "walk");
        if (!load_sheet(key, anim)) continue;
        std::string idn = sheet_id(key, anim);
        int nfr = static_cast<int>(sheets[idn].frames.size());
        float scale = 1.35f * 16.f * zoom / std::max(sheets[idn].frames[0].h, 1);
        ents.push_back(DrawEnt{x, y, idn, int((clock / 140 + id) % std::max(nfr, 1)), scale, int(x + y) + 3, 100});
    }
    std::sort(ents.begin(), ents.end(), [](const DrawEnt& a, const DrawEnt& b) { return a.layer < b.layer; });
    for (const DrawEnt& e : ents) {
        int sx, sy;
        screen_of(e.x + 0.5f, e.y + 0.5f, camx, camy, zoom, cx, cy, sx, sy);
        if (sx < -80 || sy < -120 || sx > W + 80 || sy > H + 40) continue;
        auto it = sheets.find(e.sheet);
        if (it != sheets.end()) blit(px, W, H, it->second, e.frame, sx, sy, e.scale, e.shade);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int seed = 7, players = 1, map_size = 120, fog = 1, view = 1;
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
        else if (a == "--view") view = std::stoi(need("--view"));
        else if (a == "--map") map = need("--map");
        else if (a == "--tick") tick = std::stod(need("--tick"));
        else if (a == "--speed") rate = std::stod(need("--speed"));
        else if (a == "--policy") policy = need("--policy");
        else if (a == "--map-size") map_size = std::stoi(need("--map-size"));
        else if (a == "--no-fog") {
            fog = 0;
            view = 0;
        }
        else if (a == "--help") {
            std::cerr << "aoe2view [--seed N] [--players N] [--view N] [--map name] [--policy parametric|boom] [--speed N] [--no-fog]\n"
                      << "WASD or arrows pan. Mouse wheel zooms. Space pauses. +/- changes speed. Esc quits.\n";
            return 0;
        }
    }
    for (char& c : map) if (c == '-') c = '_';
    try {
        manifest = aoe::load_json_file(assets + "/manifest.json");
    } catch (const std::exception& ex) {
        std::cerr << "sprites: " << ex.what() << "\n";
        return 1;
    }
    void* match = aoe_live_create(seed, tick, players, map_size, map.c_str(), fog, 0, policy.c_str(), mech);
    if (!match) {
        std::cerr << "match: " << aoe_live_last_error() << "\n";
        return 1;
    }
    if (aoe_live_set_view(match, fog ? view : 0) != 0) {
        std::cerr << "view: " << aoe_live_last_error() << "\n";
        aoe_live_destroy(match);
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
