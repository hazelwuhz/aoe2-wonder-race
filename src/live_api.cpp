#include "live_api.h"
#include "paths.hpp"

#include "policy.hpp"

#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <stdexcept>
#include "search_space.hpp"
#include "macro_algos.hpp"

namespace {

struct Buf {
    std::string s;
    void u8(unsigned v) { s.push_back(static_cast<char>(v & 255)); }
    void u16(unsigned v) {
        u8(v);
        u8(v >> 8);
    }
    void u32(uint32_t v) {
        u8(v);
        u8(v >> 8);
        u8(v >> 16);
        u8(v >> 24);
    }
    void i32(int v) { u32(static_cast<uint32_t>(v)); }
    void f32(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u32(u);
    }
    void f64(double v) {
        uint64_t u = 0;
        std::memcpy(&u, &v, 8);
        for (int i = 0; i < 8; ++i) u8(static_cast<unsigned>(u >> (8 * i)));
    }
    void str(const std::string& t) {
        unsigned n = t.size() > 65535 ? 65535 : static_cast<unsigned>(t.size());
        u16(n);
        s.append(t.data(), n);
    }
};

const char* vmode_name(aoe::VMode mode) {
    switch (mode) {
        case aoe::VMode::WalkResource: return "walk_to_resource";
        case aoe::VMode::Gather: return "gather";
        case aoe::VMode::Return: return "return";
        case aoe::VMode::WalkBuild: return "walk_to_build";
        case aoe::VMode::Build: return "build";
        case aoe::VMode::Garrison: return "garrison";
        case aoe::VMode::Attack: return "attack";
        case aoe::VMode::Flee: return "flee";
        case aoe::VMode::Boarding: return "boarding";
        case aoe::VMode::Aboard: return "aboard";
        default: return "idle";
    }
}

int age_code(const std::string& age) {
    if (age == "feudal") return 1;
    if (age == "castle") return 2;
    if (age == "imperial") return 3;
    return 0;
}

struct Live {
    std::unique_ptr<aoe::Simulation> sim;
    // macro:ALGO policies run a MacroEnv; frames read its simulation.
    std::unique_ptr<aoe::MacroEnv> env;
    std::unique_ptr<aoe::Mcts> mcts;
    aoe::AcModel ac;
    std::string macro_algo;
    double next_decision = 0;
    aoe::Simulation* S() { return env ? &env->sim : sim.get(); }
    std::vector<aoe::Policy> policies;
    int view_player = 0;  // 0 is the full spectator frame
    std::string mapblob;
    std::string frame;
    size_t event_at = 0;
    size_t event_built_from = 0;
    bool frame_ready = false;
    bool frame_copied = true;

    // A rebuilt frame that nobody copied has not delivered its events yet.
    void discard_frame() {
        if (frame_ready && !frame_copied) event_at = event_built_from;
        frame_ready = false;
    }
};

std::string g_error;

void build_map(Live& live) {
    const aoe::WorldMap& w = live.S()->world;
    Buf b;
    b.u32(0x3150414du);  // 'MAP1'
    b.u32(1);
    b.i32(w.width);
    b.i32(w.height);
    int n = w.width * w.height;
    for (int i = 0; i < n; ++i) {
        unsigned cell = 0;
        if (i < static_cast<int>(w.water.size()) && w.water[i]) cell = 1;
        else if (i < static_cast<int>(w.amphibious.size()) && w.amphibious[i]) cell = 2;
        else if (i < static_cast<int>(w.unbuildable.size()) && w.unbuildable[i]) cell = 3;
        b.u8(cell);
    }
    live.mapblob = std::move(b.s);
}

void build_frame(Live& live) {
    aoe::Simulation& sim = *live.S();
    const aoe::WorldMap& w = sim.world;
    Buf b;
    b.u32(0x31465246u);  // 'FFR1'
    b.u32(1);
    b.f64(sim.time);
    b.i32(sim.tick);
    b.i32(sim.winner);
    b.i32(sim.n_players);
    int cells = w.width * w.height;
    const int view = live.view_player >= 1 && live.view_player <= sim.n_players ? live.view_player : 0;
    const bool seat = view >= 1 && sim.fog_enabled;
    auto emit_player = [&](int pid, bool hide) {
        const aoe::Player& p = sim.players[pid];
        b.i32(pid);
        if (hide) {
            b.f32(0);
            b.f32(0);
            b.f32(0);
            b.f32(0);
            b.u8(0);
            b.f32(0);
            b.i32(0);
            b.i32(0);
            b.u16(0);
            for (int i = 0; i < cells; ++i) b.u8(0);
            return;
        }
        b.f32(static_cast<float>(p.stock[0]));
        b.f32(static_cast<float>(p.stock[1]));
        b.f32(static_cast<float>(p.stock[2]));
        b.f32(static_cast<float>(p.stock[3]));
        b.u8(static_cast<unsigned>(age_code(p.age)));
        b.f32(static_cast<float>(p.carry_bonus));
        b.i32(sim.population(pid));
        b.i32(sim.pop_cap(pid));
        b.u16(static_cast<unsigned>(p.queue.size()));
        for (const aoe::ProdItem& item : p.queue) {
            b.str(item.kind);
            b.f32(static_cast<float>(item.remaining));
        }
        if (p.fog.width == w.width && static_cast<int>(p.fog.explored.size()) == cells) {
            for (int i = 0; i < cells; ++i) {
                unsigned s = 0;
                if (p.fog.explored[i]) s = 1;
                if (i < static_cast<int>(p.fog.visible.size()) && p.fog.visible[i]) s = 2;
                b.u8(s);
            }
        } else {
            for (int i = 0; i < cells; ++i) b.u8(2);
        }
    };
    if (seat) {
        emit_player(view, false);
        for (int pid = 1; pid <= sim.n_players; ++pid)
            if (pid != view) emit_player(pid, true);
    } else {
        for (int pid = 1; pid <= sim.n_players; ++pid) emit_player(pid, false);
    }
    auto seen_by_seat = [&](int owner, aoe::Point pos) {
        if (!seat) return true;
        if (owner == view) return true;
        return sim.players[view].fog.is_visible(pos);
    };
    if (seat) {
        const aoe::Player& viewer = sim.players[view];
        int nres = 0;
        for (int id : viewer.known.order)
            if (viewer.known.get(id)) ++nres;
        b.i32(nres);
        for (int id : viewer.known.order) {
            const aoe::KnownNode* known = viewer.known.get(id);
            if (!known) continue;
            const aoe::ResourceNode* n = known->visible ? w.resources.get(id) : nullptr;
            b.i32(known->id);
            b.str(known->kind);
            b.f32(static_cast<float>(n ? n->position.x : known->x));
            b.f32(static_cast<float>(n ? n->position.y : known->y));
            b.f32(static_cast<float>(n ? n->amount : known->amount));
            b.f32(static_cast<float>(n ? n->hp : 0));
            b.f32(static_cast<float>(n ? n->max_hp : 0));
            b.u8((n ? n->alive : known->alive) ? 1 : 0);
            b.u8(static_cast<unsigned>(n ? n->owner : known->owner));
            b.str(n ? n->mode : "idle");
        }
    } else {
        b.i32(static_cast<int>(w.resources.size()));
        for (int id : w.resources.order) {
            const aoe::ResourceNode* n = w.resources.get(id);
            if (!n) continue;
            b.i32(n->id);
            b.str(n->kind);
            b.f32(static_cast<float>(n->position.x));
            b.f32(static_cast<float>(n->position.y));
            b.f32(static_cast<float>(n->amount));
            b.f32(static_cast<float>(n->hp));
            b.f32(static_cast<float>(n->max_hp));
            b.u8(n->alive ? 1 : 0);
            b.u8(static_cast<unsigned>(n->owner));
            b.str(n->mode);
        }
    }
    if (seat) {
        const aoe::Player& viewer = sim.players[view];
        int nb = 0;
        for (int id : viewer.known_buildings.order)
            if (viewer.known_buildings.get(id)) ++nb;
        b.i32(nb);
        for (int id : viewer.known_buildings.order) {
            const aoe::KnownBuilding* known = viewer.known_buildings.get(id);
            if (!known) continue;
            const aoe::Building* building = known->visible ? w.buildings.get(id) : nullptr;
            b.i32(known->id);
            b.str(building ? building->kind : known->kind);
            b.i32(building ? static_cast<int>(building->position.x) : known->x);
            b.i32(building ? static_cast<int>(building->position.y) : known->y);
            b.i32(building ? building->width : known->w);
            b.i32(building ? building->height : known->h);
            b.i32(building ? building->owner : known->owner);
            b.f32(static_cast<float>(building ? building->progress : known->progress));
            b.i32(building ? static_cast<int>(building->garrison.size()) : known->garrison);
        }
    } else {
        b.i32(static_cast<int>(w.buildings.size()));
        for (int id : w.buildings.order) {
            const aoe::Building* building = w.buildings.get(id);
            if (!building) continue;
            b.i32(building->id);
            b.str(building->kind);
            b.i32(static_cast<int>(building->position.x));
            b.i32(static_cast<int>(building->position.y));
            b.i32(building->width);
            b.i32(building->height);
            b.i32(building->owner);
            b.f32(static_cast<float>(building->progress));
            b.i32(static_cast<int>(building->garrison.size()));
        }
    }
    int villager_count = 0;
    for (int id : sim.villagers.order) {
        const aoe::Villager* v = sim.villagers.get(id);
        if (v && seen_by_seat(v->owner, v->position)) ++villager_count;
    }
    b.i32(villager_count);
    for (int id : sim.villagers.order) {
        const aoe::Villager* v = sim.villagers.get(id);
        if (!v || !seen_by_seat(v->owner, v->position)) continue;
        b.i32(v->id);
        b.f32(static_cast<float>(v->position.x));
        b.f32(static_cast<float>(v->position.y));
        b.f32(static_cast<float>(v->hp));
        b.f32(static_cast<float>(v->max_hp));
        b.f32(static_cast<float>(v->carried_amount));
        b.i32(v->target_id);
        b.u8(static_cast<unsigned>(v->owner));
        b.str(vmode_name(v->mode));
        b.str(v->gather_kind);
        b.u8(v->has_carried ? 1 : 0);
        if (v->has_carried) b.str(aoe::resource_name(v->carried_kind));
    }
    int unit_count = 0;
    for (int id : sim.units.order) {
        const aoe::Unit* u = sim.units.get(id);
        if (u && seen_by_seat(u->owner, u->position)) ++unit_count;
    }
    b.i32(unit_count);
    for (int id : sim.units.order) {
        const aoe::Unit* u = sim.units.get(id);
        if (!u || !seen_by_seat(u->owner, u->position)) continue;
        b.i32(u->id);
        b.str(u->kind);
        b.f32(static_cast<float>(u->position.x));
        b.f32(static_cast<float>(u->position.y));
        b.f32(static_cast<float>(u->hp));
        b.f32(static_cast<float>(u->max_hp));
        b.i32(u->target);
        b.u8(static_cast<unsigned>(u->owner));
        b.str(u->mode);
    }
    int begin = static_cast<int>(live.event_at);
    int end = static_cast<int>(sim.events.size());
    if (begin > end) begin = end;
    std::vector<int> shown;
    for (int i = begin; i < end; ++i)
        if (!seat || sim.player_observes_event(view, sim.events[i])) shown.push_back(i);
    b.i32(static_cast<int>(shown.size()));
    for (int i : shown) {
        const aoe::Event& ev = sim.events[i];
        b.f64(ev.time);
        b.str(ev.kind);
        b.str(ev.actor);
        b.str(ev.research);
    }
    live.event_built_from = begin;
    live.event_at = sim.events.size();
    live.frame = std::move(b.s);
    live.frame_ready = true;
    live.frame_copied = false;
}

Live* as_live(void* match) { return static_cast<Live*>(match); }

}  // namespace

void* aoe_live_create(int seed, double tick, int n_players, int map_size, const char* map_key, int fog, int legacy,
                      const char* policy, const char* mechanics_path) {
    g_error.clear();
    try {
        if (map_size <= 0) map_size = 120;
        std::string key = map_key ? map_key : "";
        if (key == "generator") key.clear();
        std::string mech = mechanics_path ? mechanics_path : "";
        auto live = std::make_unique<Live>();
        std::string which = policy ? policy : "parametric";
        if (which.rfind("macro:", 0) == 0) {
            if (n_players > 2)
                throw std::runtime_error("macro controllers support 1 or 2 players; requested " + std::to_string(n_players));
            // macro:prior | macro:mcts:N | macro:ac:FILE | macro:acmcts:FILE:N  (one decision every 20 s, Wonder race)
            std::string rest = which.substr(6);
            auto colon = rest.find(':');
            live->macro_algo = rest.substr(0, colon);
            std::string arg = colon == std::string::npos ? "" : rest.substr(colon + 1);
            aoe::MacroEnv::gen_map_size = map_size;
            live->env = std::make_unique<aoe::MacroEnv>(seed, 3600, tick, legacy != 0, mech, key, n_players);
            live->env->enable_wonder(3600);
            live->env->interval = 20;
            int sims = 4;
            if (live->macro_algo == "mcts" && !arg.empty()) sims = std::stoi(arg);
            if (live->macro_algo == "ac" || live->macro_algo == "acmcts") {
                std::string file = arg, n;
                if (live->macro_algo == "acmcts") {
                    auto c2 = arg.rfind(':');
                    if (c2 != std::string::npos) { file = arg.substr(0, c2); sims = std::stoi(arg.substr(c2 + 1)); }
                }
                if (!aoe::load_ac(file, live->ac)) throw std::runtime_error("cannot read actor weights " + file);
                if (live->macro_algo == "acmcts") {
                    const aoe::AcModel* model = &live->ac;
                    live->env->prior_fn = std::make_shared<std::function<int(aoe::MacroEnv&)>>(
                        [model](aoe::MacroEnv& e) { return model->logits_pick(e, true, nullptr, nullptr, nullptr, nullptr); });
                }
            }
            live->mcts = std::make_unique<aoe::Mcts>(sims, static_cast<uint32_t>(seed));
            build_map(*live);
            build_frame(*live);
            return live.release();
        }
        live->sim = std::make_unique<aoe::Simulation>(seed, tick, map_size, n_players, "none", -1, fog != 0, legacy != 0, mech, key);
        live->policies.resize(n_players);
        for (int i = 0; i < n_players; ++i) {
            if (which == "boom") live->policies[i] = aoe::Policy::boom_rule();
            // "prior": the macro-action prior checklist run by the policy itself (auto_macro).
            if (which == "prior") {
                live->policies[i] = aoe::Policy::prior_rule();
                live->policies[i].auto_macro = true;
            }
            // "start": the search start vector. "vector:FILE": a searched vector (103 numbers).
            if (which == "start" || which.rfind("vector:", 0) == 0) {
                double x[aoe::NCOORD];
                if (which == "start") aoe::start_vector(x);
                else if (!aoe::read_vector_file(which.substr(7), x)) throw std::runtime_error("cannot read " + which.substr(7));
                live->policies[i] = aoe::Policy::boom_rule();
                aoe::apply_search_vector(live->policies[i], x);
            }
            live->policies[i].player = i + 1;
        }
        build_map(*live);
        build_frame(*live);
        return live.release();
    } catch (const std::exception& ex) {
        g_error = ex.what();
        return nullptr;
    }
}

void aoe_live_destroy(void* match) { delete as_live(match); }

int aoe_live_test_move(void* match, int id, double x, double y) {
    Live* live = as_live(match);
    if (!live || !live->S()) return -1;
    aoe::Villager* villager = live->S()->villagers.get(id);
    if (!villager) return -1;
    villager->position = {x, y};
    live->S()->update_fog();
    live->discard_frame();
    return 0;
}

int aoe_live_test_progress(void* match, int id, double progress) {
    Live* live = as_live(match);
    if (!live || !live->S()) return -1;
    aoe::Building* building = live->S()->world.buildings.get(id);
    if (!building) return -1;
    building->progress = progress;
    live->S()->update_fog();
    live->discard_frame();
    return 0;
}

int aoe_live_set_view(void* match, int player) {
    Live* live = as_live(match);
    if (!live || !live->S()) return -1;
    if (player < 0 || player > live->S()->n_players) {
        g_error = "view player is outside this match";
        return -1;
    }
    live->view_player = player;
    live->discard_frame();
    return 0;
}

const char* aoe_live_last_error(void) { return g_error.c_str(); }

int aoe_live_step(void* match) {
    Live* live = as_live(match);
    if (!live || !live->S()) return -1;
    try {
        if (live->env) {
            aoe::MacroEnv& env = *live->env;
            if (env.sim.time + 1e-9 >= live->next_decision) {
                int a = 0;
                if (live->macro_algo == "prior") a = env.prior_index();
                else if (live->macro_algo == "ac") a = live->ac.logits_pick(env, true, nullptr, nullptr, nullptr, nullptr);
                else a = live->mcts->choose(env);
                env.apply_action(a);
                live->next_decision += env.interval;
            }
            env.pol.update(env.sim);
            if (env.n_players >= 2) env.opponent.update(env.sim);
            env.sim.step();
            live->discard_frame();
            return 0;
        }
        for (aoe::Policy& pol : live->policies) pol.update(*live->sim);
        live->sim->step();
        live->discard_frame();
        return 0;
    } catch (const std::exception& ex) {
        g_error = ex.what();
        return -1;
    }
}

int aoe_live_map_size(void* match) {
    Live* live = as_live(match);
    return live ? static_cast<int>(live->mapblob.size()) : -1;
}

int aoe_live_copy_map(void* match, uint8_t* dst, int cap) {
    Live* live = as_live(match);
    if (!live || !dst) return -1;
    if (cap < static_cast<int>(live->mapblob.size())) return -1;
    std::memcpy(dst, live->mapblob.data(), live->mapblob.size());
    return static_cast<int>(live->mapblob.size());
}

int aoe_live_frame_size(void* match) {
    Live* live = as_live(match);
    if (!live) return -1;
    if (!live->frame_ready) build_frame(*live);
    return static_cast<int>(live->frame.size());
}

int aoe_live_copy_frame(void* match, uint8_t* dst, int cap) {
    Live* live = as_live(match);
    if (!live || !dst) return -1;
    if (!live->frame_ready) build_frame(*live);
    if (cap < static_cast<int>(live->frame.size())) return -1;
    std::memcpy(dst, live->frame.data(), live->frame.size());
    live->frame_copied = true;
    return static_cast<int>(live->frame.size());
}

// ---------------------------------------------------------------------------------------------
// v6 (16 Nov 2026): the macro-action environment for Python learners (classical RL trials,
// actor-critic with shaping). One MacroEnv per handle; the same environment macroeval uses
// (Wonder race, decision every 20 s, 120-tile generator maps). The original ABI reads 119 values.
// The sized entry point also accepts the current vector.
// micro_only applies only the micro coordinates (as macroeval --micro does).
// ---------------------------------------------------------------------------------------------
namespace {
const char* k_mech_default = AOE2_REVISED_DIR "/data/mechanics.json";
}

extern "C" {

void* aoe_macro_create(int seed, const char* map_key, const char* civ, double horizon, int landing_rule, const double* vector, int micro_only) {
    return aoe_macro_create_sized(seed, map_key, civ, horizon, landing_rule, vector, vector ? aoe::LEGACY_NCOORD : 0, micro_only);
}

void* aoe_macro_create_sized(int seed, const char* map_key, const char* civ, double horizon, int landing_rule,
                             const double* vector, int vector_size, int micro_only) {
    try {
        if (vector ? (vector_size != aoe::LEGACY_NCOORD && vector_size != aoe::NCOORD) : vector_size != 0)
            throw std::invalid_argument("invalid policy vector length");
        aoe::MacroEnv::gen_map_size = 120;
        aoe::default_civ() = civ && *civ ? civ : "generic";
        std::string key = map_key ? map_key : "";
        if (key == "gen") key.clear();
        auto* env = new aoe::MacroEnv(seed, horizon, 0.5, false, k_mech_default, key, 1);
        env->enable_wonder(horizon);
        env->interval = 20;
        env->pol.landing_rule = landing_rule;
        if (vector) {
            double full[aoe::NCOORD];
            aoe::start_vector(full);
            std::copy_n(vector, vector_size, full);
            if (micro_only) {
                aoe::Policy t = env->pol;
                aoe::apply_search_vector(t, full);
                aoe::copy_micro(env->pol, t);
            } else {
                aoe::apply_search_vector(env->pol, full);
            }
        }
        return env;
    } catch (const std::exception& e) {
        g_error = e.what();
        return nullptr;
    }
}

void aoe_macro_destroy(void* env) { delete static_cast<aoe::MacroEnv*>(env); }

int aoe_macro_n_actions(void) { return static_cast<int>(aoe::macro_action_names().size()); }

const char* aoe_macro_action_name(int a) {
    const auto& n = aoe::macro_action_names();
    return a >= 0 && a < static_cast<int>(n.size()) ? n[a].c_str() : "";
}

int aoe_macro_features(void* h, double* out, int cap) {
    auto* env = static_cast<aoe::MacroEnv*>(h);
    auto f = aoe::macro_features(*env);
    int n = static_cast<int>(f.size());
    for (int i = 0; i < n && i < cap; ++i) out[i] = f[i];
    return n;
}

int aoe_macro_legal(void* h, int* out, int cap) {
    auto* env = static_cast<aoe::MacroEnv*>(h);
    auto l = env->legal_indices();
    int n = static_cast<int>(l.size());
    for (int i = 0; i < n && i < cap; ++i) out[i] = l[i];
    return n;
}

int aoe_macro_prior(void* h) { return static_cast<aoe::MacroEnv*>(h)->prior_index(); }

double aoe_macro_step(void* h, int action) {
    try {
        return static_cast<aoe::MacroEnv*>(h)->step(action);
    } catch (const std::exception& e) {
        g_error = e.what();
        static_cast<aoe::MacroEnv*>(h)->done = true;
        return 0;
    }
}

int aoe_macro_done(void* h) {
    auto* env = static_cast<aoe::MacroEnv*>(h);
    return env->done || env->sim.time + 1e-9 >= env->horizon;
}

// out: time, wonder_done_at (-1), age rank 0-3, wonder progress, stock x4, gathered x4, villagers,
// feudal_t, castle_t, imperial_t (-1 if not reached). Returns the count written (16).
int aoe_macro_result(void* h, double* out, int cap) {
    auto* env = static_cast<aoe::MacroEnv*>(h);
    const aoe::Simulation& s = env->sim;
    const aoe::Player& p = s.players[1];
    double prog = 0;
    for (int id : s.world.buildings.order) {
        const aoe::Building* b = s.world.buildings.get(id);
        if (b && b->owner == 1 && b->kind == "wonder") prog = std::max(prog, b->progress);
    }
    int vil = 0;
    for (int id : s.villagers.order)
        if (const aoe::Villager* v = s.villagers.get(id); v && v->owner == 1) ++vil;
    auto age_t = [&](const char* r) {
        for (const auto& e : s.events)
            if (e.kind == "research_completed" && e.research == r) return e.time;
        return -1.0;
    };
    double v[16] = {s.time, p.wonder_done_at, static_cast<double>(p.age == "feudal" ? 1 : p.age == "castle" ? 2 : p.age == "imperial" ? 3 : 0), prog,
                    p.stock[0], p.stock[1], p.stock[2], p.stock[3], p.gathered[0], p.gathered[1], p.gathered[2], p.gathered[3],
                    static_cast<double>(vil), age_t("feudal_age"), age_t("castle_age"), age_t("imperial_age")};
    for (int i = 0; i < 16 && i < cap; ++i) out[i] = v[i];
    return 16;
}

}  // extern "C"
