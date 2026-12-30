/* C ABI for the pygame window and the native window.
   Both call aoe_live_step, then copy one little-endian frame.
   A frame is the drawable state after that tick, which the pygame
   timeline keeps so scrubbing and reverse playback do not re-step. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void* aoe_live_create(int seed, double tick, int n_players, int map_size,
                      const char* map_key, int fog, int legacy, const char* policy,
                      const char* mechanics_path);
void aoe_live_destroy(void* match);
/* 0 keeps the full spectator frame. 1..n writes that seat's own observations. */
int aoe_live_set_view(void* match, int player);
const char* aoe_live_last_error(void);
int aoe_live_step(void* match);
int aoe_live_map_size(void* match);
int aoe_live_copy_map(void* match, uint8_t* dst, int cap);
int aoe_live_frame_size(void* match);
int aoe_live_copy_frame(void* match, uint8_t* dst, int cap);

/* v6: macro-action environment for Python learners (see live_api.cpp). */
void* aoe_macro_create(int seed, const char* map_key, const char* civ, double horizon, int landing_rule,
                       const double* vector, int micro_only);
/* Explicit length for callers with either a 119- or 121-value base vector. Use 0 for a null vector. */
void* aoe_macro_create_sized(int seed, const char* map_key, const char* civ, double horizon, int landing_rule,
                             const double* vector, int vector_size, int micro_only);
void aoe_macro_destroy(void* env);
/* 23 Dec 2026: nonzero keeps the age rewards on a solo game's last step (MacroEnv::keep_age_rewards),
   as rl_train --reward-mode cpp does; off by default, which reproduces the earlier reward. */
void aoe_macro_set_keep_age_rewards(void* env, int on);
int aoe_macro_n_actions(void);
const char* aoe_macro_action_name(int a);
int aoe_macro_features(void* env, double* out, int cap);
int aoe_macro_legal(void* env, int* out, int cap);
int aoe_macro_prior(void* env);
double aoe_macro_step(void* env, int action);
int aoe_macro_done(void* env);
int aoe_macro_result(void* env, double* out, int cap);

#ifdef __cplusplus
}
#endif
