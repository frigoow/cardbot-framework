#pragma once
// The distilled fast policy as an agent and as a prior (docs/DESIGN.md, steps 7
// and 8). It reads the state the game's Encoder writes (cardbot/env.h) and
// scores each legal action by its output slot (Encoder::actionSlot). As the
// play-out agent of rolloutAgent (cardbot/agents.h), or a game's own search,
// it replaces random play-outs; legalLogits() gives a search its move prior.

#include "cardbot/agents.h"
#include "cardbot/env.h"
#include "cardbot/models.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace cardbot {

/** The fast policy's logit for each of g's legal actions (in legalActions() order). */
template <class G, class Enc>
std::vector<float> legalLogits(const FastPolicyModel& model, const Enc& enc, const G& g,
                               const std::vector<ActionOf<G>>& legal) {
    thread_local std::vector<float> state, history, logits;
    state.assign(std::size_t(Enc::kStateDim), 0.0f);
    history.assign(std::size_t(Enc::kMaxPlies) * Enc::kPlyDim, 0.0f);
    logits.resize(std::size_t(model.outDim()));
    const int seat = g.toMove();
    enc.encode(g, seat, state.data(), history.data());
    model.forward(state.data(), logits.data());
    std::vector<float> out(legal.size());
    for (std::size_t k = 0; k < legal.size(); ++k) {
        const int slot = actionSlot(enc, g, seat, legal[k], int(k));
        if (slot < 0 || slot >= model.outDim()) throw std::out_of_range("cardbot: action slot outside the policy's outputs");
        out[k] = logits[std::size_t(slot)];
    }
    return out;
}

/**
 * Picks an index from `logits`: argmax when temperature <= 0, otherwise a
 * softmax(logits / temperature) draw driven by a deterministic SplitMix64 hash
 * of (world_seed, step). Using the same (world_seed, step) across candidate
 * moves inside a search preserves Common Random Numbers and thread-independent
 * determinism without extra allocations.
 */
inline std::size_t sampleLogits(const std::vector<float>& logits, double temperature,
                                std::uint64_t world_seed, std::uint64_t step) {
    if (logits.empty()) throw std::invalid_argument("sampleLogits: empty logits");
    if (logits.size() == 1) return 0;
    std::size_t best = 0;
    float mx = logits[0];
    for (std::size_t k = 1; k < logits.size(); ++k) {
        if (logits[k] > mx) { mx = logits[k]; best = k; }
    }
    if (temperature <= 0.0) return best;

    std::uint64_t z = world_seed ^ (step * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    const double u = double(z >> 11) * (1.0 / 9007199254740992.0);  // [0, 1)

    const double inv_t = 1.0 / temperature;
    double sum = 0.0;
    for (float v : logits) sum += std::exp((double(v) - double(mx)) * inv_t);
    double target = u * sum;
    for (std::size_t k = 0; k + 1 < logits.size(); ++k) {
        target -= std::exp((double(logits[k]) - double(mx)) * inv_t);
        if (target <= 0.0) return k;
    }
    return logits.size() - 1;
}

/**
 * Plays the fast policy: the highest-logit legal action, or with temperature
 * > 0 one sampled from softmax(logits / temperature) over the legal actions.
 */
template <class G, class Enc>
Agent<G> fastPolicyAgent(std::shared_ptr<const FastPolicyModel> model, Enc enc = Enc(), double temperature = 0.0) {
    if (!model || !model->loaded()) throw std::invalid_argument("fastPolicyAgent: no loaded model");
    if (model->stateDim() != Enc::kStateDim) throw std::invalid_argument("fastPolicyAgent: state size differs from the encoder's");
    return [model, enc, temperature](const G& g, std::mt19937_64& rng) {
        const auto legal = g.legalActions();
        if (legal.size() == 1) return legal[0];
        const auto lg = legalLogits(*model, enc, g, legal);
        if (temperature <= 0.0) return legal[std::size_t(std::max_element(lg.begin(), lg.end()) - lg.begin())];
        const float mx = *std::max_element(lg.begin(), lg.end());
        std::vector<double> w(lg.size());
        for (std::size_t k = 0; k < lg.size(); ++k) w[k] = std::exp((double(lg[k]) - mx) / temperature);
        return legal[std::discrete_distribution<std::size_t>(w.begin(), w.end())(rng)];
    };
}

}  // namespace cardbot
