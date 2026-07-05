#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <juce_gui_extra/juce_gui_extra.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <random>
#include <vector>

namespace
{
constexpr int kNeurons = 2048;
constexpr int kColumns = 64;
constexpr int kRows = 32;
constexpr int kFanIn = 12;
constexpr int kVoices = 8;
constexpr float kPi = juce::MathConstants<float>::pi;
constexpr float kTwoPi = juce::MathConstants<float>::twoPi;

const std::array<const char*, 6> kMemoryFragments
{{
    "Flickers of light and hope.",
    "The memory of the person that was and the music that lit up her face.",
    "Fragmented recollection of moments we shared.",
    "Silent interaction and knowing love.",
    "The caring role reversed and the need to do more.",
    "The feeling of loss when physical loss has not yet occurred."
}};

float clamp01 (float value)
{
    return std::clamp (value, 0.0f, 1.0f);
}

float lerp (float start, float end, float amount)
{
    return start + (end - start) * amount;
}

float midiToHz (float note)
{
    return 440.0f * std::pow (2.0f, (note - 69.0f) / 12.0f);
}

juce::String percentText (float value)
{
    return juce::String (juce::roundToInt (value * 100.0f)) + "%";
}

juce::String stageName (int index)
{
    switch (index)
    {
        case 0:  return "Intact recall";
        case 1:  return "Mild fragmentation";
        case 2:  return "Forced reconfiguration";
        case 3:  return "Sparse recall";
        default: return "Terminal sparks";
    }
}
} // namespace

struct VoiceState
{
    float frequency = 110.0f;
    float amplitude = 0.0f;
    float pan = 0.0f;
    float brightness = 0.5f;
    float fm = 0.0f;
    float roughness = 0.0f;
};

struct NeuralSnapshot
{
    std::array<float, kNeurons> activation {};
    std::array<float, kNeurons> vulnerability {};
    std::array<float, kNeurons> recentDeath {};
    std::array<uint8_t, kNeurons> alive {};
    std::array<VoiceState, kVoices> voices {};

    float health = 1.0f;
    float loss = 0.0f;
    float ageSeconds = 0.0f;
    float reconfigurationPressure = 0.0f;
    float deathShock = 0.0f;
    int liveCount = kNeurons;
    int deathCount = 0;
    int rewireCount = 0;
    int stage = 0;
};

class NeuralBrain
{
public:
    struct Parameters
    {
        float decaySpeed = 1.0f;
        float reconfiguration = 0.75f;
        float stimulation = 0.55f;
        float tone = 0.55f;
        bool holdLoss = false;
        int lesionBursts = 0;
    };

    NeuralBrain()
    {
        reset (0x5eed1234u);
    }

    void reset (uint32_t seed)
    {
        rng.seed (seed);
        ageSeconds = 0.0f;
        deathAccumulator = 0.0f;
        erosionAccumulator = 0.0f;
        reconfigurationFlash = 0.0f;
        deathShock = 0.0f;
        epochShock = 0.0f;
        degenerationPhase = randomFloat (0.0f, 1.0f);
        pulsePhase = randomFloat (0.0f, 1.0f);
        slowPhase = randomFloat (0.0f, 1.0f);
        liveCount = kNeurons;
        deathCount = 0;
        rewireCount = 0;
        lossEpoch = 0;

        for (int i = 0; i < kNeurons; ++i)
        {
            const auto x = static_cast<float> (i % kColumns) / static_cast<float> (kColumns - 1);
            const auto y = static_cast<float> (i / kColumns) / static_cast<float> (kRows - 1);
            const auto temporalLobe = std::exp (-8.0f * ((x - 0.5f) * (x - 0.5f) + (y - 0.72f) * (y - 0.72f)));
            const auto noisySusceptibility = randomFloat (0.0f, 0.34f);

            alive[(size_t) i] = 1;
            activity[(size_t) i] = randomFloat (-0.15f, 0.15f);
            nextActivity[(size_t) i] = activity[(size_t) i];
            bias[(size_t) i] = randomFloat (-0.16f, 0.16f);
            excitability[(size_t) i] = randomFloat (0.78f, 1.24f);
            vulnerability[(size_t) i] = clamp01 (0.24f + 0.54f * temporalLobe + noisySusceptibility);
            recentDeath[(size_t) i] = 0.0f;
        }

        for (int target = 0; target < kNeurons; ++target)
        {
            for (int tap = 0; tap < kFanIn; ++tap)
            {
                sources[(size_t) target][(size_t) tap] = static_cast<uint16_t> (chooseSourceFor (target));
                weights[(size_t) target][(size_t) tap] = makeWeight();
            }
        }

        updateVoices ({});
    }

    void step (float dt, const Parameters& parameters)
    {
        ageSeconds += dt;
        reconfigurationFlash = std::max (0.0f, reconfigurationFlash - dt * 1.55f);
        deathShock = std::max (0.0f, deathShock - dt * (0.72f + getHealth() * 0.62f));
        epochShock = std::max (0.0f, epochShock - dt * (0.20f + getLoss() * 0.30f));
        slowPhase = std::fmod (slowPhase + dt * (0.018f + 0.02f * getLoss()), 1.0f);
        pulsePhase = std::fmod (pulsePhase + dt * (0.46f + 0.85f * parameters.stimulation + 2.8f * getLoss() + deathShock * 5.0f + epochShock * 3.0f), 1.0f);

        for (auto& recent : recentDeath)
            recent = std::max (0.0f, recent - dt * 0.9f);

        advanceField (dt, parameters);

        if (! parameters.holdLoss)
        {
            const auto loss = getLoss();
            const auto networkScale = static_cast<float> (kNeurons) / 768.0f;
            const auto deathsPerSecond = networkScale * parameters.decaySpeed * (0.32f + 0.42f * parameters.stimulation + 3.35f * loss * loss);
            deathAccumulator += dt * deathsPerSecond;

            while (deathAccumulator >= 1.0f && liveCount > 12)
            {
                killOneNeuron (parameters.reconfiguration);
                deathAccumulator -= 1.0f;
            }

            erodeSynapses (dt, parameters);
        }

        const int lesions = std::clamp (parameters.lesionBursts, 0, 12);
        for (int burst = 0; burst < lesions; ++burst)
        {
            const int count = 8 + juce::roundToInt (10.0f * parameters.reconfiguration);
            for (int i = 0; i < count && liveCount > 12; ++i)
                killOneNeuron (parameters.reconfiguration);
        }

        advanceLossEpochs (parameters.reconfiguration);
        degenerationPhase = std::fmod (degenerationPhase + dt * (0.018f + getLoss() * 0.55f + getLoss() * getLoss() * 1.4f + epochShock * 0.65f), 1.0f);
        updateVoices (parameters);
    }

    VoiceState getVoice (int index) const
    {
        return voices[(size_t) std::clamp (index, 0, kVoices - 1)];
    }

    float getHealth() const
    {
        return static_cast<float> (liveCount) / static_cast<float> (kNeurons);
    }

    float getLoss() const
    {
        return 1.0f - getHealth();
    }

    float getReconfigurationFlash() const
    {
        return reconfigurationFlash;
    }

    float getDeathShock() const
    {
        return deathShock;
    }

    float getEpochShock() const
    {
        return epochShock;
    }

    float getDegenerationPhase() const
    {
        return degenerationPhase;
    }

    int getLossEpoch() const
    {
        return lossEpoch;
    }

    NeuralSnapshot makeSnapshot() const
    {
        NeuralSnapshot snapshot;
        snapshot.activation = activity;
        snapshot.vulnerability = vulnerability;
        snapshot.recentDeath = recentDeath;
        snapshot.alive = alive;
        snapshot.voices = voices;
        snapshot.health = getHealth();
        snapshot.loss = getLoss();
        snapshot.ageSeconds = ageSeconds;
        snapshot.reconfigurationPressure = reconfigurationFlash;
        snapshot.deathShock = deathShock;
        snapshot.liveCount = liveCount;
        snapshot.deathCount = deathCount;
        snapshot.rewireCount = rewireCount;

        if (snapshot.loss < 0.12f)       snapshot.stage = 0;
        else if (snapshot.loss < 0.35f)  snapshot.stage = 1;
        else if (snapshot.loss < 0.64f)  snapshot.stage = 2;
        else if (snapshot.loss < 0.86f)  snapshot.stage = 3;
        else                             snapshot.stage = 4;

        return snapshot;
    }

private:
    float randomFloat (float low, float high)
    {
        return std::uniform_real_distribution<float> (low, high) (rng);
    }

    int randomInt (int lowInclusive, int highInclusive)
    {
        return std::uniform_int_distribution<int> (lowInclusive, highInclusive) (rng);
    }

    float makeWeight()
    {
        const auto sign = randomFloat (0.0f, 1.0f) < 0.78f ? 1.0f : -1.0f;
        return sign * randomFloat (0.16f, 0.92f) / std::sqrt (static_cast<float> (kFanIn));
    }

    int randomLiveNeuron()
    {
        for (int attempt = 0; attempt < 96; ++attempt)
        {
            const auto candidate = randomInt (0, kNeurons - 1);
            if (alive[(size_t) candidate] != 0)
                return candidate;
        }

        for (int i = 0; i < kNeurons; ++i)
            if (alive[(size_t) i] != 0)
                return i;

        return 0;
    }

    int chooseSourceFor (int target)
    {
        if (randomFloat (0.0f, 1.0f) < 0.76f)
        {
            const auto targetX = target % kColumns;
            const auto targetY = target / kColumns;
            const auto radius = randomInt (1, 7);
            const auto x = std::clamp (targetX + randomInt (-radius, radius), 0, kColumns - 1);
            const auto y = std::clamp (targetY + randomInt (-radius, radius), 0, kRows - 1);
            const auto candidate = y * kColumns + x;

            if (alive[(size_t) candidate] != 0)
                return candidate;
        }

        return randomLiveNeuron();
    }

    void advanceField (float dt, const Parameters& parameters)
    {
        const auto loss = getLoss();
        const auto health = getHealth();
        const auto shock = deathShock;
        const auto epoch = epochShock;
        const auto gain = 1.0f + loss * parameters.reconfiguration * 14.0f + shock * 7.0f + epoch * 16.0f;
        const auto pulse = std::pow (std::max (0.0f, std::sin (pulsePhase * kTwoPi)), 7.0f);
        const auto alpha = std::clamp (dt * (11.0f + 12.0f * parameters.stimulation + 58.0f * loss + 48.0f * shock + 95.0f * epoch), 0.018f, 0.86f);

        for (int i = 0; i < kNeurons; ++i)
        {
            if (alive[(size_t) i] == 0)
            {
                nextActivity[(size_t) i] = 0.0f;
                continue;
            }

            float recurrent = 0.0f;

            for (int tap = 0; tap < kFanIn; ++tap)
            {
                const auto source = sources[(size_t) i][(size_t) tap];
                if (alive[(size_t) source] != 0)
                    recurrent += activity[(size_t) source] * weights[(size_t) i][(size_t) tap];
            }

            const auto x = static_cast<float> (i % kColumns) / static_cast<float> (kColumns - 1);
            const auto y = static_cast<float> (i / kColumns) / static_cast<float> (kRows - 1);
            const auto breath = std::sin (kTwoPi * (slowPhase + x * 1.7f - y * 0.9f));
            const auto recall = std::cos (kTwoPi * (slowPhase * 0.71f + y * 2.3f));
            const auto traumaWave = std::sin (kTwoPi * (slowPhase * 3.1f + x * 7.0f - y * 4.0f));
            const auto epochWave = std::sin (kTwoPi * (degenerationPhase * 2.0f + x * (3.0f + lossEpoch % 9) + y * (2.0f + lossEpoch % 7)));
            const auto external = parameters.stimulation
                                * (0.10f * breath + 0.06f * recall + 0.20f * pulse * (1.0f - loss * vulnerability[(size_t) i]))
                                + shock * traumaWave * (0.45f + 0.75f * vulnerability[(size_t) i])
                                + (loss * 0.55f + epoch * 0.9f) * epochWave;
            const auto lesionNoise = randomFloat (-1.0f, 1.0f) * (0.012f + 0.72f * loss + 0.26f * reconfigurationFlash + 0.65f * shock + 1.1f * epoch);
            const auto cellularFatigue = std::max (0.06f, 1.0f - 0.9f * loss * vulnerability[(size_t) i] - 0.32f * shock * vulnerability[(size_t) i] - 0.45f * epoch * vulnerability[(size_t) i]);
            const auto drive = std::tanh ((recurrent * gain + bias[(size_t) i] + external + lesionNoise)
                                          * excitability[(size_t) i]
                                          * cellularFatigue);

            nextActivity[(size_t) i] = lerp (activity[(size_t) i], drive, alpha);

            if (randomFloat (0.0f, 1.0f) < loss * 0.011f + shock * 0.012f + epoch * 0.026f + (health < 0.28f ? 0.02f : 0.0f))
                nextActivity[(size_t) i] = randomFloat (-1.0f, 1.0f) * (0.18f + 0.35f * shock + 0.65f * epoch + 0.72f * loss);
        }

        activity.swap (nextActivity);
    }

    void erodeSynapses (float dt, const Parameters& parameters)
    {
        const auto loss = getLoss();
        erosionAccumulator += dt * parameters.decaySpeed * (0.32f + 30.0f * loss + 90.0f * loss * loss + 42.0f * deathShock + 70.0f * epochShock);

        while (erosionAccumulator >= 1.0f)
        {
            const auto target = randomLiveNeuron();
            const auto tap = randomInt (0, kFanIn - 1);

            if (randomFloat (0.0f, 1.0f) < 0.55f + 0.42f * loss + 0.55f * deathShock + 0.55f * epochShock)
                weights[(size_t) target][(size_t) tap] *= randomFloat (-0.42f, 0.64f);
            else
                weights[(size_t) target][(size_t) tap] += makeWeight() * (0.18f + 1.7f * deathShock + 2.8f * epochShock + loss * 1.9f) * parameters.reconfiguration;

            if (std::abs (weights[(size_t) target][(size_t) tap]) < 0.015f
                || randomFloat (0.0f, 1.0f) < deathShock * (0.12f + 0.26f * loss) + epochShock * (0.22f + 0.42f * loss))
            {
                sources[(size_t) target][(size_t) tap] = static_cast<uint16_t> (chooseSourceFor (target));
                weights[(size_t) target][(size_t) tap] = makeWeight() * (0.55f + parameters.reconfiguration + deathShock * 1.8f + epochShock * 3.6f + loss * 2.8f);
                ++rewireCount;
            }

            erosionAccumulator -= 1.0f;
        }
    }

    void killOneNeuron (float reconfiguration)
    {
        int chosen = -1;
        float bestScore = -1.0f;

        for (int attempt = 0; attempt < 28; ++attempt)
        {
            const auto candidate = randomInt (0, kNeurons - 1);
            if (alive[(size_t) candidate] == 0)
                continue;

            const auto score = vulnerability[(size_t) candidate]
                             * (0.75f + std::abs (activity[(size_t) candidate]))
                             * randomFloat (0.65f, 1.35f);

            if (score > bestScore)
            {
                bestScore = score;
                chosen = candidate;
            }
        }

        if (chosen < 0)
            chosen = randomLiveNeuron();

        const auto lossBefore = getLoss();
        const auto deathImpact = clamp01 ((0.055f + 0.11f * reconfiguration)
                                          * (1.0f + 2.8f * lossBefore)
                                          * (0.75f + vulnerability[(size_t) chosen] * 0.9f)
                                          + std::abs (activity[(size_t) chosen]) * 0.12f);

        alive[(size_t) chosen] = 0;
        activity[(size_t) chosen] = 0.0f;
        nextActivity[(size_t) chosen] = 0.0f;
        recentDeath[(size_t) chosen] = 1.0f;
        ++deathCount;
        --liveCount;

        deathShock = std::min (1.0f, deathShock + deathImpact);
        shockSurroundingCells (chosen, deathImpact, reconfiguration);
        rewireAfterDeath (chosen, reconfiguration);
        reconfigurationFlash = std::min (1.0f, reconfigurationFlash + 0.045f + 0.08f * reconfiguration + deathImpact * 0.75f);
    }

    void shockSurroundingCells (int deadNeuron, float impact, float reconfiguration)
    {
        const auto centreX = deadNeuron % kColumns;
        const auto centreY = deadNeuron / kColumns;
        const auto radius = 5 + juce::roundToInt (14.0f * impact + 7.0f * reconfiguration + 8.0f * getLoss());

        for (int attempt = 0; attempt < 80 + juce::roundToInt (330.0f * impact + 190.0f * getLoss()); ++attempt)
        {
            const auto x = std::clamp (centreX + randomInt (-radius, radius), 0, kColumns - 1);
            const auto y = std::clamp (centreY + randomInt (-radius, radius), 0, kRows - 1);
            const auto target = y * kColumns + x;

            if (alive[(size_t) target] == 0)
                continue;

            const auto kick = randomFloat (-1.0f, 1.0f) * impact * (1.0f + vulnerability[(size_t) target] * 1.8f + getLoss() * 1.5f);
            activity[(size_t) target] = std::clamp (activity[(size_t) target] + kick, -1.0f, 1.0f);
            excitability[(size_t) target] = std::clamp (excitability[(size_t) target] + randomFloat (-0.22f, 0.28f) * (impact + getLoss() * 0.35f),
                                                       0.18f,
                                                       4.2f);
        }
    }

    void advanceLossEpochs (float reconfiguration)
    {
        const auto targetEpoch = std::clamp (static_cast<int> (getLoss() * 48.0f), 0, 48);

        while (lossEpoch < targetEpoch)
        {
            ++lossEpoch;
            forceLossEpochShift (lossEpoch, reconfiguration);
        }
    }

    void forceLossEpochShift (int epoch, float reconfiguration)
    {
        const auto loss = getLoss();
        const auto intensity = clamp01 (0.12f + loss * 1.25f + static_cast<float> (epoch) / 60.0f);
        const auto edits = 24 + juce::roundToInt (80.0f * intensity + 150.0f * loss);

        epochShock = std::min (1.0f, epochShock + 0.18f + 0.55f * intensity);
        reconfigurationFlash = std::min (1.0f, reconfigurationFlash + 0.12f + 0.28f * intensity);
        degenerationPhase = randomFloat (0.0f, 1.0f);

        for (int i = 0; i < edits; ++i)
        {
            const auto target = randomLiveNeuron();
            const auto tap = randomInt (0, kFanIn - 1);

            sources[(size_t) target][(size_t) tap] = static_cast<uint16_t> (chooseSourceFor (target));
            weights[(size_t) target][(size_t) tap] = makeWeight() * (0.45f + reconfiguration + intensity * 3.2f);
            bias[(size_t) target] = std::clamp (bias[(size_t) target] + randomFloat (-0.22f, 0.22f) * intensity, -0.9f, 0.9f);
            excitability[(size_t) target] = std::clamp (excitability[(size_t) target] + randomFloat (-0.35f, 0.42f) * intensity, 0.12f, 4.4f);

            if (randomFloat (0.0f, 1.0f) < 0.55f + loss * 0.35f)
                activity[(size_t) target] = randomFloat (-1.0f, 1.0f) * intensity;

            ++rewireCount;
        }
    }

    void rewireAfterDeath (int deadNeuron, float reconfiguration)
    {
        for (int target = 0; target < kNeurons; ++target)
        {
            if (alive[(size_t) target] == 0)
                continue;

            for (int tap = 0; tap < kFanIn; ++tap)
            {
                const auto forced = sources[(size_t) target][(size_t) tap] == deadNeuron;
                const auto opportunistic = randomFloat (0.0f, 1.0f) < 0.00035f * (1.0f + 18.0f * reconfiguration + 46.0f * deathShock + 80.0f * epochShock + 82.0f * getLoss());

                if (forced || opportunistic)
                {
                    sources[(size_t) target][(size_t) tap] = static_cast<uint16_t> (chooseSourceFor (target));
                    weights[(size_t) target][(size_t) tap] = makeWeight() * (0.78f + 0.62f * reconfiguration + deathShock * 1.7f + epochShock * 2.8f + getLoss() * 2.2f);
                    ++rewireCount;
                }
            }
        }

        const auto reshapedCells = 2 + juce::roundToInt (20.0f * reconfiguration + 74.0f * deathShock + 140.0f * epochShock + 90.0f * getLoss());
        for (int i = 0; i < reshapedCells; ++i)
        {
            const auto target = randomLiveNeuron();
            excitability[(size_t) target] = std::clamp (excitability[(size_t) target] + randomFloat (-0.055f, 0.085f) * reconfiguration,
                                                       0.42f,
                                                       2.15f);
            bias[(size_t) target] = std::clamp (bias[(size_t) target] + randomFloat (-0.04f, 0.04f) * reconfiguration,
                                                -0.52f,
                                                0.52f);
        }
    }

    void updateVoices (const Parameters& parameters)
    {
        static constexpr std::array<std::array<int, 15>, 6> scales
        {{
            {{ 0, 2, 3, 5, 7, 10, 12, 14, 15, 17, 19, 22, 24, 26, 27 }},
            {{ 0, 1, 3, 6, 7, 8, 12, 13, 15, 18, 19, 20, 24, 25, 27 }},
            {{ 0, 2, 5, 6, 11, 12, 14, 17, 18, 23, 24, 26, 29, 30, 35 }},
            {{ 0, 1, 2, 4, 6, 9, 13, 14, 16, 18, 21, 25, 26, 28, 30 }},
            {{ 0, 5, 6, 7, 12, 17, 18, 19, 24, 29, 30, 31, 36, 41, 42 }},
            {{ 0, 1, 6, 11, 12, 13, 18, 23, 24, 25, 30, 35, 36, 37, 42 }}
        }};

        const auto loss = getLoss();
        const auto health = getHealth();
        const auto shock = deathShock;
        const auto epoch = epochShock;
        const auto lossCurve = loss * loss;
        const auto pulse = std::pow (std::max (0.0f, std::sin (pulsePhase * kTwoPi)), 5.0f);
        const auto chronicStage = std::clamp (static_cast<int> (loss * static_cast<float> (scales.size())), 0, static_cast<int> (scales.size() - 1));
        const auto chronicStageFloat = static_cast<float> (chronicStage);
        const auto& scale = scales[(size_t) chronicStage];

        for (int voice = 0; voice < kVoices; ++voice)
        {
            const auto start = voice * kNeurons / kVoices;
            const auto end = (voice + 1) * kNeurons / kVoices;
            float energy = 0.0f;
            float signedMean = 0.0f;
            float shimmer = 0.0f;
            int aliveInPool = 0;

            for (int i = start; i < end; ++i)
            {
                if (alive[(size_t) i] == 0)
                    continue;

                ++aliveInPool;
                const auto value = activity[(size_t) i];
                energy += std::abs (value);
                signedMean += value;
                shimmer += value * value;
            }

            const auto poolSize = static_cast<float> (end - start);
            const auto aliveFraction = static_cast<float> (aliveInPool) / poolSize;
            const auto meanEnergy = aliveInPool > 0 ? energy / static_cast<float> (aliveInPool) : 0.0f;
            const auto meanSigned = aliveInPool > 0 ? signedMean / static_cast<float> (aliveInPool) : 0.0f;
            const auto instability = aliveInPool > 0 ? std::sqrt (shimmer / static_cast<float> (aliveInPool)) : 0.0f;
            const auto localLoss = 1.0f - aliveFraction;
            const auto poolTrauma = clamp01 (shock * 0.9f + epoch * 1.45f + reconfigurationFlash * 0.7f + localLoss * 1.6f + instability * loss * 1.25f);
            const auto voiceThreshold = 0.08f + static_cast<float> ((voice * 7 + 3) % 11) * 0.073f;
            const auto chronicGate = std::max (clamp01 ((voiceThreshold + 0.42f - loss) / 0.42f),
                                               (voice % 3 == chronicStage % 3) ? clamp01 ((loss - 0.62f) / 0.24f) * 0.55f : 0.0f);
            const auto epochGate = ((lossEpoch + voice * 3) % 7 == 0) ? 0.12f : (((lossEpoch + voice) % 5 == 0) ? 0.38f : 1.0f);

            const auto pitchSensor = clamp01 (0.5f + meanSigned * 0.85f + instability * 0.25f);
            auto scaleIndex = static_cast<int> (pitchSensor * static_cast<float> (scale.size() - 1))
                            + (voice * 2 + lossEpoch * (voice + 1) + static_cast<int> (loss * 31.0f + epoch * 19.0f)) % static_cast<int> (scale.size());

            if (randomFloat (0.0f, 1.0f) < poolTrauma * (0.2f + 0.65f * loss))
                scaleIndex += randomInt (-7 - chronicStage, 7 + chronicStage);

            scaleIndex = std::clamp (scaleIndex, 0, static_cast<int> (scale.size() - 1));

            const auto epochOffset = static_cast<float> (((lossEpoch * (voice + 2)) % 29) - 14);
            const auto octaveSag = loss * (voice % 3 == 0 ? 32.0f : 21.0f) + localLoss * 28.0f + static_cast<float> (chronicStage * 3);
            const auto memoryDrift = std::sin (degenerationPhase * kTwoPi * (1.0f + static_cast<float> (voice % 4)) + static_cast<float> (voice) * 0.72f)
                                   * (0.06f + 8.0f * loss + 5.5f * poolTrauma);
            const auto collapseJump = randomFloat (0.0f, 1.0f) < poolTrauma * (0.16f + 0.52f * loss) ? static_cast<float> (randomInt (-24 - chronicStage * 4, 24 + chronicStage * 4)) : 0.0f;
            const auto midi = 42.0f - loss * 20.0f + static_cast<float> (voice * (5 - chronicStage % 3)) + static_cast<float> (scale[(size_t) scaleIndex]) - octaveSag + collapseJump + epochOffset;
            const auto lateDetune = randomFloat (-9.0f, 9.0f) * (lossCurve + poolTrauma * 0.85f + epoch * 0.9f);
            const auto dyingFlare = 1.0f + pulse * poolTrauma * (1.4f + 3.2f * parameters.reconfiguration + chronicStageFloat * 0.65f);
            const auto dropout = randomFloat (0.0f, 1.0f) < localLoss * (0.18f + 0.48f * loss) + shock * 0.16f + epoch * 0.42f + loss * 0.18f
                               ? randomFloat (0.0f, 0.32f)
                               : 1.0f;

            voices[(size_t) voice].frequency = midiToHz (std::clamp (midi + memoryDrift + lateDetune, 8.0f, 104.0f));
            voices[(size_t) voice].amplitude = (0.015f + meanEnergy * 0.34f)
                                             * std::pow (aliveFraction, 0.54f)
                                             * (0.22f + 0.78f * health)
                                             * lerp (1.0f, 0.04f + pulse * (1.2f + chronicStageFloat * 0.55f), 0.54f + 0.95f * loss + 0.45f * epoch)
                                             * dyingFlare
                                             * dropout
                                             * chronicGate
                                             * epochGate;
            voices[(size_t) voice].pan = std::clamp (-0.82f + 1.64f * (static_cast<float> (voice) / static_cast<float> (kVoices - 1))
                                                     + std::sin (degenerationPhase * kTwoPi * (0.8f + static_cast<float> (voice) * 0.19f)) * (0.05f + 1.15f * loss + 0.9f * poolTrauma)
                                                     + randomFloat (-0.75f, 0.75f) * (poolTrauma + loss * 0.35f),
                                                     -0.95f,
                                                     0.95f);
            voices[(size_t) voice].brightness = clamp01 (parameters.tone * 0.62f + meanEnergy * 0.72f + loss * 0.35f + epoch * 0.8f + static_cast<float> (chronicStage) * 0.08f + poolTrauma * 0.85f);
            voices[(size_t) voice].fm = clamp01 (0.04f + instability * 1.2f + loss * 1.25f + epoch * 1.7f + reconfigurationFlash * 0.9f + poolTrauma * 1.15f);
            voices[(size_t) voice].roughness = clamp01 (loss * 1.35f + epoch * 1.4f + reconfigurationFlash * 0.9f + localLoss * 1.45f + poolTrauma * 1.05f + static_cast<float> (lossEpoch % 4) * 0.08f);

            if (aliveInPool == 0)
                voices[(size_t) voice].amplitude = 0.0f;
        }
    }

    std::mt19937 rng;
    std::array<float, kNeurons> activity {};
    std::array<float, kNeurons> nextActivity {};
    std::array<float, kNeurons> bias {};
    std::array<float, kNeurons> excitability {};
    std::array<float, kNeurons> vulnerability {};
    std::array<float, kNeurons> recentDeath {};
    std::array<uint8_t, kNeurons> alive {};
    std::array<std::array<uint16_t, kFanIn>, kNeurons> sources {};
    std::array<std::array<float, kFanIn>, kNeurons> weights {};
    std::array<VoiceState, kVoices> voices {};

    float ageSeconds = 0.0f;
    float deathAccumulator = 0.0f;
    float erosionAccumulator = 0.0f;
    float reconfigurationFlash = 0.0f;
    float deathShock = 0.0f;
    float epochShock = 0.0f;
    float degenerationPhase = 0.0f;
    float pulsePhase = 0.0f;
    float slowPhase = 0.0f;
    int liveCount = kNeurons;
    int deathCount = 0;
    int rewireCount = 0;
    int lossEpoch = 0;
};

class NeuralView final : public juce::Component
{
public:
    void setSnapshot (const NeuralSnapshot& next)
    {
        const auto dt = next.ageSeconds > snapshot.ageSeconds ? std::min (0.25f, next.ageSeconds - snapshot.ageSeconds) : 1.0f / 30.0f;
        advanceTextFragments (next, dt);
        snapshot = next;
        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xfff2f2f2));

        const auto outer = getLocalBounds().toFloat().reduced (0.5f);
        g.setGradientFill (juce::ColourGradient (juce::Colour (0xffffffff),
                                                 outer.getTopLeft(),
                                                 juce::Colour (0xffd8d8d8),
                                                 outer.getBottomLeft(),
                                                 false));
        g.fillRoundedRectangle (outer, 4.0f);
        g.setColour (juce::Colour (0xff9b9b9b));
        g.drawRoundedRectangle (outer, 4.0f, 1.0f);

        auto header = getLocalBounds().reduced (12, 8).removeFromTop (22);
        g.setColour (juce::Colour (0xff4c4c4c));
        g.setFont (juce::Font (juce::FontOptions (11.5f, juce::Font::bold)));
        g.drawFittedText ("FIELD", header.removeFromLeft (70), juce::Justification::centredLeft, 1);
        g.setFont (juce::Font (juce::FontOptions (11.5f)));
        g.drawFittedText (juce::String (kNeurons) + " / " + stageName (snapshot.stage), header, juce::Justification::centredRight, 1);

        auto grid = getLocalBounds().reduced (12, 10);
        grid.removeFromTop (26);
        const auto gridArea = grid.toFloat();
        g.setColour (juce::Colour (0xff151515));
        g.fillRect (gridArea);
        g.setColour (juce::Colour (0xff777777));
        g.drawRect (gridArea, 1.0f);

        const auto cellW = gridArea.getWidth() / static_cast<float> (kColumns);
        const auto cellH = gridArea.getHeight() / static_cast<float> (kRows);

        for (int row = 0; row < kRows; ++row)
        {
            for (int col = 0; col < kColumns; ++col)
            {
                const auto index = row * kColumns + col;
                const auto x = gridArea.getX() + static_cast<float> (col) * cellW;
                const auto y = gridArea.getY() + static_cast<float> (row) * cellH;
                const auto cell = juce::Rectangle<float> (x + 0.5f, y + 0.5f, std::max (1.0f, cellW - 1.0f), std::max (1.0f, cellH - 1.0f));

                if (snapshot.alive[(size_t) index] == 0)
                {
                    const auto recent = snapshot.recentDeath[(size_t) index];
                    if (recent > 0.0f)
                    {
                        g.setColour (juce::Colour::fromFloatRGBA (0.96f, 0.25f, 0.08f, 0.22f + 0.58f * recent));
                        g.fillRect (cell);
                    }
                    continue;
                }

                const auto voice = index * kVoices / kNeurons;
                const auto activity = std::abs (snapshot.activation[(size_t) index]);
                const auto vulnerable = snapshot.vulnerability[(size_t) index];
                const auto primitiveLevel = activity > 0.74f ? 1.0f : (activity > 0.38f ? 0.62f : (activity > 0.12f ? 0.28f : 0.08f));
                const auto hue = std::fmod (0.36f + static_cast<float> (voice % 4) * 0.045f + (vulnerable > 0.55f ? 0.045f : 0.0f), 1.0f);
                auto colour = juce::Colour::fromHSV (hue,
                                                     vulnerable > 0.55f ? 0.78f : 0.48f,
                                                     primitiveLevel,
                                                     1.0f);

                const auto traumaGlow = clamp01 (snapshot.reconfigurationPressure * 0.55f + snapshot.deathShock * 0.75f);
                if (traumaGlow > 0.0f && activity > 0.28f)
                    colour = colour.interpolatedWith (juce::Colour (0xffffc15a), traumaGlow * 0.42f);

                g.setColour (colour);
                g.fillRect (cell);
            }
        }

        g.setColour (juce::Colour (0x334a90d9));
        for (int col = 8; col < kColumns; col += 8)
        {
            const auto x = gridArea.getX() + static_cast<float> (col) * cellW;
            g.drawVerticalLine (juce::roundToInt (x), gridArea.getY(), gridArea.getBottom());
        }

        g.setColour (juce::Colour (0xffff9d00).withAlpha (0.16f + snapshot.deathShock * 0.35f));
        g.drawRect (gridArea, 1.0f);

        paintTextFragments (g, gridArea);
    }

private:
    struct TextFragment
    {
        juce::String text;
        float x = 0.0f;
        float y = 0.0f;
        float width = 0.35f;
        float age = 0.0f;
        float life = 4.0f;
        int lines = 2;
    };

    void advanceTextFragments (const NeuralSnapshot& next, float dt)
    {
        if (next.deathCount < lastDeathCount)
        {
            textFragments.clear();
            lastDeathCount = next.deathCount;
        }

        for (auto& fragment : textFragments)
            fragment.age += dt;

        textFragments.erase (std::remove_if (textFragments.begin(),
                                             textFragments.end(),
                                             [] (const TextFragment& fragment) { return fragment.age >= fragment.life; }),
                             textFragments.end());

        const auto newDeaths = std::max (0, next.deathCount - lastDeathCount);
        for (int i = 0; i < newDeaths; ++i)
            if (fragmentRandom.nextFloat() < 0.14f + next.loss * 0.36f + next.deathShock * 0.72f)
                addTextFragment (next);

        if (fragmentRandom.nextFloat() < dt * (0.025f + next.loss * 0.28f + next.deathShock * 2.4f))
            addTextFragment (next);

        lastDeathCount = next.deathCount;
    }

    void addTextFragment (const NeuralSnapshot& next)
    {
        if (textFragments.size() >= 7)
            textFragments.erase (textFragments.begin());

        TextFragment fragment;
        fragment.text = kMemoryFragments[(size_t) fragmentRandom.nextInt (static_cast<int> (kMemoryFragments.size()))];
        fragment.x = fragmentRandom.nextFloat() * 0.72f;
        fragment.y = 0.08f + fragmentRandom.nextFloat() * 0.78f;
        fragment.width = 0.2f + fragmentRandom.nextFloat() * 0.36f;
        fragment.life = 1.4f + fragmentRandom.nextFloat() * (4.4f - next.loss * 1.5f);
        fragment.lines = fragment.text.length() > 58 ? 4 : (fragment.text.length() > 34 ? 3 : 2);
        textFragments.push_back (fragment);
    }

    void paintTextFragments (juce::Graphics& g, juce::Rectangle<float> gridArea)
    {
        g.setFont (juce::Font (juce::FontOptions (juce::Font::getDefaultMonospacedFontName(), 12.0f, juce::Font::plain)));

        for (const auto& fragment : textFragments)
        {
            const auto fadeIn = clamp01 (fragment.age * 3.0f);
            const auto fadeOut = clamp01 ((fragment.life - fragment.age) * 1.8f);
            const auto alpha = fadeIn * fadeOut * clamp01 (0.26f + snapshot.loss * 0.55f + snapshot.deathShock * 0.45f);
            const auto jitter = std::sin (fragment.age * 21.0f + fragment.x * 31.0f) * (1.0f + snapshot.deathShock * 4.0f);
            auto area = juce::Rectangle<float> (gridArea.getX() + fragment.x * gridArea.getWidth() + jitter,
                                                gridArea.getY() + fragment.y * gridArea.getHeight(),
                                                fragment.width * gridArea.getWidth(),
                                                static_cast<float> (fragment.lines * 18));

            area = area.getIntersection (gridArea.reduced (4.0f));

            g.setColour ((fragment.age * 4.0f - std::floor (fragment.age * 4.0f) > 0.5f ? juce::Colour (0xfff3b44e)
                                                                                         : juce::Colour (0xffd9dfcc)).withAlpha (alpha));
            g.drawFittedText (fragment.text, area.toNearestInt(), juce::Justification::centredLeft, fragment.lines);
        }
    }

    NeuralSnapshot snapshot;
    std::vector<TextFragment> textFragments;
    juce::Random fragmentRandom;
    int lastDeathCount = 0;
};

class LegacyMacLookAndFeel final : public juce::LookAndFeel_V4
{
public:
    void drawButtonBackground (juce::Graphics& g,
                               juce::Button& button,
                               const juce::Colour& backgroundColour,
                               bool shouldDrawButtonAsHighlighted,
                               bool shouldDrawButtonAsDown) override
    {
        auto bounds = button.getLocalBounds().toFloat().reduced (0.5f);
        const auto base = button.getToggleState() ? juce::Colour (0xff4a90e2) : backgroundColour;
        const auto top = shouldDrawButtonAsDown ? base.darker (0.10f) : base.brighter (0.18f);
        const auto bottom = shouldDrawButtonAsDown ? base.brighter (0.03f) : base.darker (0.08f);

        g.setGradientFill (juce::ColourGradient (top, bounds.getTopLeft(), bottom, bounds.getBottomLeft(), false));
        g.fillRoundedRectangle (bounds, 5.0f);

        g.setColour (shouldDrawButtonAsHighlighted ? juce::Colour (0xff6aa9ee) : juce::Colour (0xff9da3a8));
        g.drawRoundedRectangle (bounds, 5.0f, 1.0f);

        g.setColour (juce::Colour (0xffffffff).withAlpha (button.getToggleState() ? 0.18f : 0.48f));
        g.drawHorizontalLine (button.getLocalBounds().getY() + 1, bounds.getX() + 4.0f, bounds.getRight() - 4.0f);
    }

    void drawButtonText (juce::Graphics& g,
                         juce::TextButton& button,
                         bool,
                         bool) override
    {
        g.setFont (juce::Font (juce::FontOptions (13.0f)));
        g.setColour (button.getToggleState() ? juce::Colours::white : juce::Colour (0xff2c2c2c));
        g.drawFittedText (button.getButtonText(),
                          button.getLocalBounds().reduced (8, 2),
                          juce::Justification::centred,
                          1);
    }

    void drawLinearSlider (juce::Graphics& g,
                           int x,
                           int y,
                           int width,
                           int height,
                           float sliderPos,
                           float,
                           float,
                           const juce::Slider::SliderStyle,
                           juce::Slider& slider) override
    {
        const auto centreY = static_cast<float> (y) + static_cast<float> (height) * 0.5f;
        auto track = juce::Rectangle<float> (static_cast<float> (x),
                                             centreY - 3.0f,
                                             static_cast<float> (width),
                                             6.0f);

        g.setColour (juce::Colour (0xffb7b7b7));
        g.fillRoundedRectangle (track, 3.0f);

        auto filled = track.withWidth (std::clamp (sliderPos - static_cast<float> (x), 0.0f, track.getWidth()));
        g.setGradientFill (juce::ColourGradient (juce::Colour (0xff56a3ef),
                                                 filled.getTopLeft(),
                                                 juce::Colour (0xff2477c7),
                                                 filled.getBottomLeft(),
                                                 false));
        g.fillRoundedRectangle (filled, 3.0f);

        const auto thumb = juce::Rectangle<float> (sliderPos - 7.0f, centreY - 8.0f, 14.0f, 16.0f);
        g.setGradientFill (juce::ColourGradient (juce::Colour (0xffffffff),
                                                 thumb.getTopLeft(),
                                                 juce::Colour (0xffd9d9d9),
                                                 thumb.getBottomLeft(),
                                                 false));
        g.fillEllipse (thumb);
        g.setColour (slider.isMouseOverOrDragging() ? juce::Colour (0xff5c9dde) : juce::Colour (0xff9c9c9c));
        g.drawEllipse (thumb, 1.0f);
    }
};

class MainComponent final : public juce::AudioAppComponent,
                            private juce::Timer
{
public:
    MainComponent()
    {
        configureLook();
        brain.reset (seedCounter.fetch_add (1));
        sharedSnapshot = brain.makeSnapshot();

        addAndMakeVisible (neuralView);

        title.setText ("Neural", juce::dontSendNotification);
        title.setFont (juce::Font (juce::FontOptions (18.0f, juce::Font::bold)));
        title.setJustificationType (juce::Justification::centredLeft);
        title.setColour (juce::Label::textColourId, juce::Colour (0xff1f1f1f));
        addAndMakeVisible (title);

        for (auto* label : { &transportLabel, &stageLabel, &healthLabel, &lossLabel, &rewireLabel })
        {
            label->setFont (juce::Font (juce::FontOptions (12.5f)));
            label->setColour (juce::Label::textColourId, juce::Colour (0xff333333));
            label->setJustificationType (juce::Justification::centredLeft);
            addAndMakeVisible (*label);
        }

        transportLabel.setText ("Paused       Space plays", juce::dontSendNotification);

        configureSlider (decaySlider, decayLabel, "Decay", 0.0, 4.0, 1.0, 0.01);
        configureSlider (reconfigurationSlider, reconfigurationLabel, "Reconfiguration", 0.0, 1.0, 0.76, 0.01);
        configureSlider (stimulationSlider, stimulationLabel, "Stimulation", 0.0, 1.0, 0.56, 0.01);
        configureSlider (toneSlider, toneLabel, "Tone", 0.0, 1.0, 0.56, 0.01);
        configureSlider (levelSlider, levelLabel, "Level", 0.0, 0.9, 0.54, 0.01);

        decaySlider.onValueChange = [this] { decaySpeed.store (static_cast<float> (decaySlider.getValue())); };
        reconfigurationSlider.onValueChange = [this] { reconfiguration.store (static_cast<float> (reconfigurationSlider.getValue())); };
        stimulationSlider.onValueChange = [this] { stimulation.store (static_cast<float> (stimulationSlider.getValue())); };
        toneSlider.onValueChange = [this] { tone.store (static_cast<float> (toneSlider.getValue())); };
        levelSlider.onValueChange = [this] { level.store (static_cast<float> (levelSlider.getValue())); };

        playButton.setButtonText ("Play");
        playButton.setWantsKeyboardFocus (false);
        playButton.setMouseClickGrabsKeyboardFocus (false);
        playButton.setClickingTogglesState (true);
        playButton.onClick = [this]
        {
            setPlaying (playButton.getToggleState());
        };
        addAndMakeVisible (playButton);

        resetButton.setButtonText ("Reset");
        resetButton.setWantsKeyboardFocus (false);
        resetButton.setMouseClickGrabsKeyboardFocus (false);
        resetButton.onClick = [this]
        {
            seedCounter.fetch_add (9187u);
            resetRequested.store (true);
            grabKeyboardFocus();
        };
        addAndMakeVisible (resetButton);

        lesionButton.setButtonText ("Lesion");
        lesionButton.setWantsKeyboardFocus (false);
        lesionButton.setMouseClickGrabsKeyboardFocus (false);
        lesionButton.onClick = [this]
        {
            lesionRequests.fetch_add (1);
            grabKeyboardFocus();
        };
        addAndMakeVisible (lesionButton);

        holdButton.setButtonText ("Hold loss");
        holdButton.setWantsKeyboardFocus (false);
        holdButton.setMouseClickGrabsKeyboardFocus (false);
        holdButton.setClickingTogglesState (true);
        holdButton.onClick = [this]
        {
            holdLoss.store (holdButton.getToggleState());
            grabKeyboardFocus();
        };
        addAndMakeVisible (holdButton);

        neuralView.setSnapshot (sharedSnapshot);
        setWantsKeyboardFocus (true);
        setMouseClickGrabsKeyboardFocus (true);
        setSize (1120, 720);
        setAudioChannels (0, 2);
        startTimerHz (30);
    }

    ~MainComponent() override
    {
        shutdownAudio();
        setLookAndFeel (nullptr);
    }

    void prepareToPlay (int samplesPerBlockExpected, double newSampleRate) override
    {
        juce::ignoreUnused (samplesPerBlockExpected);
        sampleRate = newSampleRate > 0.0 ? newSampleRate : 44100.0;
        controlInterval = juce::jlimit (32, 192, static_cast<int> (sampleRate / 360.0));
        controlCountdown = 0;

        for (auto& voice : synthVoices)
            voice = {};

        const auto delaySamples = static_cast<int> (sampleRate * 0.42);
        delayL.assign ((size_t) std::max (1, delaySamples), 0.0f);
        delayR.assign ((size_t) std::max (1, delaySamples), 0.0f);
        delayIndex = 0;
    }

    void getNextAudioBlock (const juce::AudioSourceChannelInfo& bufferToFill) override
    {
        auto* buffer = bufferToFill.buffer;
        if (buffer == nullptr)
            return;

        buffer->clear (bufferToFill.startSample, bufferToFill.numSamples);

        if (buffer->getNumChannels() == 0)
            return;

        auto* left = buffer->getWritePointer (0, bufferToFill.startSample);
        auto* right = buffer->getNumChannels() > 1 ? buffer->getWritePointer (1, bufferToFill.startSample) : nullptr;

        for (int sample = 0; sample < bufferToFill.numSamples; ++sample)
        {
            if (resetRequested.exchange (false))
            {
                brain.reset (seedCounter.fetch_add (1));
                controlCountdown = 0;
                for (auto& voice : synthVoices)
                    voice = {};
            }

            if (! isPlaying.load())
            {
                left[sample] = 0.0f;
                if (right != nullptr)
                    right[sample] = 0.0f;

                continue;
            }

            if (controlCountdown <= 0)
            {
                NeuralBrain::Parameters parameters;
                parameters.decaySpeed = decaySpeed.load();
                parameters.reconfiguration = reconfiguration.load();
                parameters.stimulation = stimulation.load();
                parameters.tone = tone.load();
                parameters.holdLoss = holdLoss.load();
                parameters.lesionBursts = lesionRequests.exchange (0);

                brain.step (static_cast<float> (controlInterval / sampleRate), parameters);
                publishSnapshotIfNeeded();
                controlCountdown = controlInterval;
            }

            --controlCountdown;

            float mixL = 0.0f;
            float mixR = 0.0f;
            const auto brainLoss = brain.getLoss();
            const auto flash = brain.getReconfigurationFlash();
            const auto shock = brain.getDeathShock();
            const auto epoch = brain.getEpochShock();
            const auto degeneration = brain.getDegenerationPhase();
            const auto lossEpoch = brain.getLossEpoch();

            for (int voice = 0; voice < kVoices; ++voice)
            {
                auto target = brain.getVoice (voice);
                auto& synth = synthVoices[(size_t) voice];
                target.frequency *= 1.0f + std::sin (degeneration * kTwoPi * (1.0f + static_cast<float> (voice) * 0.37f)) * brainLoss * 0.035f;

                const auto freqAlpha = 1.0f - std::exp (-1.0f / static_cast<float> (sampleRate * (0.045f / (1.0f + shock * 9.0f + epoch * 18.0f + brainLoss * 16.0f))));
                const auto ampAlpha = 1.0f - std::exp (-1.0f / static_cast<float> (sampleRate * (0.028f / (1.0f + shock * 6.0f + epoch * 14.0f + brainLoss * 10.0f))));
                synth.frequency += (target.frequency - synth.frequency) * freqAlpha;
                synth.amplitude += (target.amplitude - synth.amplitude) * ampAlpha;
                synth.pan += (target.pan - synth.pan) * 0.0009f;
                synth.brightness += (target.brightness - synth.brightness) * 0.0008f;

                synth.modPhase += kTwoPi * (0.24f + static_cast<float> (voice) * 0.071f + target.roughness * 7.5f + shock * 5.0f + epoch * 14.0f + brainLoss * 4.0f) / static_cast<float> (sampleRate);
                if (synth.modPhase > kTwoPi)
                    synth.modPhase -= kTwoPi;

                const auto fm = std::sin (synth.modPhase) * target.fm * synth.frequency * (0.018f + shock * 0.08f + epoch * 0.18f + brainLoss * 0.11f);
                synth.phase += kTwoPi * std::max (4.0f, synth.frequency + fm) / static_cast<float> (sampleRate);
                while (synth.phase > kTwoPi)
                    synth.phase -= kTwoPi;

                const auto sine = std::sin (synth.phase);
                const auto overtone = std::sin (synth.phase * 2.0f + synth.modPhase * 0.7f);
                const auto fractured = std::sin (synth.phase * (3.0f + target.roughness * 8.0f + shock * 5.0f + epoch * 12.0f + static_cast<float> (lossEpoch % 9)));
                const auto raw = sine + overtone * (0.14f + 0.62f * synth.brightness) + fractured * target.roughness * (0.12f + shock * 0.28f + epoch * 0.75f + brainLoss * 0.22f);
                const auto toneShaped = std::tanh (raw * (1.05f + synth.brightness * 1.4f));
                const auto panAngle = (synth.pan * 0.5f + 0.5f) * kPi * 0.5f;
                const auto voiceSample = toneShaped * synth.amplitude;

                mixL += std::cos (panAngle) * voiceSample;
                mixR += std::sin (panAngle) * voiceSample;
            }

            if (audioRandom.nextFloat() < 0.00016f + brainLoss * brainLoss * 0.007f + flash * 0.0025f + shock * 0.004f + epoch * 0.012f)
                crackle = audioRandom.nextFloat() * 2.0f - 1.0f;

            if (audioRandom.nextFloat() < brainLoss * 0.0007f + epoch * 0.0025f)
            {
                mixL *= audioRandom.nextFloat() * (0.25f + 0.5f * (1.0f - brainLoss));
                mixR *= audioRandom.nextFloat() * (0.25f + 0.5f * (1.0f - brainLoss));
            }

            crackle *= 0.972f - shock * 0.018f - epoch * 0.036f;
            const auto noise = (audioRandom.nextFloat() * 2.0f - 1.0f) * (0.002f + brainLoss * 0.038f + flash * 0.018f + shock * 0.035f + epoch * 0.11f);
            mixL += crackle * (0.035f + shock * 0.07f + epoch * 0.21f) + noise;
            mixR += crackle * (-0.027f - shock * 0.06f - epoch * 0.17f) - noise * (0.7f + epoch * 1.4f + brainLoss * 0.8f);

            processDelay (mixL, mixR, brainLoss, shock, epoch, degeneration);

            const auto outputLevel = level.load();
            const auto softClip = [] (float value) { return std::tanh (value * 1.35f) * 0.74f; };
            left[sample] = softClip (mixL * outputLevel);

            if (right != nullptr)
                right[sample] = softClip (mixR * outputLevel);
        }
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        if (key.getKeyCode() == juce::KeyPress::spaceKey)
        {
            setPlaying (! isPlaying.load());
            return true;
        }

        return false;
    }

    void releaseResources() override
    {
        delayL.clear();
        delayR.clear();
    }

    void resized() override
    {
        auto bounds = getLocalBounds().reduced (20, 18);
        auto header = bounds.removeFromTop (32);
        title.setBounds (header.removeFromLeft (280).removeFromTop (24));

        auto side = bounds.removeFromRight (300).reduced (12, 14);
        bounds.removeFromRight (14);
        neuralView.setBounds (bounds);

        side.removeFromTop (28);
        auto stats = side.removeFromTop (130);
        transportLabel.setBounds (stats.removeFromTop (24));
        stageLabel.setBounds (stats.removeFromTop (23));
        healthLabel.setBounds (stats.removeFromTop (23));
        lossLabel.setBounds (stats.removeFromTop (23));
        rewireLabel.setBounds (stats.removeFromTop (23));

        side.removeFromTop (34);
        layoutSlider (decaySlider, decayLabel, side);
        layoutSlider (reconfigurationSlider, reconfigurationLabel, side);
        layoutSlider (stimulationSlider, stimulationLabel, side);
        layoutSlider (toneSlider, toneLabel, side);
        layoutSlider (levelSlider, levelLabel, side);

        side.removeFromTop (24);
        auto firstButtonRow = side.removeFromTop (34);
        playButton.setBounds (firstButtonRow.removeFromLeft (92));

        side.removeFromTop (8);
        auto buttons = side.removeFromTop (34);
        const auto buttonWidth = (buttons.getWidth() - 18) / 3;
        resetButton.setBounds (buttons.removeFromLeft (buttonWidth));
        buttons.removeFromLeft (9);
        lesionButton.setBounds (buttons.removeFromLeft (buttonWidth));
        buttons.removeFromLeft (9);
        holdButton.setBounds (buttons.removeFromLeft (buttonWidth));
    }

    void paint (juce::Graphics& g) override
    {
        g.setGradientFill (juce::ColourGradient (juce::Colour (0xffeeeeee),
                                                 0.0f,
                                                 0.0f,
                                                 juce::Colour (0xffcfcfcf),
                                                 0.0f,
                                                 static_cast<float> (getHeight()),
                                                 false));
        g.fillAll();

        g.setColour (juce::Colour (0xffffffff).withAlpha (0.65f));
        g.drawHorizontalLine (1, 0.0f, static_cast<float> (getWidth()));

        auto bounds = getLocalBounds().reduced (20, 18);
        bounds.removeFromTop (32);
        auto side = bounds.removeFromRight (300);
        bounds.removeFromRight (14);

        auto fieldPanel = bounds.toFloat().expanded (8.0f, 8.0f);
        g.setColour (juce::Colour (0xffededed));
        g.fillRoundedRectangle (fieldPanel, 5.0f);
        g.setColour (juce::Colour (0xffa7a7a7));
        g.drawRoundedRectangle (fieldPanel, 5.0f, 1.0f);

        auto panel = side.toFloat();
        g.setGradientFill (juce::ColourGradient (juce::Colour (0xfff4f4f4),
                                                 panel.getTopLeft(),
                                                 juce::Colour (0xffdfdfdf),
                                                 panel.getBottomLeft(),
                                                 false));
        g.fillRoundedRectangle (panel, 5.0f);
        g.setColour (juce::Colour (0xffa7a7a7));
        g.drawRoundedRectangle (panel, 5.0f, 1.0f);

        auto inner = side.reduced (12, 14);
        auto titleArea = inner.removeFromTop (20);
        g.setFont (juce::Font (juce::FontOptions (11.5f, juce::Font::bold)));
        g.setColour (juce::Colour (0xff666666));
        g.drawText ("STATUS", titleArea, juce::Justification::centredLeft);
        inner.removeFromTop (148);
        auto controlsTitle = inner.removeFromTop (20);
        g.drawText ("CONTROLS", controlsTitle, juce::Justification::centredLeft);

        g.setColour (juce::Colour (0xffc4c4c4));
        g.drawHorizontalLine (side.getY() + 34, static_cast<float> (side.getX() + 12), static_cast<float> (side.getRight() - 12));
        g.drawHorizontalLine (side.getY() + 200, static_cast<float> (side.getX() + 12), static_cast<float> (side.getRight() - 12));

        g.setColour (juce::Colour (0xffa0a0a0));
        g.drawHorizontalLine (42, 18.0f, static_cast<float> (getWidth() - 18));
    }

private:
    struct SynthVoice
    {
        float phase = 0.0f;
        float modPhase = 0.0f;
        float frequency = 110.0f;
        float amplitude = 0.0f;
        float pan = 0.0f;
        float brightness = 0.5f;
    };

    void configureLook()
    {
        lookAndFeel.setColour (juce::Slider::thumbColourId, juce::Colour (0xfff7f7f7));
        lookAndFeel.setColour (juce::Slider::trackColourId, juce::Colour (0xff2f80d1));
        lookAndFeel.setColour (juce::Slider::backgroundColourId, juce::Colour (0xffb8b8b8));
        lookAndFeel.setColour (juce::TextButton::buttonColourId, juce::Colour (0xffe8e8e8));
        lookAndFeel.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xff3b8eea));
        lookAndFeel.setColour (juce::TextButton::textColourOffId, juce::Colour (0xff222222));
        lookAndFeel.setColour (juce::TextButton::textColourOnId, juce::Colour (0xffffffff));
        lookAndFeel.setColour (juce::Label::textColourId, juce::Colour (0xff333333));
        setLookAndFeel (&lookAndFeel);
    }

    void configureSlider (juce::Slider& slider,
                          juce::Label& label,
                          const juce::String& name,
                          double min,
                          double max,
                          double initial,
                          double interval)
    {
        label.setText (name, juce::dontSendNotification);
        label.setFont (juce::Font (juce::FontOptions (11.5f, juce::Font::bold)));
        label.setJustificationType (juce::Justification::centredLeft);
        label.setColour (juce::Label::textColourId, juce::Colour (0xff333333));
        addAndMakeVisible (label);

        slider.setRange (min, max, interval);
        slider.setValue (initial, juce::dontSendNotification);
        slider.setSliderStyle (juce::Slider::LinearHorizontal);
        slider.setWantsKeyboardFocus (false);
        slider.setMouseClickGrabsKeyboardFocus (false);
        slider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 58, 20);
        slider.setColour (juce::Slider::textBoxTextColourId, juce::Colour (0xff1f1f1f));
        slider.setColour (juce::Slider::textBoxBackgroundColourId, juce::Colour (0xffffffff));
        slider.setColour (juce::Slider::textBoxOutlineColourId, juce::Colour (0xffb4b4b4));
        slider.setDoubleClickReturnValue (true, initial);
        addAndMakeVisible (slider);
    }

    void layoutSlider (juce::Slider& slider, juce::Label& label, juce::Rectangle<int>& area)
    {
        auto row = area.removeFromTop (50);
        label.setBounds (row.removeFromTop (16));
        slider.setBounds (row.removeFromTop (28));
        area.removeFromTop (8);
    }

    void processDelay (float& left, float& right, float loss, float shock, float epoch, float degeneration)
    {
        if (delayL.empty() || delayR.empty())
            return;

        const auto delayedL = delayL[(size_t) delayIndex];
        const auto delayedR = delayR[(size_t) delayIndex];
        const auto epochWave = std::abs (std::sin (degeneration * kTwoPi * 3.0f + loss * 17.0f));
        const auto feedback = std::clamp (0.08f + epochWave * (0.42f - loss * 0.16f) + shock * 0.06f + epoch * 0.18f,
                                          0.02f,
                                          0.82f);
        const auto wet = std::clamp (0.035f + std::abs (std::sin (degeneration * kTwoPi * 5.0f + loss * 23.0f)) * 0.34f + epoch * 0.22f - loss * 0.08f,
                                     0.015f,
                                     0.58f);

        delayL[(size_t) delayIndex] = std::tanh (left + delayedR * feedback);
        delayR[(size_t) delayIndex] = std::tanh (right + delayedL * feedback);

        left += delayedL * wet;
        right += delayedR * wet;

        delayIndex = (delayIndex + 1) % static_cast<int> (delayL.size());
    }

    void publishSnapshotIfNeeded()
    {
        if (++snapshotStride < 9)
            return;

        snapshotStride = 0;
        if (snapshotMutex.try_lock())
        {
            sharedSnapshot = brain.makeSnapshot();
            snapshotMutex.unlock();
        }
    }

    void setPlaying (bool shouldPlay)
    {
        isPlaying.store (shouldPlay);
        playButton.setToggleState (shouldPlay, juce::dontSendNotification);
        playButton.setButtonText (shouldPlay ? "Pause" : "Play");
        transportLabel.setText (shouldPlay ? "Playing      Space pauses" : "Paused       Space plays", juce::dontSendNotification);
        grabKeyboardFocus();
    }

    void timerCallback() override
    {
        NeuralSnapshot snapshot;
        {
            const std::lock_guard<std::mutex> lock (snapshotMutex);
            snapshot = sharedSnapshot;
        }

        neuralView.setSnapshot (snapshot);
        playButton.setToggleState (isPlaying.load(), juce::dontSendNotification);
        playButton.setButtonText (isPlaying.load() ? "Pause" : "Play");
        transportLabel.setText (isPlaying.load() ? "Playing      Space pauses" : "Paused       Space plays", juce::dontSendNotification);
        stageLabel.setText ("Stage       " + stageName (snapshot.stage), juce::dontSendNotification);
        healthLabel.setText ("Live        " + juce::String (snapshot.liveCount) + " / " + juce::String (kNeurons), juce::dontSendNotification);
        lossLabel.setText ("Loss        " + percentText (snapshot.loss) + "    T+" + juce::String (snapshot.ageSeconds, 1), juce::dontSendNotification);
        rewireLabel.setText ("Death       " + juce::String (snapshot.deathCount) + "    Rewire " + juce::String (snapshot.rewireCount), juce::dontSendNotification);
    }

    NeuralBrain brain;
    NeuralView neuralView;
    LegacyMacLookAndFeel lookAndFeel;
    juce::Random audioRandom;
    std::array<SynthVoice, kVoices> synthVoices {};
    std::vector<float> delayL;
    std::vector<float> delayR;

    juce::Label title;
    juce::Label transportLabel;
    juce::Label stageLabel;
    juce::Label healthLabel;
    juce::Label lossLabel;
    juce::Label rewireLabel;
    juce::Label decayLabel;
    juce::Label reconfigurationLabel;
    juce::Label stimulationLabel;
    juce::Label toneLabel;
    juce::Label levelLabel;
    juce::Slider decaySlider;
    juce::Slider reconfigurationSlider;
    juce::Slider stimulationSlider;
    juce::Slider toneSlider;
    juce::Slider levelSlider;
    juce::TextButton playButton;
    juce::TextButton resetButton;
    juce::TextButton lesionButton;
    juce::TextButton holdButton;

    std::mutex snapshotMutex;
    NeuralSnapshot sharedSnapshot;
    std::atomic<float> decaySpeed { 1.0f };
    std::atomic<float> reconfiguration { 0.76f };
    std::atomic<float> stimulation { 0.56f };
    std::atomic<float> tone { 0.56f };
    std::atomic<float> level { 0.54f };
    std::atomic<bool> isPlaying { false };
    std::atomic<bool> holdLoss { false };
    std::atomic<bool> resetRequested { false };
    std::atomic<int> lesionRequests { 0 };
    std::atomic<uint32_t> seedCounter { 0x9e3779b9u };

    double sampleRate = 44100.0;
    int controlInterval = 128;
    int controlCountdown = 0;
    int snapshotStride = 0;
    int delayIndex = 0;
    float crackle = 0.0f;
};

class MainWindow final : public juce::DocumentWindow
{
public:
    explicit MainWindow (juce::String name)
        : DocumentWindow (std::move (name),
                          juce::Colour (0xff0b0d0a),
                          DocumentWindow::allButtons)
    {
        setUsingNativeTitleBar (true);
        setContentOwned (new MainComponent(), true);
        centreWithSize (getWidth(), getHeight());
        setResizable (true, true);
        setVisible (true);

        if (auto* content = getContentComponent())
            content->grabKeyboardFocus();
    }

    void closeButtonPressed() override
    {
        juce::JUCEApplication::getInstance()->systemRequestedQuit();
    }
};

class NeuralApplication final : public juce::JUCEApplication
{
public:
    const juce::String getApplicationName() override       { return "Neural"; }
    const juce::String getApplicationVersion() override    { return "0.1.0"; }
    bool moreThanOneInstanceAllowed() override             { return true; }

    void initialise (const juce::String&) override
    {
        mainWindow = std::make_unique<MainWindow> (getApplicationName());
    }

    void shutdown() override
    {
        mainWindow = nullptr;
    }

    void systemRequestedQuit() override
    {
        quit();
    }

    void anotherInstanceStarted (const juce::String&) override {}

private:
    std::unique_ptr<MainWindow> mainWindow;
};

START_JUCE_APPLICATION (NeuralApplication)
