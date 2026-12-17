// ============================================================================
//  SHIMMER REVERB - celestial shimmer reverb (VST3), single-file JUCE plugin
//  FDN reverb + pitch-shifted feedback loop (octave / fifth), freeze, motion.
// ============================================================================
#include <juce_audio_utils/juce_audio_utils.h>
#include <array>
#include <vector>
#include <cmath>
#include <atomic>
#include <functional>

using namespace juce;

//==============================================================================
//  DSP building blocks
//==============================================================================
namespace sh
{
struct Delay
{
    std::vector<float> buf;
    int w = 0;

    void init (int size) { buf.assign ((size_t) jmax (size, 16), 0.0f); w = 0; }
    void clear() { std::fill (buf.begin(), buf.end(), 0.0f); w = 0; }

    inline void write (float x) noexcept
    {
        buf[(size_t) w] = x;
        if (++w >= (int) buf.size()) w = 0;
    }

    // d = number of samples ago (>= 1), linear interpolation
    inline float read (float d) const noexcept
    {
        const int n = (int) buf.size();
        d = jlimit (1.0f, (float) (n - 3), d);
        const int di = (int) d;
        const float fr = d - (float) di;
        int i0 = w - di;  if (i0 < 0) i0 += n;
        int i1 = i0 - 1;  if (i1 < 0) i1 += n;
        return buf[(size_t) i0] * (1.0f - fr) + buf[(size_t) i1] * fr;
    }
};

struct Allpass
{
    std::vector<float> buf;
    int idx = 0;
    float g = 0.6f;

    void init (int n) { buf.assign ((size_t) jmax (n, 2), 0.0f); idx = 0; }
    void clear() { std::fill (buf.begin(), buf.end(), 0.0f); idx = 0; }

    inline float process (float x) noexcept
    {
        const float d = buf[(size_t) idx];
        const float v = x - g * d;
        buf[(size_t) idx] = v;
        if (++idx >= (int) buf.size()) idx = 0;
        return d + g * v;
    }
};

// Granular two-tap pitch shifter (crossfaded Hann windows)
struct PitchShifter
{
    Delay line;
    float grain = 2048.0f;
    float phase = 0.0f;

    void init (int grainSamples, float startPhase)
    {
        grain = (float) grainSamples;
        line.init (grainSamples + 16);
        phase = startPhase;
    }
    void clear() { line.clear(); }

    inline float process (float x, float ratio) noexcept
    {
        line.write (x);
        phase += (1.0f - ratio) / grain;
        phase -= std::floor (phase);
        float p2 = phase + 0.5f;
        p2 -= std::floor (p2);
        const float w1 = 0.5f - 0.5f * std::cos (MathConstants<float>::twoPi * phase);
        const float w2 = 0.5f - 0.5f * std::cos (MathConstants<float>::twoPi * p2);
        return line.read (2.0f + phase * grain) * w1 + line.read (2.0f + p2 * grain) * w2;
    }
};

static inline void hadamard8 (float* x) noexcept
{
    for (int h = 1; h < 8; h <<= 1)
        for (int i = 0; i < 8; i += (h << 1))
            for (int j = i; j < i + h; ++j)
            {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
}
} // namespace sh

//==============================================================================
//  Parameters
//==============================================================================
static AudioProcessorValueTreeState::ParameterLayout createLayout()
{
    AudioProcessorValueTreeState::ParameterLayout layout;
    using NR    = NormalisableRange<float>;
    using Fmt   = std::function<String (float, int)>;
    using Parse = std::function<float (const String&)>;

    auto addF = [&layout] (const char* id, const char* name, NR range, float def, Fmt fmt, Parse parse = nullptr)
    {
        auto attrs = AudioParameterFloatAttributes().withStringFromValueFunction (fmt);
        if (parse) attrs = attrs.withValueFromStringFunction (parse);
        layout.add (std::make_unique<AudioParameterFloat> (ParameterID { id, 1 }, name, range, def, attrs));
    };

    Fmt pct = [] (float v, int) { return String (roundToInt (v * 100.0f)) + " %"; };
    Fmt sec = [] (float v, int) { return String (v, 1) + " s"; };
    Fmt ms  = [] (float v, int) { return String (roundToInt (v)) + " ms"; };
    Fmt hz  = [] (float v, int) { return v >= 1000.0f ? String (v / 1000.0f, 1) + " kHz" : String (roundToInt (v)) + " Hz"; };
    Parse hzParse = [] (const String& t) { const float v = t.getFloatValue(); return t.containsIgnoreCase ("k") ? v * 1000.0f : v; };

    addF ("decay",     "Decay",         NR (0.5f, 30.0f, 0.01f, 0.45f), 6.0f,    sec);
    addF ("size",      "Size",          NR (0.5f, 2.0f, 0.001f),        1.0f,    pct);
    addF ("predelay",  "Pre-Delay",     NR (0.0f, 250.0f, 0.1f, 0.6f),  20.0f,   ms);
    addF ("damp",      "Damp",          NR (1000.0f, 20000.0f, 1.0f, 0.4f), 7000.0f, hz, hzParse);
    addF ("diffusion", "Diffusion",     NR (0.0f, 1.0f, 0.001f),        0.7f,    pct);
    addF ("shimmer",   "Shimmer",       NR (0.0f, 1.0f, 0.001f),        0.5f,    pct);
    addF ("shimtone",  "Shimmer Tone",  NR (1000.0f, 16000.0f, 1.0f, 0.4f), 6000.0f, hz, hzParse);
    addF ("mod",       "Motion",        NR (0.0f, 1.0f, 0.001f),        0.35f,   pct);
    addF ("width",     "Width",         NR (0.0f, 1.5f, 0.001f),        1.0f,    pct);
    addF ("mix",       "Mix",           NR (0.0f, 1.0f, 0.001f),        0.4f,    pct);

    layout.add (std::make_unique<AudioParameterChoice> (ParameterID { "interval", 1 }, "Interval",
                                                        StringArray { "Octave", "Fifth", "Oct + 5th", "2 Oct" }, 2));
    layout.add (std::make_unique<AudioParameterBool> (ParameterID { "freeze", 1 }, "Freeze", false));
    return layout;
}

//==============================================================================
//  Processor
//==============================================================================
class ShimmerProcessor : public AudioProcessor
{
public:
    ShimmerProcessor()
        : AudioProcessor (BusesProperties().withInput  ("Input",  AudioChannelSet::stereo(), true)
                                           .withOutput ("Output", AudioChannelSet::stereo(), true)),
          apvts (*this, nullptr, "STATE", createLayout())
    {
        pMix = apvts.getRawParameterValue ("mix");
        pDecay = apvts.getRawParameterValue ("decay");
        pSize = apvts.getRawParameterValue ("size");
        pPre = apvts.getRawParameterValue ("predelay");
        pDamp = apvts.getRawParameterValue ("damp");
        pDiff = apvts.getRawParameterValue ("diffusion");
        pShim = apvts.getRawParameterValue ("shimmer");
        pShimTone = apvts.getRawParameterValue ("shimtone");
        pMod = apvts.getRawParameterValue ("mod");
        pWidth = apvts.getRawParameterValue ("width");
        pInterval = apvts.getRawParameterValue ("interval");
        pFreeze = apvts.getRawParameterValue ("freeze");
    }

    //--------------------------------------------------------------------------
    void prepareToPlay (double sampleRate, int) override
    {
        sr = sampleRate;
        lenScale = (float) (sr / 44100.0);

        for (int i = 0; i < N; ++i)
            lines[i].init ((int) (baseLen[i] * lenScale * 2.0f + 16.0f * lenScale + 64.0f));

        preDelay.init ((int) (0.26 * sr) + 8);

        const int apLen[4] = { 142, 107, 379, 277 };
        for (int i = 0; i < 4; ++i)
            diff[i].init ((int) (apLen[i] * lenScale));

        const int grain = (int) (0.06 * sr);
        for (int c = 0; c < 2; ++c)
            for (int v = 0; v < 2; ++v)
                ps[c][v].init (grain, 0.25f * (float) (c * 2 + v));

        clearState();
        prepared = true;
    }

    void releaseResources() override {}

    void clearState()
    {
        for (auto& l : lines) l.clear();
        preDelay.clear();
        for (auto& a : diff) a.clear();
        for (auto& c : ps) for (auto& p : c) p.clear();
        for (int i = 0; i < N; ++i) { damp[i] = 0.0f; gSm[i] = 0.9f; lfoPh[i] = (float) i / (float) N; }
        shimLP = shimLP2 = hpState = 0.0f;
        lastL = lastR = 0.0f;
        fz = 0.0f;
    }

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        return l.getMainOutputChannelSet() == AudioChannelSet::stereo()
            && l.getMainInputChannelSet()  == AudioChannelSet::stereo();
    }

    //--------------------------------------------------------------------------
    void processBlock (AudioBuffer<float>& buffer, MidiBuffer&) override
    {
        ScopedNoDenormals noDenormals;
        const int numCh = buffer.getNumChannels();
        const int ns = buffer.getNumSamples();
        if (numCh < 1 || ! prepared) return;

        float* L = buffer.getWritePointer (0);
        float* R = numCh > 1 ? buffer.getWritePointer (1) : nullptr;

        const float mixT   = pMix->load();
        const float decay  = jmax (0.2f, pDecay->load());
        const float size   = pSize->load();
        const float preMs  = pPre->load();
        const float dampHz = pDamp->load();
        const float diffAm = pDiff->load();
        const float shimAm = pShim->load();
        const float shimHz = pShimTone->load();
        const float modAm  = pMod->load();
        const float width  = pWidth->load();
        const int   mode   = roundToInt (pInterval->load());
        const float fzT    = pFreeze->load() > 0.5f ? 1.0f : 0.0f;

        const float fs = (float) sr;
        const float twoPi = MathConstants<float>::twoPi;
        const float aDamp = 1.0f - std::exp (-twoPi * dampHz / fs);
        const float aShim = 1.0f - std::exp (-twoPi * shimHz / fs);
        const float aHP   = 1.0f - std::exp (-twoPi * 140.0f / fs);
        for (auto& a : diff) a.g = 0.75f * diffAm;

        const float modDepth = modAm * 16.0f * lenScale;
        const float dryT = std::cos (mixT * MathConstants<float>::halfPi);
        const float wetT = std::sin (mixT * MathConstants<float>::halfPi);
        const float preT = preMs * 0.001f * fs;

        float gT[N], lfoInc[N];
        for (int i = 0; i < N; ++i)
        {
            const float lenSec = baseLen[i] * size / 44100.0f;
            gT[i] = std::pow (10.0f, -3.0f * lenSec / decay);
            lfoInc[i] = (0.17f + 0.071f * (float) i) / fs;
        }

        float r1 = 2.0f, r2 = 2.0f, g1 = 1.0f, g2 = 0.0f;
        switch (mode)
        {
            case 1: r1 = 1.4983071f; break;
            case 2: r1 = 2.0f; g1 = 0.7f; r2 = 1.4983071f; g2 = 0.55f; break;
            case 3: r1 = 4.0f; g1 = 0.75f; r2 = 2.0f; g2 = 0.6f; break;
            default: break;
        }

        float peak = 0.0f;

        for (int n = 0; n < ns; ++n)
        {
            const float inL = L[n];
            const float inR = R != nullptr ? R[n] : inL;

            fz      += 0.0006f  * (fzT - fz);
            sizeCur += 0.00015f * (size - sizeCur);
            preCur  += 0.0008f  * (preT - preCur);
            dryCur  += 0.01f    * (dryT - dryCur);
            wetCur  += 0.01f    * (wetT - wetCur);

            // ---- shimmer feedback: pitch shift previous tank output
            const float sL = g1 * ps[0][0].process (lastL, r1) + g2 * ps[0][1].process (lastL, r2);
            const float sR = g1 * ps[1][0].process (lastR, r1) + g2 * ps[1][1].process (lastR, r2);
            float s = 0.5f * (sL + sR);
            shimLP  += aShim * (s - shimLP);
            shimLP2 += aShim * (shimLP - shimLP2);
            hpState += aHP * (shimLP2 - hpState);
            s = std::tanh (shimLP2 - hpState);
            const float inj = s * shimAm * 0.6f * (1.0f - fz);

            // ---- input, pre-delay, diffusion
            preDelay.write (0.5f * (inL + inR));
            float x = preDelay.read (1.0f + preCur) * (1.0f - fz) + inj;
            for (auto& a : diff) x = a.process (x);

            // ---- FDN
            float d[N];
            float oL = 0.0f, oR = 0.0f;
            const float aD = aDamp + (1.0f - aDamp) * fz;

            for (int i = 0; i < N; ++i)
            {
                float dl = baseLen[i] * lenScale * sizeCur;
                dl += modDepth * std::sin (twoPi * lfoPh[i]);
                lfoPh[i] += lfoInc[i];
                if (lfoPh[i] >= 1.0f) lfoPh[i] -= 1.0f;

                const float v = lines[i].read (dl);
                damp[i] += aD * (v - damp[i]);
                gSm[i] += 0.002f * (gT[i] - gSm[i]);
                const float ge = gSm[i] + (1.0f - gSm[i]) * fz;

                d[i] = damp[i] * ge;
                oL += sgnL[i] * damp[i];
                oR += sgnR[i] * damp[i];
            }

            sh::hadamard8 (d);
            for (int i = 0; i < N; ++i)
                lines[i].write (x * 0.25f * sgnIn[i] + d[i] * 0.35355339f);

            // ---- stereo width
            oL *= 0.35f;  oR *= 0.35f;
            const float m = 0.5f * (oL + oR);
            const float sd = 0.5f * (oL - oR) * width;
            const float wl = m + sd, wr = m - sd;
            lastL = wl;  lastR = wr;

            const float outL = inL * dryCur + std::tanh (wl) * wetCur;
            const float outR = inR * dryCur + std::tanh (wr) * wetCur;
            L[n] = outL;
            if (R != nullptr) R[n] = outR;

            peak = jmax (peak, std::abs (wl), std::abs (wr));
        }

        if (! std::isfinite (lastL) || ! std::isfinite (lastR) || std::abs (lastL) > 100.0f)
        {
            clearState();
            buffer.clear();
        }

        level.store (jmax (jmin (peak * 2.5f, 1.5f), level.load() * 0.85f));
    }

    //--------------------------------------------------------------------------
    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const String getName() const override { return "Shimmer Reverb"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 30.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}

    void getStateInformation (MemoryBlock& dest) override
    {
        if (auto xml = apvts.copyState().createXml())
            copyXmlToBinary (*xml, dest);
    }
    void setStateInformation (const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary (data, size))
            if (xml->hasTagName (apvts.state.getType()))
                apvts.replaceState (ValueTree::fromXml (*xml));
    }

    AudioProcessorValueTreeState apvts;
    std::atomic<float> level { 0.0f };

private:
    static constexpr int N = 8;
    static constexpr float baseLen[N] = { 1481, 1693, 1907, 2129, 2347, 2593, 2837, 3109 };
    static constexpr float sgnL[N]  = { 1, -1, 1, -1, 1, -1, 1, -1 };
    static constexpr float sgnR[N]  = { 1, 1, -1, -1, 1, 1, -1, -1 };
    static constexpr float sgnIn[N] = { 1, 1, -1, 1, -1, -1, 1, -1 };

    std::atomic<float> *pMix {}, *pDecay {}, *pSize {}, *pPre {}, *pDamp {}, *pDiff {},
                       *pShim {}, *pShimTone {}, *pMod {}, *pWidth {}, *pInterval {}, *pFreeze {};

    double sr = 44100.0;
    float lenScale = 1.0f;
    bool prepared = false;

    sh::Delay lines[N];
    sh::Delay preDelay;
    sh::Allpass diff[4];
    sh::PitchShifter ps[2][2];

    float damp[N] {}, gSm[N] {}, lfoPh[N] {};
    float shimLP = 0, shimLP2 = 0, hpState = 0, lastL = 0, lastR = 0;
    float fz = 0, sizeCur = 1.0f, preCur = 0, dryCur = 1.0f, wetCur = 0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ShimmerProcessor)
};

//==============================================================================
//  Look & feel
//==============================================================================
class ShimmerLNF : public LookAndFeel_V4
{
public:
    void drawRotarySlider (Graphics& g, int x, int y, int width, int height, float pos,
                           float startAngle, float endAngle, Slider& s) override
    {
        auto b = Rectangle<float> ((float) x, (float) y, (float) width, (float) height).reduced (4.0f);
        const float radius = jmin (b.getWidth(), b.getHeight()) * 0.5f;
        const auto c = b.getCentre();
        const float angle = startAngle + pos * (endAngle - startAngle);
        const float arcR = radius - 4.0f;
        const Colour c1 = s.findColour (Slider::rotarySliderFillColourId);
        const Colour c2 = s.findColour (Slider::rotarySliderOutlineColourId);

        Path track;
        track.addCentredArc (c.x, c.y, arcR, arcR, 0.0f, startAngle, endAngle, true);
        g.setColour (Colour (0x26ffffff));
        g.strokePath (track, PathStrokeType (4.0f, PathStrokeType::curved, PathStrokeType::rounded));

        if (pos > 0.002f)
        {
            Path v;
            v.addCentredArc (c.x, c.y, arcR, arcR, 0.0f, startAngle, angle, true);
            g.setColour (c1.withAlpha (0.14f));
            g.strokePath (v, PathStrokeType (12.0f, PathStrokeType::curved, PathStrokeType::rounded));
            g.setColour (c2.withAlpha (0.22f));
            g.strokePath (v, PathStrokeType (8.0f, PathStrokeType::curved, PathStrokeType::rounded));
            g.setGradientFill (ColourGradient (c1, c.x - arcR, c.y, c2, c.x + arcR, c.y, false));
            g.strokePath (v, PathStrokeType (4.0f, PathStrokeType::curved, PathStrokeType::rounded));
        }

        const float kr = arcR - 9.0f;
        g.setColour (Colours::black.withAlpha (0.35f));
        g.fillEllipse (c.x - kr, c.y - kr + 3.0f, kr * 2.0f, kr * 2.0f);
        g.setGradientFill (ColourGradient (Colour (0xff4a4f86), c.x, c.y - kr, Colour (0xff12142b), c.x, c.y + kr, false));
        g.fillEllipse (c.x - kr, c.y - kr, kr * 2.0f, kr * 2.0f);
        g.setColour (Colour (0x40ffffff));
        g.drawEllipse (c.x - kr, c.y - kr, kr * 2.0f, kr * 2.0f, 1.0f);

        Path p;
        p.addRoundedRectangle (-1.8f, -kr + 4.0f, 3.6f, kr * 0.42f, 1.8f);
        g.setColour (Colours::white);
        g.fillPath (p, AffineTransform::rotation (angle).translated (c.x, c.y));
    }

    void drawToggleButton (Graphics& g, ToggleButton& btn, bool, bool) override
    {
        auto b = btn.getLocalBounds().toFloat().reduced (4.0f);
        const bool on = btn.getToggleState();
        const Colour ice (0xff8be9ff);

        if (on)
        {
            g.setColour (ice.withAlpha (0.22f));
            g.fillRoundedRectangle (b.expanded (3.0f), b.getHeight() * 0.5f + 3.0f);
            g.setGradientFill (ColourGradient (ice, b.getX(), b.getY(), Colour (0xff7a8bff), b.getRight(), b.getBottom(), false));
        }
        else
            g.setColour (Colour (0x1affffff));

        g.fillRoundedRectangle (b, b.getHeight() * 0.5f);
        g.setColour (on ? Colours::white.withAlpha (0.6f) : Colour (0x33ffffff));
        g.drawRoundedRectangle (b.reduced (0.5f), b.getHeight() * 0.5f, 1.0f);

        // snowflake icon
        const auto ic = Point<float> (b.getX() + b.getHeight() * 0.65f, b.getCentreY());
        g.setColour (on ? Colour (0xff10132b) : Colour (0xffb8c0ff));
        for (int k = 0; k < 3; ++k)
        {
            const float a = (float) k * MathConstants<float>::pi / 3.0f;
            const float dx = std::cos (a) * 7.0f, dy = std::sin (a) * 7.0f;
            g.drawLine (ic.x - dx, ic.y - dy, ic.x + dx, ic.y + dy, 1.6f);
        }

        Font f (FontOptions (14.0f, Font::bold));
        f.setExtraKerningFactor (0.12f);
        g.setFont (f);
        g.drawText ("FREEZE", b.withTrimmedLeft (b.getHeight() * 1.0f), Justification::centred);
    }

    Label* createSliderTextBox (Slider& s) override
    {
        auto* l = LookAndFeel_V4::createSliderTextBox (s);
        l->setFont (Font (FontOptions (12.5f)));
        l->setJustificationType (Justification::centred);
        return l;
    }
};

//==============================================================================
//  Segmented selector bound to a choice parameter
//==============================================================================
class Segmented : public Component
{
public:
    Segmented (RangedAudioParameter& p, StringArray names)
        : param (p), items (std::move (names)),
          attach (p, [this] (float v) { selected = jlimit (0, items.size() - 1, roundToInt (v)); repaint(); })
    {
        attach.sendInitialUpdate();
    }

    void paint (Graphics& g) override
    {
        auto b = getLocalBounds().toFloat().reduced (1.0f);
        g.setColour (Colour (0x1affffff));
        g.fillRoundedRectangle (b, b.getHeight() * 0.5f);
        g.setColour (Colour (0x30ffffff));
        g.drawRoundedRectangle (b, b.getHeight() * 0.5f, 1.0f);

        const float sw = b.getWidth() / (float) items.size();
        auto seg = Rectangle<float> (b.getX() + sw * (float) selected, b.getY(), sw, b.getHeight()).reduced (3.0f);
        g.setColour (Colour (0xffff9ee6).withAlpha (0.25f));
        g.fillRoundedRectangle (seg.expanded (3.0f), seg.getHeight() * 0.5f + 3.0f);
        g.setGradientFill (ColourGradient (Colour (0xff8be9ff), seg.getX(), seg.getY(),
                                           Colour (0xffff9ee6), seg.getRight(), seg.getBottom(), false));
        g.fillRoundedRectangle (seg, seg.getHeight() * 0.5f);

        g.setFont (Font (FontOptions (13.0f, Font::bold)));
        for (int i = 0; i < items.size(); ++i)
        {
            g.setColour (i == selected ? Colour (0xff10132b) : Colour (0xffb8c0ff));
            g.drawText (items[i], Rectangle<float> (b.getX() + sw * (float) i, b.getY(), sw, b.getHeight()),
                        Justification::centred);
        }
    }

    void mouseDown (const MouseEvent& e) override
    {
        const int idx = jlimit (0, items.size() - 1, (int) (e.position.x / ((float) getWidth() / (float) items.size())));
        attach.setValueAsCompleteGesture ((float) idx);
    }

private:
    RangedAudioParameter& param;
    StringArray items;
    int selected = 0;
    ParameterAttachment attach;
};

//==============================================================================
//  Editor
//==============================================================================
class ShimmerEditor : public AudioProcessorEditor, private Timer
{
public:
    explicit ShimmerEditor (ShimmerProcessor& p)
        : AudioProcessorEditor (&p), proc (p),
          interval (*p.apvts.getParameter ("interval"), StringArray { "Octave", "Fifth", "Oct + 5th", "2 Oct" })
    {
        setLookAndFeel (&lnf);

        const Colour cy (0xff6fe7ff), vi (0xff9b7bff), pk (0xffff8fe0), go (0xffffd98a);
        setupKnob (0, "decay",     "DECAY",      cy, vi);
        setupKnob (1, "size",      "SIZE",       cy, vi);
        setupKnob (2, "predelay",  "PRE-DELAY",  cy, vi);
        setupKnob (3, "damp",      "DAMP",       cy, vi);
        setupKnob (4, "diffusion", "DIFFUSION",  cy, vi);
        setupKnob (5, "shimmer",   "SHIMMER",    pk, go);
        setupKnob (6, "shimtone",  "SHIM TONE",  pk, go);
        setupKnob (7, "mod",       "MOTION",     pk, go);
        setupKnob (8, "width",     "WIDTH",      pk, go);
        setupKnob (9, "mix",       "MIX",        pk, go);

        addAndMakeVisible (interval);
        freezeBtn.setClickingTogglesState (true);
        addAndMakeVisible (freezeBtn);
        freezeAtt = std::make_unique<AudioProcessorValueTreeState::ButtonAttachment> (proc.apvts, "freeze", freezeBtn);

        freezeRaw = proc.apvts.getRawParameterValue ("freeze");
        shimRaw = proc.apvts.getRawParameterValue ("shimmer");

        setSize (780, 600);

        auto& rnd = Random::getSystemRandom();
        for (auto& pt : particles)
        {
            pt.x = rnd.nextFloat() * (float) getWidth();
            pt.y = rnd.nextFloat() * (float) getHeight();
            initParticle (pt);
        }
        startTimerHz (30);
    }

    ~ShimmerEditor() override
    {
        stopTimer();
        setLookAndFeel (nullptr);
    }

    void paint (Graphics& g) override
    {
        const auto b = getLocalBounds().toFloat();

        ColourGradient bg (Colour (0xff080a1c), 0.0f, 0.0f, Colour (0xff2a1250), 0.0f, b.getHeight(), false);
        bg.addColour (0.55, Colour (0xff141a40));
        g.setGradientFill (bg);
        g.fillRect (b);

        g.setGradientFill (ColourGradient (Colour (0xff8b6bff).withAlpha (0.16f + 0.28f * smoothLevel),
                                           b.getCentreX(), b.getBottom(),
                                           Colours::transparentBlack, b.getCentreX(), b.getBottom() - 360.0f, true));
        g.fillRect (b);

        if (frozenGlow > 0.01f)
        {
            g.setColour (Colour (0xff8be9ff).withAlpha (0.07f * frozenGlow));
            g.fillRect (b);
        }

        for (auto& p : particles)
        {
            const float a = p.alpha * (0.45f + 0.55f * std::sin (p.phase));
            const auto col = Colour::fromHSV (p.hue, 0.45f, 1.0f, 1.0f);
            g.setColour (col.withAlpha (a * 0.22f));
            g.fillEllipse (p.x - p.size * 2.0f, p.y - p.size * 2.0f, p.size * 4.0f, p.size * 4.0f);
            g.setColour (col.withAlpha (a));
            g.fillEllipse (p.x - p.size * 0.5f, p.y - p.size * 0.5f, p.size, p.size);
        }

        // title
        Font tf (FontOptions (40.0f, Font::bold));
        tf.setExtraKerningFactor (0.2f);
        g.setFont (tf);
        g.setGradientFill (ColourGradient (Colour (0xff8be9ff), (float) titleArea.getX(), 0.0f,
                                           Colour (0xffff9ee6), (float) titleArea.getX() + 280.0f, 0.0f, false));
        g.drawText ("SHIMMER", titleArea.withHeight (48), Justification::centredLeft);

        Font sf (FontOptions (11.5f, Font::bold));
        sf.setExtraKerningFactor (0.3f);
        g.setFont (sf);
        g.setColour (Colour (0x99c8d0ff));
        g.drawText ("CELESTIAL REVERB  /  VST3", titleArea.withTrimmedTop (46), Justification::centredLeft);

        drawPanel (g, panelA, "SPACE");
        drawPanel (g, panelB, "SHIMMER ENGINE");

        g.setFont (sf);
        g.setColour (Colour (0x99c8d0ff));
        g.drawText ("INTERVAL", intervalLabelArea, Justification::centredLeft);
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced (26, 20);
        titleArea = r.removeFromTop (70);
        r.removeFromTop (6);
        auto bottom = r.removeFromBottom (64);
        r.removeFromBottom (10);
        const int rowH = (r.getHeight() - 12) / 2;
        panelA = r.removeFromTop (rowH);
        r.removeFromTop (12);
        panelB = r;
        layoutRow (panelA, 0);
        layoutRow (panelB, 5);

        intervalLabelArea = Rectangle<int> (bottom.getX() + 6, bottom.getY(), 100, bottom.getHeight());
        interval.setBounds (bottom.getX() + 110, bottom.getY() + 12, 390, 40);
        freezeBtn.setBounds (bottom.getRight() - 170, bottom.getY() + 10, 170, 44);
    }

private:
    struct Knob
    {
        Slider slider;
        Label label;
        std::unique_ptr<AudioProcessorValueTreeState::SliderAttachment> att;
    };
    struct Particle { float x = 0, y = 0, speed = 1, size = 1, phase = 0, alpha = 1, hue = 0.6f; };

    void setupKnob (int idx, const char* paramId, const char* name, Colour c1, Colour c2)
    {
        auto& k = knobs[(size_t) idx];
        k.slider.setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
        k.slider.setTextBoxStyle (Slider::TextBoxBelow, false, 110, 20);
        k.slider.setRotaryParameters (MathConstants<float>::pi * 1.2f, MathConstants<float>::pi * 2.8f, true);
        k.slider.setColour (Slider::rotarySliderFillColourId, c1);
        k.slider.setColour (Slider::rotarySliderOutlineColourId, c2);
        k.slider.setColour (Slider::textBoxTextColourId, Colour (0xffd6dcff));
        k.slider.setColour (Slider::textBoxOutlineColourId, Colours::transparentBlack);
        k.slider.setColour (Slider::textBoxBackgroundColourId, Colours::transparentBlack);
        if (auto* prm = proc.apvts.getParameter (paramId))
            k.slider.setDoubleClickReturnValue (true, prm->convertFrom0to1 (prm->getDefaultValue()));
        addAndMakeVisible (k.slider);

        Font f (FontOptions (11.5f, Font::bold));
        f.setExtraKerningFactor (0.12f);
        k.label.setText (name, dontSendNotification);
        k.label.setJustificationType (Justification::centred);
        k.label.setFont (f);
        k.label.setColour (Label::textColourId, c1.withAlpha (0.95f));
        k.label.setInterceptsMouseClicks (false, false);
        addAndMakeVisible (k.label);

        k.att = std::make_unique<AudioProcessorValueTreeState::SliderAttachment> (proc.apvts, paramId, k.slider);
    }

    void layoutRow (Rectangle<int> panel, int first)
    {
        auto inner = panel.reduced (14, 8);
        inner.removeFromTop (24);
        const int cw = inner.getWidth() / 5;
        for (int i = 0; i < 5; ++i)
        {
            auto cell = inner.removeFromLeft (cw);
            knobs[(size_t) (first + i)].label.setBounds (cell.removeFromTop (18));
            knobs[(size_t) (first + i)].slider.setBounds (cell);
        }
    }

    void drawPanel (Graphics& g, Rectangle<int> r, const String& title)
    {
        auto f = r.toFloat();
        g.setColour (Colour (0x14ffffff));
        g.fillRoundedRectangle (f, 18.0f);
        g.setColour (Colour (0x26ffffff));
        g.drawRoundedRectangle (f.reduced (0.5f), 18.0f, 1.0f);
        Font tf (FontOptions (11.0f, Font::bold));
        tf.setExtraKerningFactor (0.35f);
        g.setFont (tf);
        g.setColour (Colour (0x88c8d0ff));
        g.drawText (title, r.reduced (22, 10).removeFromTop (16), Justification::centredLeft);
    }

    void initParticle (Particle& p)
    {
        auto& r = Random::getSystemRandom();
        p.speed = 0.25f + r.nextFloat() * 1.2f;
        p.size = 1.0f + r.nextFloat() * 2.4f;
        p.phase = r.nextFloat() * 6.28f;
        p.alpha = 0.25f + r.nextFloat() * 0.6f;
        p.hue = 0.5f + r.nextFloat() * 0.35f;
    }

    void timerCallback() override
    {
        const float lv = proc.level.load();
        proc.level.store (lv * 0.92f);
        smoothLevel += 0.25f * (jmin (lv, 1.0f) - smoothLevel);
        frozenGlow += 0.08f * ((freezeRaw->load() > 0.5f ? 1.0f : 0.0f) - frozenGlow);

        const float speedMul = (0.6f + smoothLevel * 3.0f + shimRaw->load() * 1.2f) * (1.0f - 0.85f * frozenGlow);
        auto& rnd = Random::getSystemRandom();

        for (auto& p : particles)
        {
            p.y -= p.speed * speedMul * 0.6f;
            p.x += std::sin (p.phase * 0.5f) * 0.15f;
            p.phase += 0.07f + 0.05f * smoothLevel;
            if (p.y < -10.0f)
            {
                initParticle (p);
                p.x = rnd.nextFloat() * (float) getWidth();
                p.y = (float) getHeight() + rnd.nextFloat() * 30.0f;
            }
        }
        repaint();
    }

    ShimmerLNF lnf;
    ShimmerProcessor& proc;
    std::array<Knob, 10> knobs;
    Segmented interval;
    ToggleButton freezeBtn;
    std::unique_ptr<AudioProcessorValueTreeState::ButtonAttachment> freezeAtt;
    std::atomic<float>* freezeRaw = nullptr;
    std::atomic<float>* shimRaw = nullptr;

    Rectangle<int> titleArea, panelA, panelB, intervalLabelArea;
    std::array<Particle, 110> particles;
    float smoothLevel = 0.0f, frozenGlow = 0.0f;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ShimmerEditor)
};

AudioProcessorEditor* ShimmerProcessor::createEditor() { return new ShimmerEditor (*this); }

AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new ShimmerProcessor(); }
