cmake_minimum_required(VERSION 3.22)

# Статический рантайм на Windows: плагин запустится без установки VC++ Redistributable
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(CMAKE_OSX_DEPLOYMENT_TARGET "10.15" CACHE STRING "")

project(ShimmerReverb VERSION 1.0.0)

include(FetchContent)
FetchContent_Declare(
    JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG        8.0.4
    GIT_SHALLOW    ON
)
FetchContent_MakeAvailable(JUCE)

juce_add_plugin(ShimmerReverb
    COMPANY_NAME             "Shimmer Labs"
    PRODUCT_NAME             "Shimmer Reverb"
    PLUGIN_NAME              "Shimmer Reverb"
    PLUGIN_MANUFACTURER_CODE Shlb
    PLUGIN_CODE              Shmr
    FORMATS                  VST3
    VST3_CATEGORIES          Fx Reverb
    IS_SYNTH                 FALSE
    NEEDS_MIDI_INPUT         FALSE
    NEEDS_MIDI_OUTPUT        FALSE
    COPY_PLUGIN_AFTER_BUILD  FALSE)

target_sources(ShimmerReverb PRIVATE Plugin.cpp)
target_compile_features(ShimmerReverb PRIVATE cxx_std_17)

target_compile_definitions(ShimmerReverb PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0)

target_link_libraries(ShimmerReverb
    PRIVATE
        juce::juce_audio_utils
    PUBLIC
        juce::juce_recommended_config_flags)
