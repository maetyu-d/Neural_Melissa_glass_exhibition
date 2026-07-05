cmake_minimum_required(VERSION 3.22)

project(Neural VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(NEURAL_JUCE_DIR "" CACHE PATH "Path to a JUCE checkout")

if(NEURAL_JUCE_DIR AND EXISTS "${NEURAL_JUCE_DIR}/CMakeLists.txt")
    add_subdirectory("${NEURAL_JUCE_DIR}" JUCE)
elseif(DEFINED ENV{JUCE_PATH} AND EXISTS "$ENV{JUCE_PATH}/CMakeLists.txt")
    add_subdirectory("$ENV{JUCE_PATH}" JUCE)
elseif(EXISTS "/Users/user/Documents/Granny/JUCE/CMakeLists.txt")
    add_subdirectory("/Users/user/Documents/Granny/JUCE" JUCE)
else()
    include(FetchContent)
    FetchContent_Declare(
        JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG 8.0.8
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(JUCE)
endif()

juce_add_gui_app(Neural
    COMPANY_NAME "matd.space"
    PRODUCT_NAME "Neural"
    BUNDLE_ID "space.matd.neural"
)

target_sources(Neural
    PRIVATE
        Source/Main.cpp
)

target_compile_definitions(Neural
    PRIVATE
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
)

target_link_libraries(Neural
    PRIVATE
        juce::juce_audio_utils
        juce::juce_dsp
        juce::juce_gui_extra
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)
