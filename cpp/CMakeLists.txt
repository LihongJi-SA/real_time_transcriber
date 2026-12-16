cmake_minimum_required(VERSION 3.20)
project(Transcriber_cpp)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Optional dependency roots (defaults to a sibling/ancestor ../dependency tree,
# then Homebrew/Linux system prefixes).
set(ONNXRUNTIME_ROOT "" CACHE PATH "Optional onnxruntime prefix")
set(PORTAUDIO_ROOT "" CACHE PATH "Optional PortAudio prefix")
set(SNDFILE_ROOT "" CACHE PATH "Optional libsndfile prefix")
set(SAMPLERATE_ROOT "" CACHE PATH "Optional libsamplerate prefix")

foreach(_dep ONNXRUNTIME PORTAUDIO SNDFILE SAMPLERATE)
    if(NOT ${_dep}_ROOT)
        foreach(_rel "../dependency/${_dep}" "../../dependency/${_dep}")
            get_filename_component(_sibling "${CMAKE_CURRENT_SOURCE_DIR}/${_rel}" ABSOLUTE)
            if(EXISTS "${_sibling}")
                set(${_dep}_ROOT "${_sibling}")
                break()
            endif()
        endforeach()
    endif()
endforeach()

find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_cxx_api.h
        HINTS ${ONNXRUNTIME_ROOT}/include /opt/homebrew/include /usr/local/include /usr/include
        PATH_SUFFIXES onnxruntime onnxruntime/core/session REQUIRED)
find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime
        HINTS ${ONNXRUNTIME_ROOT}/lib /opt/homebrew/lib /usr/local/lib /usr/lib REQUIRED)

find_path(PORTAUDIO_INCLUDE_DIR NAMES portaudio.h
        HINTS ${PORTAUDIO_ROOT}/include /opt/homebrew/include /usr/local/include /usr/include REQUIRED)
find_library(PORTAUDIO_LIBRARY NAMES portaudio
        HINTS ${PORTAUDIO_ROOT}/lib ${PORTAUDIO_ROOT}/build /opt/homebrew/lib /usr/local/lib /usr/lib REQUIRED)

find_path(SNDFILE_INCLUDE_DIR NAMES sndfile.h
        HINTS ${SNDFILE_ROOT}/include /opt/homebrew/include /usr/local/include /usr/include REQUIRED)
find_library(SNDFILE_LIBRARY NAMES sndfile
        HINTS ${SNDFILE_ROOT}/lib /opt/homebrew/lib /usr/local/lib /usr/lib REQUIRED)

find_path(SAMPLERATE_INCLUDE_DIR NAMES samplerate.h
        HINTS ${SAMPLERATE_ROOT}/include /opt/homebrew/include /usr/local/include /usr/include REQUIRED)
find_library(SAMPLERATE_LIBRARY NAMES samplerate
        HINTS ${SAMPLERATE_ROOT}/lib /opt/homebrew/lib /usr/local/lib /usr/lib REQUIRED)

set(CPP_SOURCES
        src/utils.cpp
        src/utils.h
        src/models.cpp
        src/models.h
        src/moses_tokenizer.cpp
        src/moses_tokenizer.h
        src/whisper_features.cpp
        src/whisper_features.h
        src/whisper_tokenizer.cpp
        src/whisper_tokenizer.h
)

add_executable(cpp_demo
        src/main.cpp
        src/recorder.cpp
        src/recorder.h
        ${CPP_SOURCES}
)

target_include_directories(cpp_demo PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${ONNXRUNTIME_INCLUDE_DIR}
        ${PORTAUDIO_INCLUDE_DIR}
        ${SNDFILE_INCLUDE_DIR}
        ${SAMPLERATE_INCLUDE_DIR})

target_link_libraries(cpp_demo PRIVATE
        ${ONNXRUNTIME_LIBRARY}
        ${PORTAUDIO_LIBRARY}
        ${SNDFILE_LIBRARY}
        ${SAMPLERATE_LIBRARY})

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(cpp_demo PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(translator_benchmark
        bench/benchmark.cpp
        ${CPP_SOURCES}
)

target_include_directories(translator_benchmark PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${ONNXRUNTIME_INCLUDE_DIR}
        ${SNDFILE_INCLUDE_DIR}
        ${SAMPLERATE_INCLUDE_DIR})

target_link_libraries(translator_benchmark PRIVATE
        ${ONNXRUNTIME_LIBRARY}
        ${SNDFILE_LIBRARY}
        ${SAMPLERATE_LIBRARY})

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(translator_benchmark PRIVATE -Wall -Wextra -Wpedantic)
endif()
