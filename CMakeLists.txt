cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "86" CACHE STRING "CUDA SM architectures (e.g. 86 or 75;86;89;90;100)" FORCE)
endif()

project(momonga LANGUAGES C CXX CUDA)

set(CMAKE_OPTIMIZE_DEPENDENCIES ON)

option(MOMONGA_USE_SCCACHE "Use sccache compiler launcher when available" ON)
if(MOMONGA_USE_SCCACHE)
    find_program(MOMONGA_SCCACHE_EXE NAMES sccache
        HINTS "$ENV{LOCALAPPDATA}/Microsoft/WinGet/Links" "$ENV{USERPROFILE}/.local/bin")
    if(MOMONGA_SCCACHE_EXE)
        foreach(_lang IN ITEMS C CXX CUDA)
            if(NOT DEFINED CMAKE_${_lang}_COMPILER_LAUNCHER OR "${CMAKE_${_lang}_COMPILER_LAUNCHER}" STREQUAL "")
                set(CMAKE_${_lang}_COMPILER_LAUNCHER "${MOMONGA_SCCACHE_EXE}")
            endif()
        endforeach()
        if(MSVC AND POLICY CMP0141)
            cmake_policy(SET CMP0141 NEW)
            if(NOT DEFINED CMAKE_MSVC_DEBUG_INFORMATION_FORMAT)
                set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
            endif()
        endif()
    endif()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Portable Python 3 discovery (skipping broken WindowsApps store stubs)
set(MOMONGA_PYTHON_EXE "")
if(WIN32 AND DEFINED ENV{LOCALAPPDATA} AND EXISTS "$ENV{LOCALAPPDATA}/Python/bin/python.exe")
    file(TO_CMAKE_PATH "$ENV{LOCALAPPDATA}/Python/bin/python.exe" MOMONGA_PYTHON_EXE)
else()
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND AND (NOT WIN32 OR NOT Python3_EXECUTABLE MATCHES "WindowsApps"))
        set(MOMONGA_PYTHON_EXE "${Python3_EXECUTABLE}")
    endif()
endif()
if(NOT MOMONGA_PYTHON_EXE)
    find_program(MOMONGA_PYTHON_EXE NAMES python3 python)
endif()
if(NOT MOMONGA_PYTHON_EXE)
    set(MOMONGA_PYTHON_EXE "python3")
endif()

# Guard against accidental global fast math in CUDA
# (Breaks PBRT v3 OffsetRayOrigin error bounds and NaN/Inf checks)

find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED)
find_package(Threads REQUIRED)

if(MSVC)
    set(PBRT_CXX_COMPILE_OPTIONS /W4 /WX /permissive- /external:anglebrackets /external:W0 /EHsc)
    set(PBRT_CUDA_COMPILE_OPTIONS --ptxas-options=-v,--warn-on-spills,--warning-as-error -Werror=cross-execution-space-call,reorder,ext-lambda-captures-this --expt-relaxed-constexpr -lineinfo -Xcompiler=/W4,/WX,/EHsc,/permissive-)
else()
    set(PBRT_CXX_COMPILE_OPTIONS -Wall -Wextra -Werror)
    set(PBRT_CUDA_COMPILE_OPTIONS --ptxas-options=-v,--warn-on-spills,--warning-as-error -Werror=cross-execution-space-call,reorder,ext-lambda-captures-this --expt-relaxed-constexpr -lineinfo -Xcompiler=-Wall,-Wextra,-Werror)
endif()

set(THIRD_PARTY_DIR "${CMAKE_SOURCE_DIR}/third_party")

# ---------------------------------------------------------------------------
# Third-Party & Target Helper Functions
# ---------------------------------------------------------------------------
function(pbrt_silence_third_party_targets)
    cmake_parse_arguments(ARG
        "SYSTEM_INCLUDES;STRIP_WARN_FLAGS;STRIP_MSVC_IFACE_FLAGS"
        ""
        "TARGETS;MSVC_EXTRA_OPTIONS"
        ${ARGN}
    )
    foreach(_tgt IN LISTS ARG_TARGETS)
        if(NOT TARGET "${_tgt}")
            continue()
        endif()
        get_target_property(_tgt_type "${_tgt}" TYPE)
        if(NOT _tgt_type STREQUAL "INTERFACE_LIBRARY")
            if(ARG_STRIP_WARN_FLAGS)
                get_target_property(_opts "${_tgt}" COMPILE_OPTIONS)
                if(_opts)
                    if(MSVC)
                        list(REMOVE_ITEM _opts "/W4")
                    else()
                        list(REMOVE_ITEM _opts "-Wall" "-Wextra" "-Wpedantic" "-Werror")
                    endif()
                    set_target_properties("${_tgt}" PROPERTIES COMPILE_OPTIONS "${_opts}")
                endif()
            endif()
            if(MSVC)
                target_compile_options("${_tgt}" PRIVATE /w ${ARG_MSVC_EXTRA_OPTIONS})
            else()
                target_compile_options("${_tgt}" PRIVATE -w)
            endif()
        endif()
        if(MSVC AND ARG_STRIP_MSVC_IFACE_FLAGS)
            get_target_property(_iface_opts "${_tgt}" INTERFACE_COMPILE_OPTIONS)
            if(_iface_opts)
                list(REMOVE_ITEM _iface_opts "/EHsc" "/MP")
                set_target_properties("${_tgt}" PROPERTIES INTERFACE_COMPILE_OPTIONS "${_iface_opts}")
            endif()
        endif()
        if(ARG_SYSTEM_INCLUDES)
            get_target_property(_inc_dirs "${_tgt}" INTERFACE_INCLUDE_DIRECTORIES)
            if(_inc_dirs)
                set_target_properties("${_tgt}" PROPERTIES
                    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "$<TARGET_PROPERTY:${_tgt},INTERFACE_INCLUDE_DIRECTORIES>"
                )
            endif()
        endif()
    endforeach()
endfunction()

function(pbrt_add_third_party_subdir name)
    cmake_parse_arguments(ARG
        "SYSTEM_INCLUDES;STRIP_WARN_FLAGS;STRIP_MSVC_IFACE_FLAGS"
        ""
        "OPTIONS_OFF;OPTIONS_ON;SILENCE_TARGETS;MSVC_EXTRA_OPTIONS"
        ${ARGN}
    )
    foreach(_opt IN LISTS ARG_OPTIONS_OFF)
        set(${_opt} OFF CACHE BOOL "" FORCE)
    endforeach()
    foreach(_opt IN LISTS ARG_OPTIONS_ON)
        set(${_opt} ON CACHE BOOL "" FORCE)
    endforeach()
    add_subdirectory("${THIRD_PARTY_DIR}/${name}" "${CMAKE_BINARY_DIR}/_deps/${name}" EXCLUDE_FROM_ALL)
    if(ARG_SILENCE_TARGETS)
        set(_silence_flags "")
        foreach(_flag IN ITEMS SYSTEM_INCLUDES STRIP_WARN_FLAGS STRIP_MSVC_IFACE_FLAGS)
            if(ARG_${_flag})
                list(APPEND _silence_flags ${_flag})
            endif()
        endforeach()
        pbrt_silence_third_party_targets(
            TARGETS ${ARG_SILENCE_TARGETS}
            MSVC_EXTRA_OPTIONS ${ARG_MSVC_EXTRA_OPTIONS}
            ${_silence_flags}
        )
    endif()
endfunction()

function(pbrt_import_prebuilt_shared target_name)
    cmake_parse_arguments(ARG
        ""
        "SUBDIR;WIN_LIB;WIN_DLL;UNIX_HEADER;HINT_DESC;RPATH_OUT_VAR"
        "UNIX_NAMES"
        ${ARGN}
    )
    if(WIN32)
        add_library(${target_name} SHARED IMPORTED)
        set_target_properties(${target_name} PROPERTIES
            IMPORTED_IMPLIB "${THIRD_PARTY_DIR}/${ARG_SUBDIR}/lib/${ARG_WIN_LIB}"
            IMPORTED_LOCATION "${THIRD_PARTY_DIR}/${ARG_SUBDIR}/bin/${ARG_WIN_DLL}"
            INTERFACE_INCLUDE_DIRECTORIES "${THIRD_PARTY_DIR}/${ARG_SUBDIR}/include"
        )
    else()
        string(TOUPPER "${target_name}" _upper)
        find_library(${_upper}_LIBRARY
            NAMES ${ARG_UNIX_NAMES}
            HINTS "${THIRD_PARTY_DIR}/${ARG_SUBDIR}/lib" "${THIRD_PARTY_DIR}/${ARG_SUBDIR}/lib64" ${_tp_unix_lib_dirs}
        )
        find_path(${_upper}_INCLUDE_DIR
            NAMES ${ARG_UNIX_HEADER}
            HINTS "${THIRD_PARTY_DIR}/${ARG_SUBDIR}/include"
        )
        if(NOT ${_upper}_LIBRARY)
            message(FATAL_ERROR "${ARG_HINT_DESC} not found; run scripts/fetch_deps.py or install it")
        endif()
        add_library(${target_name} SHARED IMPORTED)
        set_target_properties(${target_name} PROPERTIES IMPORTED_LOCATION "${${_upper}_LIBRARY}")
        if(${_upper}_INCLUDE_DIR)
            set_target_properties(${target_name} PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${${_upper}_INCLUDE_DIR}")
        endif()
        if(ARG_RPATH_OUT_VAR)
            get_filename_component(_lib_dir "${${_upper}_LIBRARY}" DIRECTORY)
            set(${ARG_RPATH_OUT_VAR} "${_lib_dir}" PARENT_SCOPE)
        endif()
    endif()
endfunction()

function(pbrt_configure_target target_name)
    cmake_parse_arguments(ARG "CUDA;CRT_NO_WARNINGS" "" "" ${ARGN})
    if(WIN32)
        set(_win_defs NOMINMAX WIN32_LEAN_AND_MEAN)
        if(ARG_CRT_NO_WARNINGS)
            list(APPEND _win_defs _CRT_SECURE_NO_WARNINGS)
        endif()
        target_compile_definitions(${target_name} PRIVATE ${_win_defs})
    endif()
    if(ARG_CUDA)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${PBRT_CXX_COMPILE_OPTIONS}>
            $<$<COMPILE_LANGUAGE:CUDA>:${PBRT_CUDA_COMPILE_OPTIONS}>
        )
    else()
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${PBRT_CXX_COMPILE_OPTIONS}>
        )
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Third-Party Libraries
# ---------------------------------------------------------------------------
pbrt_add_third_party_subdir(glfw
    OPTIONS_OFF GLFW_BUILD_DOCS GLFW_BUILD_TESTS GLFW_BUILD_EXAMPLES GLFW_INSTALL
)

set(IMGUI_DIR "${THIRD_PARTY_DIR}/imgui")
add_library(imgui STATIC
    "${IMGUI_DIR}/imgui.cpp"
    "${IMGUI_DIR}/imgui_draw.cpp"
    "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp"
)
target_include_directories(imgui SYSTEM PUBLIC "${IMGUI_DIR}" "${IMGUI_DIR}/backends")
target_link_libraries(imgui PUBLIC glfw OpenGL::GL)
pbrt_silence_third_party_targets(TARGETS imgui)

pbrt_add_third_party_subdir(libwebp
    OPTIONS_OFF
        WEBP_BUILD_ANIM_UTILS WEBP_BUILD_CWEBP WEBP_BUILD_DWEBP WEBP_BUILD_GIF2WEBP
        WEBP_BUILD_IMG2WEBP WEBP_BUILD_VWEBP WEBP_BUILD_WEBPINFO WEBP_BUILD_WEBPMUX
        WEBP_BUILD_EXTRAS WEBP_BUILD_LIBWEBPMUX WEBP_BUILD_WEBP_JS WEBP_BUILD_FUZZTEST
    SILENCE_TARGETS webpdecoder webpdecode webpdspdecode webputilsdecode sharpyuv
)

add_library(third_party_parsers STATIC
    "${THIRD_PARTY_DIR}/miniply/miniply.cpp"
    "${THIRD_PARTY_DIR}/miniz/miniz.c"
    "${THIRD_PARTY_DIR}/basisu/transcoder/basisu_transcoder.cpp"
    "${THIRD_PARTY_DIR}/basisu/zstd/zstddeclib.c"
    "${THIRD_PARTY_DIR}/pugixml/src/pugixml.cpp"
    "${THIRD_PARTY_DIR}/meshoptimizer/src/vertexcodec.cpp"
    "${THIRD_PARTY_DIR}/meshoptimizer/src/indexcodec.cpp"
    "${THIRD_PARTY_DIR}/meshoptimizer/src/vertexfilter.cpp"
    "${THIRD_PARTY_DIR}/ufbx/ufbx.c"
)
target_include_directories(third_party_parsers SYSTEM PUBLIC
    "${THIRD_PARTY_DIR}/miniply"
    "${THIRD_PARTY_DIR}/miniz"
    "${THIRD_PARTY_DIR}/basisu/transcoder"
    "${THIRD_PARTY_DIR}/basisu/zstd"
    "${THIRD_PARTY_DIR}/pugixml/src"
    "${THIRD_PARTY_DIR}/meshoptimizer/src"
    "${THIRD_PARTY_DIR}/ufbx"
)
target_compile_definitions(third_party_parsers
    PUBLIC BASISD_SUPPORT_KTX2=1 BASISD_SUPPORT_KTX2_ZSTD=1
)
if(WIN32)
    target_compile_definitions(third_party_parsers PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
pbrt_silence_third_party_targets(TARGETS third_party_parsers MSVC_EXTRA_OPTIONS /EHsc)

pbrt_add_third_party_subdir(draco
    OPTIONS_OFF
        DRACO_TESTS DRACO_UNITY_PLUGIN DRACO_MAYA_PLUGIN DRACO_WASM
        DRACO_JS_GLUE DRACO_TRANSCODER_SUPPORTED BUILD_SHARED_LIBS
    SILENCE_TARGETS
        draco draco_static draco_attributes draco_compression_attributes_dec
        draco_compression_attributes_enc draco_compression_attributes_pred_schemes_dec
        draco_compression_attributes_pred_schemes_enc draco_compression_bit_coders
        draco_compression_decode draco_compression_encode draco_compression_entropy
        draco_compression_mesh_dec draco_compression_mesh_enc
        draco_compression_point_cloud_dec draco_compression_point_cloud_enc
        draco_core draco_dec_config draco_enc_config draco_io draco_mesh
        draco_metadata draco_metadata_dec draco_metadata_enc draco_point_cloud
        draco_points_common
)

set(LIGHTUSD_NATIVE_PRODUCT "next" CACHE STRING "" FORCE)
pbrt_add_third_party_subdir(lightusd
    OPTIONS_OFF
        LIGHTUSD_BUILD_TESTS LIGHTUSD_NEXT_BUILD_TESTS LIGHTUSD_BUILD_EXAMPLES
        LIGHTUSD_NEXT_BUILD_EXAMPLES LIGHTUSD_BUILD_TOOLS LIGHTUSD_NEXT_BUILD_TOOLS
        LIGHTUSD_HARDENING LIGHTUSD_WITH_USDOBJ
    OPTIONS_ON
        LIGHTUSD_NEXT_USE_PCH LIGHTUSD_CXX_EXCEPTIONS LIGHTUSD_CXX_RTTI
    SILENCE_TARGETS lightusd_next lightusd_core_c
    STRIP_WARN_FLAGS
    MSVC_EXTRA_OPTIONS /bigobj
)

pbrt_add_third_party_subdir(imath
    OPTIONS_OFF IMATH_INSTALL IMATH_INSTALL_PKG_CONFIG BUILD_TESTING
)

set(FETCHCONTENT_SOURCE_DIR_IMATH "${THIRD_PARTY_DIR}/imath" CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_DEFLATE "${THIRD_PARTY_DIR}/libdeflate" CACHE PATH "" FORCE)
pbrt_add_third_party_subdir(openexr
    OPTIONS_ON OPENEXR_FORCE_INTERNAL_DEFLATE
    OPTIONS_OFF
        OPENEXR_BUILD_TOOLS OPENEXR_BUILD_EXAMPLES OPENEXR_INSTALL
        OPENEXR_INSTALL_TOOLS OPENEXR_INSTALL_PKG_CONFIG
        OPENEXR_TEST_LIBRARIES OPENEXR_TEST_TOOLS OPENEXR_TEST_PYTHON
    SILENCE_TARGETS Imath OpenEXRCore OpenEXR OpenEXRUtil IlmThread Iex
    STRIP_MSVC_IFACE_FLAGS
)

# c-blosc v1.21.7 (Zstd off to avoid basisu symbol clash)
pbrt_add_third_party_subdir(c-blosc
    OPTIONS_ON BUILD_STATIC DEACTIVATE_SNAPPY DEACTIVATE_ZSTD
    OPTIONS_OFF
        BUILD_SHARED BUILD_TESTS BUILD_FUZZERS BUILD_BENCHMARKS
        BLOSC_INSTALL PREFER_EXTERNAL_LZ4 PREFER_EXTERNAL_ZLIB
    SILENCE_TARGETS blosc_static
    SYSTEM_INCLUDES
)

# libtiff v4.7.2 (reuse c-blosc's bundled zlib-1.3.1 for Deflate)
if(NOT TARGET ZLIB::ZLIB)
    add_library(pbrt_bundled_zlib INTERFACE)
    target_include_directories(pbrt_bundled_zlib SYSTEM INTERFACE
        "${THIRD_PARTY_DIR}/c-blosc/internal-complibs/zlib-1.3.1"
    )
    target_link_libraries(pbrt_bundled_zlib INTERFACE blosc_static)
    add_library(ZLIB::ZLIB ALIAS pbrt_bundled_zlib)
endif()
set(ZLIB_INCLUDE_DIR "${THIRD_PARTY_DIR}/c-blosc/internal-complibs/zlib-1.3.1" CACHE PATH "" FORCE)
set(ZLIB_LIBRARY "blosc_static" CACHE STRING "" FORCE)
if(MSVC)
    set(C_FLAG_W3 FALSE CACHE INTERNAL "" FORCE)
endif()
pbrt_add_third_party_subdir(libtiff
    OPTIONS_ON tiff-static zlib
    OPTIONS_OFF
        tiff-tools tiff-tests tiff-contrib tiff-docs tiff-install tiff-cxx tiff-opengl
        libdeflate pixarlog jpeg old-jpeg jpeg12 jbig lerc lzma zstd webp
    SILENCE_TARGETS tiff tiff_port
    SYSTEM_INCLUDES
)

set(_unix_rpath_dirs "")
if(NOT WIN32)
    file(GLOB _tp_unix_lib_dirs
        "${THIRD_PARTY_DIR}/*/lib"
        "${THIRD_PARTY_DIR}/*/lib64"
    )
endif()

pbrt_import_prebuilt_shared(ocio
    SUBDIR ocio
    WIN_LIB OpenColorIO.lib
    WIN_DLL OpenColorIO_2_4.dll
    UNIX_NAMES OpenColorIO libOpenColorIO.so libOpenColorIO.so.2.4
    UNIX_HEADER OpenColorIO/OpenColorIO.h
    HINT_DESC "libOpenColorIO.so"
    RPATH_OUT_VAR _ocio_lib_dir
)
pbrt_import_prebuilt_shared(embree4
    SUBDIR embree
    WIN_LIB embree4.lib
    WIN_DLL embree4.dll
    UNIX_NAMES embree4 libembree4.so
    UNIX_HEADER embree4/rtcore.h
    HINT_DESC "libembree4.so"
    RPATH_OUT_VAR _embree_lib_dir
)
pbrt_import_prebuilt_shared(oidn
    SUBDIR oidn
    WIN_LIB OpenImageDenoise.lib
    WIN_DLL OpenImageDenoise.dll
    UNIX_NAMES OpenImageDenoise libOpenImageDenoise.so
    UNIX_HEADER OpenImageDenoise/oidn.hpp
    HINT_DESC "libOpenImageDenoise.so"
    RPATH_OUT_VAR _oidn_lib_dir
)

if(NOT WIN32)
    # Order Embree before OIDN in RPATH so Embree's newer oneTBB is resolved first
    list(APPEND _unix_rpath_dirs "${_embree_lib_dir}" "${_oidn_lib_dir}" "${_ocio_lib_dir}")
    list(REMOVE_DUPLICATES _unix_rpath_dirs)
endif()

# ---------------------------------------------------------------------------
# Pure-Host Engine Library (no CUDA .cu / OptiX PTX dependency for fast host tests)
# ---------------------------------------------------------------------------
set(PBRT_HOST_SOURCES
    src/accel/bvh_cache.cpp
    src/accel/device_geometry_store.cpp
    src/accel/embree_bvh_builder.cpp
    src/accel/extra_prim_bvh.cpp
    src/camera/lens_system.cpp
    src/color/color_management.cpp
    src/core/path_config.cpp
    src/lights/light_bvh_builder.cpp
    src/lights/env_map.cpp
    src/lights/ies_loader.cpp
    src/lights/physical_sky.cpp
    src/media/volume_grid.cpp
    src/media/vdb_reader.cpp
    src/materials/p2_luts.cpp
    src/scene/animation.cpp
    src/scene/scene_geometry.cpp
    src/scene/builtin_scenes.cpp
    src/scene/procedural_graph.cpp
    src/scene/subdiv_displace.cpp
    src/scene/texture.cpp
    src/scene/dds_loader.cpp
    src/scene/image_formats.cpp
    src/scene/scene_loader.cpp
    src/scene/loaders/ply_loader.cpp
    src/scene/loaders/obj_loader.cpp
    src/scene/loaders/stl_loader.cpp
    src/scene/loaders/fbx_loader.cpp
    src/scene/loaders/gltf_loader.cpp
    src/scene/loaders/pbrt_loader.cpp
    src/scene/loaders/pbrt_materials.cpp
    src/scene/loaders/pbrt_parser.cpp
    src/scene/loaders/pbrt_shapes_lights.cpp
    src/scene/loaders/usd_loader.cpp
    src/scene/loaders/mtlx_loader.cpp
    src/display/benchmark_harness.cpp
    src/display/image_io.cpp
    src/gpu/lpe.cpp
    src/spectral/rgb2spec_lut.cpp
)

add_library(pbrt_host STATIC ${PBRT_HOST_SOURCES})

target_include_directories(pbrt_host PUBLIC
    "${CMAKE_SOURCE_DIR}/src"
)
target_include_directories(pbrt_host SYSTEM PUBLIC
    "${THIRD_PARTY_DIR}/embree/include"
    "${THIRD_PARTY_DIR}/oidn/include"
    "${THIRD_PARTY_DIR}/ocio/include"
    "${THIRD_PARTY_DIR}/openexr/src/lib/OpenEXRCore"
    "${THIRD_PARTY_DIR}/imath/src/Imath"
    "${THIRD_PARTY_DIR}/stb"
    "${THIRD_PARTY_DIR}/miniz"
    "${THIRD_PARTY_DIR}/tinyobjloader"
    "${THIRD_PARTY_DIR}/cgltf"
    "${THIRD_PARTY_DIR}/miniply"
    "${THIRD_PARTY_DIR}/libwebp/src"
    "${THIRD_PARTY_DIR}/draco/src"
    "${CMAKE_BINARY_DIR}"
    "${THIRD_PARTY_DIR}/lightusd/src/next"
    "${THIRD_PARTY_DIR}/lightusd/src"
    "${THIRD_PARTY_DIR}/c-blosc/blosc"
    "${THIRD_PARTY_DIR}/nanovdb"
    "${THIRD_PARTY_DIR}/libtiff/libtiff"
    "${CMAKE_BINARY_DIR}/_deps/libtiff/libtiff"
)
target_link_libraries(pbrt_host
    PUBLIC
        embree4
        ocio
        OpenEXR::OpenEXRCore
        third_party_parsers
        draco::draco
        lightusd::next
        blosc_static
        CUDA::cudart
    PRIVATE
        webpdecoder
        tiff
)
if(UNIX)
    target_link_libraries(pbrt_host PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()
pbrt_configure_target(pbrt_host CRT_NO_WARNINGS)

# ---------------------------------------------------------------------------
# Core Engine Library (GPU Wavefront Kernels, OptiX, OIDN, Preview)
# ---------------------------------------------------------------------------
set(PBRT_CORE_SOURCES
    src/accel/gpu_bvh.cu
    src/accel/gpu_bvh_backend.cpp
    src/accel/gpu_skinning.cu
    src/scene/scene.cpp
    src/denoise/denoiser.cpp
    src/denoise/oidn_denoiser.cpp
    src/display/file_dialog.cpp
    src/display/preview_commands.cpp
    src/display/preview_input.cpp
    src/display/preview_panels.cpp
    src/display/preview_window.cpp
    src/gpu/wavefront_integrator.cpp
    src/gpu/wavefront_raygen.cu
    src/gpu/wavefront_trace.cu
    src/gpu/wavefront_media.cu
    src/gpu/wavefront_closure.cu
    src/gpu/wavefront_shade.cu
    src/gpu/wavefront_shade_spectral.cu
    src/gpu/wavefront_special.cu
    src/gpu/wavefront_restir.cu
    src/gpu/wavefront_sppm.cu
    src/gpu/wavefront_sppm_special.cu
    src/gpu/wavefront_post.cu
)

option(PBRT_REQUIRE_OPTIX "Fail CMake configure if OptiX SDK headers are missing" ON)
set(PBRT_OPTIX_PTX_ARCH "" CACHE STRING "OptiX PTX virtual arch (e.g. compute_75, compute_86, compute_89, compute_90, compute_100); defaults to lowest arch in CMAKE_CUDA_ARCHITECTURES")
set(PBRT_OPTIX_AVAILABLE OFF)
if(EXISTS "${THIRD_PARTY_DIR}/optix/include/optix.h")
    set(PBRT_OPTIX_AVAILABLE ON)
    set(OPTIX_IR_FILE "${CMAKE_BINARY_DIR}/optix_programs.ptx")
    set(OPTIX_EMBED_HEADER "${CMAKE_BINARY_DIR}/generated/optix_programs_embedded.hpp")
    set(OPTIX_EMBED_SOURCE "${CMAKE_BINARY_DIR}/generated/optix_programs_embedded.cpp")
    set(OPTIX_PROGRAM_SRC "${CMAKE_SOURCE_DIR}/src/accel/optix_programs.cu")

    set(_optix_hdr_content
        "#pragma once\n\n#include <cstddef>\n\nnamespace pbrt {\n\nextern const unsigned char kOptixProgramsIR[];\nextern const std::size_t kOptixProgramsIRSize;\n\n} // namespace pbrt\n"
    )
    set(_optix_hdr_needs_write ON)
    if(EXISTS "${OPTIX_EMBED_HEADER}")
        file(READ "${OPTIX_EMBED_HEADER}" _existing_optix_hdr)
        if("${_existing_optix_hdr}" STREQUAL "${_optix_hdr_content}")
            set(_optix_hdr_needs_write OFF)
        endif()
    endif()
    if(_optix_hdr_needs_write)
        file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/generated")
        file(WRITE "${OPTIX_EMBED_HEADER}" "${_optix_hdr_content}")
    endif()

    if(PBRT_OPTIX_PTX_ARCH)
        set(_optix_ptx_arch "${PBRT_OPTIX_PTX_ARCH}")
    else()
        set(_min_cuda_sm "")
        set(_cuda_arch_candidates "${CMAKE_CUDA_ARCHITECTURES}")
        if("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "native" AND DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE)
            set(_cuda_arch_candidates "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
        endif()
        foreach(_cuda_arch IN LISTS _cuda_arch_candidates)
            string(REGEX REPLACE "-(real|virtual)$" "" _arch_clean "${_cuda_arch}")
            string(REGEX REPLACE "^(sm_|compute_)" "" _arch_clean "${_arch_clean}")
            if(_arch_clean MATCHES "^([0-9]+)")
                set(_sm_num "${CMAKE_MATCH_1}")
                if("${_min_cuda_sm}" STREQUAL "" OR _sm_num LESS _min_cuda_sm)
                    set(_min_cuda_sm "${_sm_num}")
                endif()
            endif()
        endforeach()
        if("${_min_cuda_sm}" STREQUAL "")
            set(_min_cuda_sm "75")
        endif()
        set(_optix_ptx_arch "compute_${_min_cuda_sm}")
    endif()

    set(_optix_ptx_extra_flags "")
    if(CMAKE_CUDA_HOST_COMPILER)
        list(APPEND _optix_ptx_extra_flags "-ccbin" "${CMAKE_CUDA_HOST_COMPILER}")
    endif()
    execute_process(
        COMMAND "${CMAKE_CUDA_COMPILER}" --help
        OUTPUT_VARIABLE _nvcc_help_out
        ERROR_QUIET
        RESULT_VARIABLE _nvcc_help_rc
    )
    if(_nvcc_help_rc EQUAL 0 AND _nvcc_help_out MATCHES "--skip-ptx-semantics-check")
        list(APPEND _optix_ptx_extra_flags "--skip-ptx-semantics-check")
    endif()
    if(WIN32)
        list(APPEND _optix_ptx_extra_flags "-DWIN32_LEAN_AND_MEAN" "-DNOMINMAX")
    endif()

    add_custom_command(
        OUTPUT "${OPTIX_IR_FILE}"
        COMMAND "${CMAKE_CUDA_COMPILER}"
            --ptx
            -arch=${_optix_ptx_arch}
            -std=c++20
            -O3
            -lineinfo
            --expt-relaxed-constexpr
            ${_optix_ptx_extra_flags}
            -DPBRT_OPTIX_IR=1
            -I "${CMAKE_SOURCE_DIR}/src"
            -I "${THIRD_PARTY_DIR}/optix/include"
            "${OPTIX_PROGRAM_SRC}"
            -o "${OPTIX_IR_FILE}"
        DEPENDS
            "${OPTIX_PROGRAM_SRC}"
            "${CMAKE_SOURCE_DIR}/src/accel/bvh_common.cuh"
            "${CMAKE_SOURCE_DIR}/src/accel/cwbvh_traversal.cuh"
            "${CMAKE_SOURCE_DIR}/src/accel/extra_primitives.cuh"
            "${CMAKE_SOURCE_DIR}/src/accel/optix_launch_params.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/cuda_check.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/device_buffer.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/math.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/quaternion.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/ray_differential.cuh"
            "${CMAKE_SOURCE_DIR}/src/gpu/pass_resources.cuh"
            "${CMAKE_SOURCE_DIR}/src/gpu/sppm.cuh"
            "${CMAKE_SOURCE_DIR}/src/gpu/wavefront_hit_shade.cuh"
            "${CMAKE_SOURCE_DIR}/src/gpu/wavefront_queues.cuh"
            "${CMAKE_SOURCE_DIR}/src/lights/env_map.cuh"
            "${CMAKE_SOURCE_DIR}/src/lights/light_bvh.cuh"
            "${CMAKE_SOURCE_DIR}/src/lights/light_eval.cuh"
            "${CMAKE_SOURCE_DIR}/src/lights/physical_sky.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/bsdf_eval.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/closure.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/closure_build.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/closure_dispatch.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/closure_eval.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/closure_sample.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/closure_types.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/hair_bsdf.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/layered_bsdf.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/material.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/medium_stack.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/microfacet.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/multiscatter_lut.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/p2_luts.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/sss.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/thin_film.cuh"
            "${CMAKE_SOURCE_DIR}/src/media/medium.cuh"
            "${CMAKE_SOURCE_DIR}/src/media/phase.cuh"
            "${CMAKE_SOURCE_DIR}/src/sampling/alias_table.cuh"
            "${CMAKE_SOURCE_DIR}/src/sampling/distributions.cuh"
            "${CMAKE_SOURCE_DIR}/src/sampling/sampler.cuh"
            "${CMAKE_SOURCE_DIR}/src/sampling/sobol_tables.cuh"
            "${CMAKE_SOURCE_DIR}/src/scene/device_scene_view.cuh"
            "${CMAKE_SOURCE_DIR}/src/scene/procedural_shader.cuh"
            "${CMAKE_SOURCE_DIR}/src/scene/texture_types.cuh"
            "${CMAKE_SOURCE_DIR}/src/spectral/rgb2spec_lut.cuh"
            "${CMAKE_SOURCE_DIR}/src/spectral/spectral_eval.cuh"
            "${CMAKE_SOURCE_DIR}/src/spectral/spectrum.cuh"
        COMMENT "Compiling OptiX PTX device programs (${_optix_ptx_arch})"
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${OPTIX_EMBED_SOURCE}"
        COMMAND "${MOMONGA_PYTHON_EXE}"
            "${CMAKE_SOURCE_DIR}/scripts/embed_binary.py"
            "${OPTIX_IR_FILE}"
            "${OPTIX_EMBED_SOURCE}"
            --symbol kOptixProgramsIR
            --ptx-max-version 8.5
            --ptx-strip-prefix "${CMAKE_SOURCE_DIR}"
            --ptx-strip-prefix "${CMAKE_BINARY_DIR}"
            --cpp-source
        DEPENDS
            "${OPTIX_IR_FILE}"
            "${CMAKE_SOURCE_DIR}/scripts/embed_binary.py"
        COMMENT "Embedding OptiX PTX into C++ source"
        VERBATIM
    )
    add_library(pbrt_optix_ir STATIC "${OPTIX_EMBED_SOURCE}")
    pbrt_configure_target(pbrt_optix_ir)
    list(APPEND PBRT_CORE_SOURCES
        src/accel/optix_backend.cpp
        src/denoise/optix_denoiser.cpp
    )
elseif(PBRT_REQUIRE_OPTIX)
    message(FATAL_ERROR "OptiX SDK headers missing at ${THIRD_PARTY_DIR}/optix/include/optix.h (set -DPBRT_REQUIRE_OPTIX=OFF only on non-OptiX hosts)")
endif()

add_library(pbrt_core STATIC ${PBRT_CORE_SOURCES})

target_link_libraries(pbrt_core PUBLIC
    pbrt_host
    oidn
    imgui
    glfw
    OpenGL::GL
)

if(WIN32)
    target_link_libraries(pbrt_core PUBLIC comdlg32)
endif()

if(PBRT_OPTIX_AVAILABLE)
    target_compile_definitions(pbrt_core PUBLIC PBRT_HAS_OPTIX=1)
    target_include_directories(pbrt_core SYSTEM PUBLIC "${THIRD_PARTY_DIR}/optix/include")
    target_include_directories(pbrt_core PRIVATE "${CMAKE_BINARY_DIR}/generated")
    target_link_libraries(pbrt_core PUBLIC CUDA::cuda_driver PRIVATE pbrt_optix_ir)
endif()

pbrt_configure_target(pbrt_core CUDA CRT_NO_WARNINGS)

# ---------------------------------------------------------------------------
# Main Executable
# ---------------------------------------------------------------------------
add_executable(momonga
    src/main.cpp
)
target_link_libraries(momonga PRIVATE pbrt_core)
pbrt_configure_target(momonga)

# ---------------------------------------------------------------------------
# Test Executables (Fast Host C++ Target + Complete CUDA/GPU Suite)
# ---------------------------------------------------------------------------
add_library(test_source_dir_lib STATIC
    tests/test_source_dir.cpp
)
target_include_directories(test_source_dir_lib PUBLIC "${CMAKE_SOURCE_DIR}/tests")
target_compile_definitions(test_source_dir_lib PRIVATE PBRT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
pbrt_configure_target(test_source_dir_lib)

add_library(test_host_lib STATIC
    tests/test_bsdf_host.cpp
    tests/test_closure_host.cpp
    tests/test_core_math_host.cpp
    tests/test_geometry_accel_host.cpp
    tests/test_subdiv_anim_host.cpp
    tests/test_lights_host.cpp
    tests/test_media_host.cpp
    tests/test_optics_passes_host.cpp
    tests/test_textures_host.cpp
    tests/test_textures_proc_host.cpp
    tests/test_p33_gltf_host.cpp
    tests/test_p33_pbrt_host.cpp
    tests/test_p33_mtlx_host.cpp
    tests/test_p33_usd_host.cpp
    tests/test_p33_mesh_formats_host.cpp
    tests/test_p42_color_io_host.cpp
    tests/test_p43_cli_viewport_host.cpp
)
target_include_directories(test_host_lib PUBLIC "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_host_lib PUBLIC pbrt_host test_source_dir_lib)
pbrt_configure_target(test_host_lib)

add_executable(test_host
    tests/test_host_main.cpp
)
target_link_libraries(test_host PRIVATE test_host_lib pbrt_host)
pbrt_configure_target(test_host)

add_executable(test_core
    tests/test_kernels.cu
    tests/test_kernels_special.cu
    tests/test_gpu_accel_optix.cpp
    tests/test_gpu_geometry_anim.cpp
    tests/test_gpu_media_motion.cpp
    tests/test_gpu_textures_proc.cpp
    tests/test_gpu_scene_loaders.cpp
    tests/test_gpu_sampling_bsdf.cpp
    tests/test_gpu_lights.cpp
    tests/test_gpu_volumetrics.cpp
    tests/test_gpu_optics.cpp
    tests/test_gpu_passes_sppm.cpp
    tests/test_gpu_post_cli.cpp
    tests/test_gpu_closures.cpp
    tests/test_gpu_closures_transport.cpp
    tests/test_core_main.cpp
)
target_include_directories(test_core PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_core PRIVATE pbrt_core test_source_dir_lib)
pbrt_configure_target(test_core CUDA)

if(WIN32)
    file(GLOB EMBREE_DLLS "${THIRD_PARTY_DIR}/embree/bin/*.dll")
    file(GLOB OIDN_DLLS "${THIRD_PARTY_DIR}/oidn/bin/*.dll")
    file(GLOB OCIO_DLLS "${THIRD_PARTY_DIR}/ocio/bin/*.dll")

    add_custom_target(copy_runtime_dlls
        COMMAND ${CMAKE_COMMAND} -E copy ${OIDN_DLLS} "${CMAKE_BINARY_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy ${EMBREE_DLLS} "${CMAKE_BINARY_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy ${OCIO_DLLS} "${CMAKE_BINARY_DIR}"
        COMMENT "Copying OIDN, Embree, and OpenColorIO runtime DLLs to build directory"
    )
    add_dependencies(momonga copy_runtime_dlls)
    add_dependencies(test_host copy_runtime_dlls)
    add_dependencies(test_core copy_runtime_dlls)
elseif(UNIX)
    set_target_properties(momonga test_host test_core PROPERTIES
        BUILD_RPATH "${_unix_rpath_dirs}"
    )
endif()

# ---------------------------------------------------------------------------
# CTest Registration
# ---------------------------------------------------------------------------
include(CTest)
enable_testing()

add_test(
    NAME test_host
    COMMAND $<TARGET_FILE:test_host>
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
    NAME test_core
    COMMAND $<TARGET_FILE:test_core>
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
add_test(
    NAME test_core_sanitizer_suite
    COMMAND $<TARGET_FILE:test_core> --sanitizer-suite
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_core test_core_sanitizer_suite PROPERTIES RUN_SERIAL TRUE)

# ---------------------------------------------------------------------------
# Lint Target
# ---------------------------------------------------------------------------
set(_clang_format_hints "")
if(WIN32)
    if(DEFINED ENV{ProgramFiles})
        file(TO_CMAKE_PATH "$ENV{ProgramFiles}" _pf_dir)
        file(GLOB _vs_llvm_dirs
            "${_pf_dir}/Microsoft Visual Studio/*/*/VC/Tools/Llvm/x64/bin"
            "${_pf_dir}/LLVM/bin"
        )
        list(APPEND _clang_format_hints ${_vs_llvm_dirs})
    endif()
    if(DEFINED ENV{ProgramFiles\(x86\)})
        file(TO_CMAKE_PATH "$ENV{ProgramFiles\(x86\)}" _pf86_dir)
        file(GLOB _vs_llvm_dirs86
            "${_pf86_dir}/Microsoft Visual Studio/*/*/VC/Tools/Llvm/x64/bin"
            "${_pf86_dir}/LLVM/bin"
        )
        list(APPEND _clang_format_hints ${_vs_llvm_dirs86})
    endif()
endif()
find_program(CLANG_FORMAT_EXE
    NAMES clang-format clang-format-19 clang-format-18 clang-format-17
    HINTS ${_clang_format_hints}
)
set(_lint_clang_format "${CLANG_FORMAT_EXE}")
if(NOT _lint_clang_format)
    set(_lint_clang_format "clang-format")
endif()

file(GLOB_RECURSE PROJECT_SOURCES
    "${CMAKE_SOURCE_DIR}/src/*.h"
    "${CMAKE_SOURCE_DIR}/src/*.hpp"
    "${CMAKE_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_SOURCE_DIR}/src/*.cuh"
    "${CMAKE_SOURCE_DIR}/src/*.cu"
    "${CMAKE_SOURCE_DIR}/tests/*.h"
    "${CMAKE_SOURCE_DIR}/tests/*.hpp"
    "${CMAKE_SOURCE_DIR}/tests/*.cpp"
    "${CMAKE_SOURCE_DIR}/tests/*.cu"
    "${CMAKE_SOURCE_DIR}/tests/*.cuh"
)

add_custom_target(lint
    COMMAND "${MOMONGA_PYTHON_EXE}" "${CMAKE_SOURCE_DIR}/scripts/check_gpu_rules.py"
        --root "${CMAKE_SOURCE_DIR}"
        --ptxas-exe "$<TARGET_FILE:momonga>"
        --require-ptxas
    COMMAND "${MOMONGA_PYTHON_EXE}" "${CMAKE_SOURCE_DIR}/scripts/audit_test_signal.py"
        --root "${CMAKE_SOURCE_DIR}"
        --fail-on-hazards
    COMMAND "${_lint_clang_format}" --dry-run --Werror ${PROJECT_SOURCES}
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Running GPU lint rules, full-binary ptxas check, test-signal audit, and clang-format"
)
