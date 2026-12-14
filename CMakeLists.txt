cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "86" CACHE STRING "CUDA SM architectures (e.g. 86 or 75;86;89;90;100)" FORCE)
endif()

project(momonga LANGUAGES C CXX CUDA)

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
    set(PBRT_CUDA_COMPILE_OPTIONS --ptxas-options=-v -Werror=cross-execution-space-call --expt-relaxed-constexpr -lineinfo -Xcompiler=/W4,/WX,/EHsc,/permissive-)
else()
    set(PBRT_CXX_COMPILE_OPTIONS -Wall -Wextra -Werror)
    set(PBRT_CUDA_COMPILE_OPTIONS --ptxas-options=-v -Werror=cross-execution-space-call --expt-relaxed-constexpr -lineinfo -Xcompiler=-Wall,-Wextra,-Werror)
endif()

set(THIRD_PARTY_DIR "${CMAKE_SOURCE_DIR}/third_party")

# ---------------------------------------------------------------------------
# GLFW 3.4
# ---------------------------------------------------------------------------
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${THIRD_PARTY_DIR}/glfw" "${CMAKE_BINARY_DIR}/_deps/glfw" EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------------------
# Dear ImGui v1.91.8
# ---------------------------------------------------------------------------
set(IMGUI_DIR "${THIRD_PARTY_DIR}/imgui")
add_library(imgui STATIC
    "${IMGUI_DIR}/imgui.cpp"
    "${IMGUI_DIR}/imgui_draw.cpp"
    "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp"
)
target_include_directories(imgui SYSTEM PUBLIC
    "${IMGUI_DIR}"
    "${IMGUI_DIR}/backends"
)
target_link_libraries(imgui PUBLIC glfw OpenGL::GL)
if(MSVC)
    target_compile_options(imgui PRIVATE /W0)
else()
    target_compile_options(imgui PRIVATE -w)
endif()

# ---------------------------------------------------------------------------
# libwebp v1.5.0 (decoder only)
# ---------------------------------------------------------------------------
set(WEBP_BUILD_ANIM_UTILS OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_CWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_DWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_GIF2WEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_IMG2WEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_VWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBPINFO OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBPMUX OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_EXTRAS OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_LIBWEBPMUX OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBP_JS OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_FUZZTEST OFF CACHE BOOL "" FORCE)
add_subdirectory("${THIRD_PARTY_DIR}/libwebp" "${CMAKE_BINARY_DIR}/_deps/libwebp" EXCLUDE_FROM_ALL)
foreach(_webp_tgt IN ITEMS webpdecoder webpdecode webpdspdecode webputilsdecode sharpyuv)
    if(TARGET ${_webp_tgt})
        if(MSVC)
            target_compile_options(${_webp_tgt} PRIVATE /W0)
        else()
            target_compile_options(${_webp_tgt} PRIVATE -w)
        endif()
    endif()
endforeach()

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
    PUBLIC
        BASISD_SUPPORT_KTX2=1
        BASISD_SUPPORT_KTX2_ZSTD=1
)
if(WIN32)
    target_compile_definitions(third_party_parsers PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
if(MSVC)
    target_compile_options(third_party_parsers PRIVATE /W0 /EHsc)
else()
    target_compile_options(third_party_parsers PRIVATE -w)
endif()

set(DRACO_TESTS OFF CACHE BOOL "" FORCE)
set(DRACO_UNITY_PLUGIN OFF CACHE BOOL "" FORCE)
set(DRACO_MAYA_PLUGIN OFF CACHE BOOL "" FORCE)
set(DRACO_WASM OFF CACHE BOOL "" FORCE)
set(DRACO_JS_GLUE OFF CACHE BOOL "" FORCE)
set(DRACO_TRANSCODER_SUPPORTED OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory("${THIRD_PARTY_DIR}/draco" "${CMAKE_BINARY_DIR}/_deps/draco" EXCLUDE_FROM_ALL)
foreach(_draco_tgt IN ITEMS
        draco draco_static draco_attributes draco_compression_attributes_dec
        draco_compression_attributes_enc draco_compression_attributes_pred_schemes_dec
        draco_compression_attributes_pred_schemes_enc draco_compression_bit_coders
        draco_compression_decode draco_compression_encode draco_compression_entropy
        draco_compression_mesh_dec draco_compression_mesh_enc
        draco_compression_point_cloud_dec draco_compression_point_cloud_enc
        draco_core draco_dec_config draco_enc_config draco_io draco_mesh
        draco_metadata draco_metadata_dec draco_metadata_enc draco_point_cloud
        draco_points_common)
    if(TARGET ${_draco_tgt})
        if(MSVC)
            target_compile_options(${_draco_tgt} PRIVATE /W0)
        else()
            target_compile_options(${_draco_tgt} PRIVATE -w)
        endif()
    endif()
endforeach()

set(LIGHTUSD_NATIVE_PRODUCT "next" CACHE STRING "" FORCE)
set(LIGHTUSD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LIGHTUSD_NEXT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LIGHTUSD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LIGHTUSD_NEXT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LIGHTUSD_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LIGHTUSD_NEXT_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LIGHTUSD_HARDENING OFF CACHE BOOL "" FORCE)
set(LIGHTUSD_WITH_USDOBJ OFF CACHE BOOL "" FORCE)
set(LIGHTUSD_NEXT_USE_PCH ON CACHE BOOL "" FORCE)
set(LIGHTUSD_CXX_EXCEPTIONS ON CACHE BOOL "" FORCE)
set(LIGHTUSD_CXX_RTTI ON CACHE BOOL "" FORCE)
add_subdirectory("${THIRD_PARTY_DIR}/lightusd" "${CMAKE_BINARY_DIR}/_deps/lightusd" EXCLUDE_FROM_ALL)
foreach(_lusd_tgt IN ITEMS lightusd_next lightusd_core_c)
    if(TARGET ${_lusd_tgt})
        get_target_property(_lusd_opts ${_lusd_tgt} COMPILE_OPTIONS)
        if(MSVC)
            if(_lusd_opts)
                list(REMOVE_ITEM _lusd_opts "/W4")
                set_target_properties(${_lusd_tgt} PROPERTIES COMPILE_OPTIONS "${_lusd_opts}")
            endif()
            target_compile_options(${_lusd_tgt} PRIVATE /w /bigobj)
        else()
            if(_lusd_opts)
                list(REMOVE_ITEM _lusd_opts "-Wall" "-Wextra" "-Wpedantic" "-Werror")
                set_target_properties(${_lusd_tgt} PROPERTIES COMPILE_OPTIONS "${_lusd_opts}")
            endif()
            target_compile_options(${_lusd_tgt} PRIVATE -w)
        endif()
    endif()
endforeach()

# ---------------------------------------------------------------------------
# OpenEXR v3.3.3 (OpenEXRCore + Imath + libdeflate) & OpenColorIO v2.4.2
# ---------------------------------------------------------------------------
set(IMATH_INSTALL OFF CACHE BOOL "" FORCE)
set(IMATH_INSTALL_PKG_CONFIG OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
add_subdirectory("${THIRD_PARTY_DIR}/imath" "${CMAKE_BINARY_DIR}/_deps/imath" EXCLUDE_FROM_ALL)

set(FETCHCONTENT_SOURCE_DIR_IMATH "${THIRD_PARTY_DIR}/imath" CACHE PATH "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_DEFLATE "${THIRD_PARTY_DIR}/libdeflate" CACHE PATH "" FORCE)
set(OPENEXR_FORCE_INTERNAL_DEFLATE ON CACHE BOOL "" FORCE)
set(OPENEXR_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(OPENEXR_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(OPENEXR_INSTALL OFF CACHE BOOL "" FORCE)
set(OPENEXR_INSTALL_TOOLS OFF CACHE BOOL "" FORCE)
set(OPENEXR_INSTALL_PKG_CONFIG OFF CACHE BOOL "" FORCE)
set(OPENEXR_TEST_LIBRARIES OFF CACHE BOOL "" FORCE)
set(OPENEXR_TEST_TOOLS OFF CACHE BOOL "" FORCE)
set(OPENEXR_TEST_PYTHON OFF CACHE BOOL "" FORCE)
add_subdirectory("${THIRD_PARTY_DIR}/openexr" "${CMAKE_BINARY_DIR}/_deps/openexr" EXCLUDE_FROM_ALL)
foreach(_exr_tgt IN ITEMS Imath OpenEXRCore OpenEXR OpenEXRUtil IlmThread Iex)
    if(TARGET ${_exr_tgt})
        if(MSVC)
            target_compile_options(${_exr_tgt} PRIVATE /w)
            get_target_property(_exr_iface_opts ${_exr_tgt} INTERFACE_COMPILE_OPTIONS)
            if(_exr_iface_opts)
                list(REMOVE_ITEM _exr_iface_opts "/EHsc" "/MP")
                set_target_properties(${_exr_tgt} PROPERTIES INTERFACE_COMPILE_OPTIONS "${_exr_iface_opts}")
            endif()
        else()
            target_compile_options(${_exr_tgt} PRIVATE -w)
        endif()
    endif()
endforeach()

# ---------------------------------------------------------------------------
# c-blosc v1.21.7 (static; BloscLZ + LZ4 + Zlib, Zstd off to avoid basisu symbol clash)
# ---------------------------------------------------------------------------
set(BUILD_STATIC ON CACHE BOOL "" FORCE)
set(BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_FUZZERS OFF CACHE BOOL "" FORCE)
set(BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(BLOSC_INSTALL OFF CACHE BOOL "" FORCE)
set(DEACTIVATE_SNAPPY ON CACHE BOOL "" FORCE)
set(DEACTIVATE_ZSTD ON CACHE BOOL "" FORCE)
set(PREFER_EXTERNAL_LZ4 OFF CACHE BOOL "" FORCE)
set(PREFER_EXTERNAL_ZLIB OFF CACHE BOOL "" FORCE)
add_subdirectory("${THIRD_PARTY_DIR}/c-blosc" "${CMAKE_BINARY_DIR}/_deps/c-blosc" EXCLUDE_FROM_ALL)
if(TARGET blosc_static)
    if(MSVC)
        target_compile_options(blosc_static PRIVATE /w)
    else()
        target_compile_options(blosc_static PRIVATE -w)
    endif()
    set_target_properties(blosc_static PROPERTIES
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "$<TARGET_PROPERTY:blosc_static,INTERFACE_INCLUDE_DIRECTORIES>"
    )
endif()

# ---------------------------------------------------------------------------
# libtiff v4.7.2 (static; reuse c-blosc's bundled zlib-1.3.1 for Deflate)
# ---------------------------------------------------------------------------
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
set(tiff-static ON CACHE BOOL "" FORCE)
set(tiff-tools OFF CACHE BOOL "" FORCE)
set(tiff-tests OFF CACHE BOOL "" FORCE)
set(tiff-contrib OFF CACHE BOOL "" FORCE)
set(tiff-docs OFF CACHE BOOL "" FORCE)
set(tiff-install OFF CACHE BOOL "" FORCE)
set(tiff-cxx OFF CACHE BOOL "" FORCE)
set(tiff-opengl OFF CACHE BOOL "" FORCE)
set(zlib ON CACHE BOOL "" FORCE)
set(libdeflate OFF CACHE BOOL "" FORCE)
set(pixarlog OFF CACHE BOOL "" FORCE)
set(jpeg OFF CACHE BOOL "" FORCE)
set(old-jpeg OFF CACHE BOOL "" FORCE)
set(jpeg12 OFF CACHE BOOL "" FORCE)
set(jbig OFF CACHE BOOL "" FORCE)
set(lerc OFF CACHE BOOL "" FORCE)
set(lzma OFF CACHE BOOL "" FORCE)
set(zstd OFF CACHE BOOL "" FORCE)
set(webp OFF CACHE BOOL "" FORCE)
if(MSVC)
    set(C_FLAG_W3 FALSE CACHE INTERNAL "" FORCE)
endif()
add_subdirectory("${THIRD_PARTY_DIR}/libtiff" "${CMAKE_BINARY_DIR}/_deps/libtiff" EXCLUDE_FROM_ALL)
foreach(_tiff_tgt IN ITEMS tiff tiff_port)
    if(TARGET ${_tiff_tgt})
        get_target_property(_tiff_type ${_tiff_tgt} TYPE)
        if(NOT _tiff_type STREQUAL "INTERFACE_LIBRARY")
            if(MSVC)
                target_compile_options(${_tiff_tgt} PRIVATE /w)
            else()
                target_compile_options(${_tiff_tgt} PRIVATE -w)
            endif()
        endif()
    endif()
endforeach()
if(TARGET tiff)
    set_target_properties(tiff PROPERTIES
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "$<TARGET_PROPERTY:tiff,INTERFACE_INCLUDE_DIRECTORIES>"
    )
endif()

set(_unix_rpath_dirs "")
if(WIN32)
    add_library(ocio SHARED IMPORTED)
    set_target_properties(ocio PROPERTIES
        IMPORTED_IMPLIB "${THIRD_PARTY_DIR}/ocio/lib/OpenColorIO.lib"
        IMPORTED_LOCATION "${THIRD_PARTY_DIR}/ocio/bin/OpenColorIO_2_4.dll"
        INTERFACE_INCLUDE_DIRECTORIES "${THIRD_PARTY_DIR}/ocio/include"
    )

    add_library(embree4 SHARED IMPORTED)
    set_target_properties(embree4 PROPERTIES
        IMPORTED_IMPLIB "${THIRD_PARTY_DIR}/embree/lib/embree4.lib"
        IMPORTED_LOCATION "${THIRD_PARTY_DIR}/embree/bin/embree4.dll"
        INTERFACE_INCLUDE_DIRECTORIES "${THIRD_PARTY_DIR}/embree/include"
    )

    add_library(oidn SHARED IMPORTED)
    set_target_properties(oidn PROPERTIES
        IMPORTED_IMPLIB "${THIRD_PARTY_DIR}/oidn/lib/OpenImageDenoise.lib"
        IMPORTED_LOCATION "${THIRD_PARTY_DIR}/oidn/bin/OpenImageDenoise.dll"
        INTERFACE_INCLUDE_DIRECTORIES "${THIRD_PARTY_DIR}/oidn/include"
    )
else()
    file(GLOB _tp_unix_lib_dirs
        "${THIRD_PARTY_DIR}/*/lib"
        "${THIRD_PARTY_DIR}/*/lib64"
    )

    find_library(OCIO_LIBRARY
        NAMES OpenColorIO libOpenColorIO.so libOpenColorIO.so.2.4
        HINTS "${THIRD_PARTY_DIR}/ocio/lib" "${THIRD_PARTY_DIR}/ocio/lib64" ${_tp_unix_lib_dirs}
    )
    find_path(OCIO_INCLUDE_DIR
        NAMES OpenColorIO/OpenColorIO.h
        HINTS "${THIRD_PARTY_DIR}/ocio/include"
    )
    if(NOT OCIO_LIBRARY)
        message(FATAL_ERROR "libOpenColorIO.so not found; run scripts/fetch_deps.py or install OpenColorIO")
    endif()
    add_library(ocio SHARED IMPORTED)
    set_target_properties(ocio PROPERTIES IMPORTED_LOCATION "${OCIO_LIBRARY}")
    if(OCIO_INCLUDE_DIR)
        set_target_properties(ocio PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${OCIO_INCLUDE_DIR}")
    endif()
    get_filename_component(_ocio_lib_dir "${OCIO_LIBRARY}" DIRECTORY)

    find_library(EMBREE4_LIBRARY
        NAMES embree4 libembree4.so
        HINTS "${THIRD_PARTY_DIR}/embree/lib" "${THIRD_PARTY_DIR}/embree/lib64" ${_tp_unix_lib_dirs}
    )
    find_path(EMBREE4_INCLUDE_DIR
        NAMES embree4/rtcore.h
        HINTS "${THIRD_PARTY_DIR}/embree/include"
    )
    if(NOT EMBREE4_LIBRARY)
        message(FATAL_ERROR "libembree4.so not found; run scripts/fetch_deps.py or install Embree 4")
    endif()
    add_library(embree4 SHARED IMPORTED)
    set_target_properties(embree4 PROPERTIES IMPORTED_LOCATION "${EMBREE4_LIBRARY}")
    if(EMBREE4_INCLUDE_DIR)
        set_target_properties(embree4 PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${EMBREE4_INCLUDE_DIR}")
    endif()
    get_filename_component(_embree_lib_dir "${EMBREE4_LIBRARY}" DIRECTORY)

    find_library(OIDN_LIBRARY
        NAMES OpenImageDenoise libOpenImageDenoise.so
        HINTS "${THIRD_PARTY_DIR}/oidn/lib" "${THIRD_PARTY_DIR}/oidn/lib64" ${_tp_unix_lib_dirs}
    )
    find_path(OIDN_INCLUDE_DIR
        NAMES OpenImageDenoise/oidn.hpp
        HINTS "${THIRD_PARTY_DIR}/oidn/include"
    )
    if(NOT OIDN_LIBRARY)
        message(FATAL_ERROR "libOpenImageDenoise.so not found; run scripts/fetch_deps.py or install OIDN 2.3")
    endif()
    add_library(oidn SHARED IMPORTED)
    set_target_properties(oidn PROPERTIES IMPORTED_LOCATION "${OIDN_LIBRARY}")
    if(OIDN_INCLUDE_DIR)
        set_target_properties(oidn PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${OIDN_INCLUDE_DIR}")
    endif()
    get_filename_component(_oidn_lib_dir "${OIDN_LIBRARY}" DIRECTORY)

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
if(WIN32)
    target_compile_definitions(pbrt_host PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
endif()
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
target_compile_options(pbrt_host PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${PBRT_CXX_COMPILE_OPTIONS}>
)

# ---------------------------------------------------------------------------
# Core Engine Library (GPU Wavefront Kernels, OptiX, OIDN, Preview)
# ---------------------------------------------------------------------------
set(PBRT_CORE_SOURCES
    src/accel/gpu_bvh.cu
    src/accel/gpu_skinning.cu
    src/scene/scene.cpp
    src/denoise/denoiser.cpp
    src/denoise/oidn_denoiser.cpp
    src/display/file_dialog.cpp
    src/display/preview_window.cpp
    src/gpu/wavefront_integrator.cpp
    src/gpu/wavefront_trace.cu
    src/gpu/wavefront_shade.cu
    src/gpu/wavefront_special.cu
    src/gpu/wavefront_restir.cu
    src/gpu/wavefront_sppm.cu
    src/gpu/wavefront_post.cu
)

option(PBRT_REQUIRE_OPTIX "Fail CMake configure if OptiX SDK headers are missing" ON)
set(PBRT_OPTIX_PTX_ARCH "" CACHE STRING "OptiX PTX virtual arch (e.g. compute_75, compute_86, compute_89, compute_90, compute_100); defaults to lowest arch in CMAKE_CUDA_ARCHITECTURES")
set(PBRT_OPTIX_AVAILABLE OFF)
if(EXISTS "${THIRD_PARTY_DIR}/optix/include/optix.h")
    set(PBRT_OPTIX_AVAILABLE ON)
    set(OPTIX_IR_FILE "${CMAKE_BINARY_DIR}/optix_programs.ptx")
    set(OPTIX_EMBED_HEADER "${CMAKE_BINARY_DIR}/generated/optix_programs_embedded.hpp")
    set(OPTIX_PROGRAM_SRC "${CMAKE_SOURCE_DIR}/src/accel/optix_programs.cu")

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
            "${CMAKE_SOURCE_DIR}/src/accel/device_geometry_store.hpp"
            "${CMAKE_SOURCE_DIR}/src/accel/embree_bvh_builder.hpp"
            "${CMAKE_SOURCE_DIR}/src/accel/extra_primitives.cuh"
            "${CMAKE_SOURCE_DIR}/src/accel/intersect_backend.hpp"
            "${CMAKE_SOURCE_DIR}/src/accel/optix_backend.hpp"
            "${CMAKE_SOURCE_DIR}/src/accel/optix_launch_params.cuh"
            "${CMAKE_SOURCE_DIR}/src/camera/gpu_camera.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/cuda_check.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/device_buffer.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/interval.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/math.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/quaternion.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/ray_differential.cuh"
            "${CMAKE_SOURCE_DIR}/src/core/transform.hpp"
            "${CMAKE_SOURCE_DIR}/src/gpu/pass_resources.cuh"
            "${CMAKE_SOURCE_DIR}/src/gpu/sppm.cuh"
            "${CMAKE_SOURCE_DIR}/src/gpu/wavefront_hit_shade.cuh"
            "${CMAKE_SOURCE_DIR}/src/gpu/wavefront_queues.cuh"
            "${CMAKE_SOURCE_DIR}/src/lights/env_map.cuh"
            "${CMAKE_SOURCE_DIR}/src/lights/env_map.hpp"
            "${CMAKE_SOURCE_DIR}/src/lights/light_bvh.cuh"
            "${CMAKE_SOURCE_DIR}/src/lights/light_bvh_builder.hpp"
            "${CMAKE_SOURCE_DIR}/src/lights/light_eval.cuh"
            "${CMAKE_SOURCE_DIR}/src/lights/physical_sky.cuh"
            "${CMAKE_SOURCE_DIR}/src/lights/physical_sky.hpp"
            "${CMAKE_SOURCE_DIR}/src/materials/bsdf_eval.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/hair_bsdf.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/layered_bsdf.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/material.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/medium_stack.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/microfacet.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/multiscatter_lut.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/p2_luts.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/sss.cuh"
            "${CMAKE_SOURCE_DIR}/src/materials/thin_film.cuh"
            "${CMAKE_SOURCE_DIR}/src/media/equiangular.cuh"
            "${CMAKE_SOURCE_DIR}/src/media/medium.cuh"
            "${CMAKE_SOURCE_DIR}/src/media/phase.cuh"
            "${CMAKE_SOURCE_DIR}/src/media/volume_grid.hpp"
            "${CMAKE_SOURCE_DIR}/src/sampling/alias_table.cuh"
            "${CMAKE_SOURCE_DIR}/src/sampling/distributions.cuh"
            "${CMAKE_SOURCE_DIR}/src/sampling/sampler.cuh"
            "${CMAKE_SOURCE_DIR}/src/sampling/sobol_tables.cuh"
            "${CMAKE_SOURCE_DIR}/src/scene/animation.hpp"
            "${CMAKE_SOURCE_DIR}/src/scene/procedural_shader.cuh"
            "${CMAKE_SOURCE_DIR}/src/scene/scene.hpp"
            "${CMAKE_SOURCE_DIR}/src/scene/texture.hpp"
            "${CMAKE_SOURCE_DIR}/src/spectral/rgb2spec_lut.cuh"
            "${CMAKE_SOURCE_DIR}/src/spectral/spectral_eval.cuh"
            "${CMAKE_SOURCE_DIR}/src/spectral/spectrum.cuh"
        COMMENT "Compiling OptiX PTX device programs (${_optix_ptx_arch})"
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${OPTIX_EMBED_HEADER}"
        COMMAND "${MOMONGA_PYTHON_EXE}"
            "${CMAKE_SOURCE_DIR}/scripts/embed_binary.py"
            "${OPTIX_IR_FILE}"
            "${OPTIX_EMBED_HEADER}"
            --symbol kOptixProgramsIR
            --ptx-max-version 8.5
        DEPENDS
            "${OPTIX_IR_FILE}"
            "${CMAKE_SOURCE_DIR}/scripts/embed_binary.py"
        COMMENT "Embedding OptiX PTX into C++ header"
        VERBATIM
    )
    list(APPEND PBRT_CORE_SOURCES
        src/accel/optix_backend.cpp
        src/denoise/optix_denoiser.cpp
        "${OPTIX_EMBED_HEADER}"
    )
elseif(PBRT_REQUIRE_OPTIX)
    message(FATAL_ERROR "OptiX SDK headers missing at ${THIRD_PARTY_DIR}/optix/include/optix.h (set -DPBRT_REQUIRE_OPTIX=OFF only on non-OptiX hosts)")
endif()

add_library(pbrt_core STATIC ${PBRT_CORE_SOURCES})

if(WIN32)
    target_compile_definitions(pbrt_core PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
endif()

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
    target_link_libraries(pbrt_core PUBLIC CUDA::cuda_driver)
endif()

target_compile_options(pbrt_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${PBRT_CXX_COMPILE_OPTIONS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${PBRT_CUDA_COMPILE_OPTIONS}>
)

# ---------------------------------------------------------------------------
# Main Executable
# ---------------------------------------------------------------------------
add_executable(momonga
    src/main.cpp
)
if(WIN32)
    target_compile_definitions(momonga PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_link_libraries(momonga PRIVATE pbrt_core)
target_compile_options(momonga PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${PBRT_CXX_COMPILE_OPTIONS}>
)

# ---------------------------------------------------------------------------
# Test Executables (Fast Host C++ Target + Complete CUDA/GPU Suite)
# ---------------------------------------------------------------------------
add_library(test_host_lib STATIC
    tests/test_bsdf_host.cpp
    tests/test_math_loaders_host.cpp
    tests/test_p33_gltf_host.cpp
    tests/test_p33_pbrt_host.cpp
    tests/test_p33_mtlx_host.cpp
    tests/test_p33_usd_host.cpp
    tests/test_p33_mesh_formats_host.cpp
    tests/test_p42_color_io_host.cpp
    tests/test_p43_cli_viewport_host.cpp
)
target_include_directories(test_host_lib PUBLIC "${CMAKE_SOURCE_DIR}/tests")
target_compile_definitions(test_host_lib PRIVATE
    PBRT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
if(WIN32)
    target_compile_definitions(test_host_lib PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_link_libraries(test_host_lib PUBLIC pbrt_host)
target_compile_options(test_host_lib PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${PBRT_CXX_COMPILE_OPTIONS}>
)

add_executable(test_host
    tests/test_host_main.cpp
)
target_compile_definitions(test_host PRIVATE PBRT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
if(WIN32)
    target_compile_definitions(test_host PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_link_libraries(test_host PRIVATE test_host_lib pbrt_host)
target_compile_options(test_host PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${PBRT_CXX_COMPILE_OPTIONS}>
)

add_executable(test_core
    tests/test_kernels.cu
    tests/test_gpu_scene_accel.cpp
    tests/test_gpu_integrators.cpp
    tests/test_core_main.cpp
)
target_include_directories(test_core PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_compile_definitions(test_core PRIVATE PBRT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
if(WIN32)
    target_compile_definitions(test_core PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_link_libraries(test_core PRIVATE pbrt_core)
target_compile_options(test_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${PBRT_CXX_COMPILE_OPTIONS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${PBRT_CUDA_COMPILE_OPTIONS}>
)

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
