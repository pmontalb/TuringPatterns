include_guard()

cmake_minimum_required(VERSION 3.28)
project(TuringPatterns VERSION 2.0.0 LANGUAGES C CXX)

if (LANGUAGES_USE_CUDA)
	set(_tp_default_cuda ON)
else ()
	set(_tp_default_cuda OFF)
endif ()

option(TP_USE_CUDA "Enable CUDA backend via PdeFiniteDifferenceSolver" ${_tp_default_cuda})
option(TP_BUILD_VIEWER "Build interactive ImVis TuringViewer application" ON)

if (TP_USE_CUDA)
	set(LANGUAGES_USE_CUDA ON)
	set(PDE_USE_CUDA ON CACHE BOOL "" FORCE)
else ()
	set(PDE_USE_CUDA OFF CACHE BOOL "" FORCE)
endif ()

set(PDE_USE_IMVIS ${TP_BUILD_VIEWER} CACHE BOOL "" FORCE)
set(PDE_BUILD_APPS OFF CACHE BOOL "" FORCE)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/All.cmake)

add_subdirectory(submodules/PdeFiniteDifferenceSolver EXCLUDE_FROM_ALL)

add_library(TuringPatternsLib INTERFACE)
target_include_directories(TuringPatternsLib INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(TuringPatternsLib INTERFACE PdeSolver)

if (TP_USE_CUDA)
	create_cuda_library(
		NAME TuringPatternsCudaKernels
		SOURCES
			TuringPatterns/Kernels/Device/ReactionKernels.cu
		DEPENDENCIES
			PUBLIC PdeSolver
		PUBLIC_INCLUDE_DIRECTORIES
			${CMAKE_CURRENT_SOURCE_DIR}
	)
	target_compile_definitions(TuringPatternsLib INTERFACE TP_USE_CUDA=1)
	target_link_libraries(TuringPatternsLib INTERFACE TuringPatternsCudaKernels)
endif ()

if (TP_BUILD_VIEWER AND TARGET ImVis)
	create_executable(
		NAME TuringViewer
		SOURCES
			apps/TuringViewer/Main.cpp
		DEPENDENCIES
			PRIVATE TuringPatternsLib ImVis
	)
endif ()

if (PROJECT_IS_TOP_LEVEL AND CMAKE_TESTING_ENABLED)
	add_subdirectory(test/unit)
endif ()
