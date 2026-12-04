find_package(Threads REQUIRED)
find_package(GTest QUIET)

if (NOT TARGET GTest::gtest_main)
	set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
	set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
	add_subdirectory("${CMAKE_SOURCE_DIR}/PdeFiniteDifferenceSolver/submodules/imvis/submodules/googletest" "${CMAKE_BINARY_DIR}/googletest" EXCLUDE_FROM_ALL)
endif ()

create_test(
	NAME TuringModelTests
	SOURCES TuringModelTests.cpp
	DEPENDENCIES TuringPatternsLib
	SYSTEM_DEPENDENCIES GTest::gtest_main
)
