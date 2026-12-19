cmake_minimum_required(VERSION 3.16)
project(videostab LANGUAGES CXX)

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc video videoio calib3d)
find_package(Threads REQUIRED)
find_package(PkgConfig QUIET)

add_library(videostab-common STATIC src/common.cpp)
target_compile_features(videostab-common PUBLIC cxx_std_17)
target_include_directories(videostab-common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(videostab-common PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(videostab-common PUBLIC ${OpenCV_LIBS})

add_executable(videostab src/main.cpp)
target_compile_features(videostab PRIVATE cxx_std_17)
target_link_libraries(videostab PRIVATE videostab-common)

include(CTest)
if(BUILD_TESTING)
    add_executable(motion-test tests/motion_test.cpp)
    target_compile_features(motion-test PRIVATE cxx_std_17)
    target_include_directories(motion-test PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(motion-test PRIVATE ${OpenCV_LIBS})
    add_test(NAME motion-test COMMAND motion-test)
    add_test(NAME run-all-test COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_all_test.sh)
endif()

if(PkgConfig_FOUND)
    pkg_check_modules(GTK3 QUIET IMPORTED_TARGET gtk+-3.0)
    pkg_check_modules(GSTREAMER QUIET IMPORTED_TARGET gstreamer-1.0)
endif()

if(GTK3_FOUND AND GSTREAMER_FOUND)
    add_executable(videostab-gui src/gui.cpp)
    target_compile_features(videostab-gui PRIVATE cxx_std_17)
    target_link_libraries(
        videostab-gui PRIVATE videostab-common PkgConfig::GTK3
                              PkgConfig::GSTREAMER Threads::Threads)
    if(BUILD_TESTING)
        add_executable(gui-test tests/gui_test.cpp)
        target_compile_features(gui-test PRIVATE cxx_std_17)
        target_link_libraries(
            gui-test PRIVATE videostab-common PkgConfig::GTK3
                             PkgConfig::GSTREAMER Threads::Threads)
        add_test(NAME gui-test COMMAND gui-test)
        set_tests_properties(gui-test PROPERTIES SKIP_RETURN_CODE 77)
    endif()
else()
    message(STATUS "GTK3 or GStreamer not found; building the CLI only (install libgtk-3-dev and libgstreamer1.0-dev to enable the GUI)")
endif()
