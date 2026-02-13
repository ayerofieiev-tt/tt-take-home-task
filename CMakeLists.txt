cmake_minimum_required(VERSION 3.22...3.30)
project(tt_take_home_task)

add_executable(tt_add_tiles src/main.cpp)

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()

target_link_libraries(tt_add_tiles PUBLIC TT::Metalium)
