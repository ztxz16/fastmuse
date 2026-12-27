add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
if(PCRE MATCHES "static")
    add_compile_definitions(PCRE2_STATIC)
endif()
add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/bigobj;/arch:AVX2>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj,/utf-8,/Zc:preprocessor,/Zc:twoPhase-;--extended-lambda;--split-compile=4>")
