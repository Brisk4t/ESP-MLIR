# lit test suite, run with `ninja check-ee`.

# Writes build/test/lit.site.cfg.py, which records build-specific paths
# (LLVM tools, this project's build dir) and then loads lit.cfg.py.
configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

# Built before the tests run. FileCheck, count and not come from the LLVM
# build.
set(EE_TEST_DEPENDS
  FileCheck count not
  ee-opt
  ee-translate
  ee-kernelgen
  )

add_lit_testsuite(check-ee "Running the ee compiler tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${EE_TEST_DEPENDS}
  )
