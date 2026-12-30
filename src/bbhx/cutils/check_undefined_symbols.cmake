# Fail the build if a compiled module needs a symbol that nothing supplies.
#
# Without this, such a module builds and then fails on import ("undefined symbol: ...").
# The linker flag -Wl,--no-undefined cannot do the job: a Python module leaves Python's own
# symbols undefined on purpose, because the interpreter supplies them.
#
# Usage, after linking, on Linux:
#   cmake -DLDD=<ldd> -DMODULE=<module.so> -P check_undefined_symbols.cmake

execute_process(
  COMMAND "${LDD}" -r "${MODULE}"
  OUTPUT_VARIABLE report
  ERROR_VARIABLE report_err)
string(APPEND report "\n${report_err}")

# A library that is missing on this machine would make all of its symbols look undefined.
if(report MATCHES "=> not found")
  message(WARNING "Symbols of ${MODULE} not checked: a library it needs was not found.\n${report}")
  return()
endif()

string(REGEX MATCHALL "undefined symbol: [^ \t\r\n]+" lines "${report}")
set(missing "")
foreach(line IN LISTS lines)
  string(REPLACE "undefined symbol: " "" symbol "${line}")
  if(NOT symbol MATCHES "^_?Py")
    list(APPEND missing "${symbol}")
  endif()
endforeach()

if(missing)
  list(REMOVE_DUPLICATES missing)
  list(JOIN missing "\n  " missing)
  # Remove the module, so that running the build again cannot skip this check.
  file(REMOVE "${MODULE}")
  message(FATAL_ERROR "${MODULE} needs symbols that nothing supplies:\n  ${missing}")
endif()
