#!/bin/bash
# Copyright 2026 oruponu
# SPDX-License-Identifier: MIT
#
# Checks a Windows DLL for the package: the machine type in its PE header
# must be the given machine, and the DLL names in its import tables, normal
# and delay-load, may be only kernel32.dll, ntdll.dll, api-ms-win-core-* and
# the Universal CRT, so that it imports no VC++ runtime, libunwind.dll, or
# other DLL that a machine with only .NET may lack. It does not see DLLs
# loaded at run time with LoadLibrary or the dependencies of the imported
# DLLs. The imports do not show which toolchain built the DLL, so an MSVC DLL
# that imports only these passes.
#
# Usage: check-dll-imports.sh <dll> <x64|arm64>
# LLVM_READOBJ names the llvm-readobj to use (default: llvm-readobj on PATH).
# llvm-readobj fails on a file it cannot read, and so does this script. It
# does not notice a file cut short after the data it reads, so the script
# also checks that the file holds all of its sections.

set -euo pipefail

#######################################
# Fails the DLL on a surprise in the llvm-readobj output.
# Globals:
#   dll
# Arguments:
#   What is wrong with the output.
# Outputs:
#   Writes the error to stderr.
# Returns:
#   Does not return; exits with status 1.
#######################################
fail_parse() {
  echo "${dll}: $1 in llvm-readobj output" >&2
  exit 1
}

#######################################
# Ends the section being parsed, if any: it must have given both fields, and
# its data extends the end of the section data.
# Globals:
#   in_section
#   raw
#   pointer
#   end
#   count
# Arguments:
#   None
#######################################
end_section() {
  if (( in_section == 1 )); then
    if [[ -z "${raw}" || -z "${pointer}" ]]; then
      fail_parse "section $((count + 1)) lacks RawDataSize or PointerToRawData"
    fi
    if (( pointer + raw > end )); then
      end=$((pointer + raw))
    fi
    count=$((count + 1))
  fi
  in_section=0
  raw=''
  pointer=''
}

#######################################
# Fails the DLL unless a field of the llvm-readobj output is a hex number or
# a decimal one without a leading zero, which bash would read as octal.
# Arguments:
#   The value of the field.
#   The name of the field.
#######################################
number() {
  [[ $1 =~ ^(0|[1-9][0-9]*|0x[0-9A-Fa-f]+)$ ]] \
    || fail_parse "$2 '$1' is not a number"
}

#######################################
# Checks the DLL's machine, its size against its sections, and its imports.
# Globals:
#   LLVM_READOBJ
# Arguments:
#   The DLL to check.
#   The machine it must be built for: x64 or arm64.
# Outputs:
#   Writes the machine and the imports to stdout, and problems to stderr.
# Returns:
#   Exits with 0 if the DLL passes, 1 if it fails, 2 on wrong arguments.
#######################################
main() {
  if (( $# != 2 )); then
    echo "usage: $0 <dll> <x64|arm64>" >&2
    exit 2
  fi
  local dll=$1
  local expected
  case "$2" in
    x64) expected=IMAGE_FILE_MACHINE_AMD64 ;;
    arm64) expected=IMAGE_FILE_MACHINE_ARM64 ;;
    *)
      echo "unknown machine: $2" >&2
      exit 2
      ;;
  esac
  local readobj=${LLVM_READOBJ:-llvm-readobj}

  local headers machine section_count imports sections
  headers=$("${readobj}" --file-headers "${dll}")
  machine=$(sed -n 's/^  Machine: \([A-Z0-9_]*\) .*/\1/p' <<< "${headers}")
  section_count=$(sed -n 's/^  SectionCount: \([0-9][0-9]*\)$/\1/p' \
    <<< "${headers}")
  imports=$("${readobj}" --coff-imports "${dll}" | sed -n 's/^  Name: //p')
  sections=$("${readobj}" --sections "${dll}")
  echo "${dll}: ${machine}"
  printf '%s\n' "${imports}"

  local status=0
  if [[ "${machine}" != "${expected}" ]]; then
    echo "${dll}: machine '${machine}', expected ${expected}" >&2
    status=1
  fi

  # The size check is only as good as this parse, so any surprise in the
  # output fails the DLL: each "Section {" block must give exactly one
  # RawDataSize and then one PointerToRawData, and every section the file
  # header counts must be parsed.
  if [[ -z "${section_count}" ]]; then
    fail_parse "no SectionCount"
  fi
  local end=0 count=0 in_section=0 raw='' pointer='' key value
  # value takes the rest of the line, so extra words make it fail below.
  while read -r key value; do
    case "${key}" in
      Section)
        [[ "${value}" == '{' ]] \
          || fail_parse "'Section ${value}' instead of 'Section {'"
        end_section
        in_section=1
        ;;
      RawDataSize:)
        (( in_section == 1 )) || fail_parse "RawDataSize outside a section"
        [[ -z "${raw}" ]] || fail_parse "a repeated RawDataSize"
        number "${value}" RawDataSize
        raw=$((value))
        ;;
      PointerToRawData:)
        (( in_section == 1 )) \
          || fail_parse "PointerToRawData outside a section"
        [[ -n "${raw}" ]] || fail_parse "PointerToRawData without RawDataSize"
        [[ -z "${pointer}" ]] || fail_parse "a repeated PointerToRawData"
        number "${value}" PointerToRawData
        pointer=$((value))
        ;;
    esac
  done <<< "${sections}"
  end_section
  if (( count != section_count )); then
    fail_parse "${count} sections parsed, but SectionCount is ${section_count}"
  fi
  if (( count == 0 )); then
    fail_parse "no sections"
  fi
  local size
  size=$(wc -c < "${dll}")
  if (( size < end )); then
    echo "${dll}: ${size} bytes, but its sections end at byte ${end}" >&2
    status=1
  fi

  local crt=0 name
  while IFS= read -r name; do
    case "${name,,}" in
      kernel32.dll | ntdll.dll | api-ms-win-core-*) ;;
      api-ms-win-crt-*) crt=1 ;;
      *)
        echo "${dll}: not allowed: '${name}'" >&2
        status=1
        ;;
    esac
  done <<< "${imports}"
  if (( crt == 0 )); then
    echo "${dll}: imports no api-ms-win-crt- DLL" >&2
    status=1
  fi
  exit "${status}"
}

main "$@"
