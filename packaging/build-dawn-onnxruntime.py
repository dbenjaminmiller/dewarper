#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pinned_sources as pinned  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / 'packaging/dawn-onnxruntime/patches'

ONNXRUNTIME_VERSION = '1.31.0'
DAWN_VERSION = 'v20260916.214021'
SOURCES = {
    'onnxruntime': (
        f'https://github.com/microsoft/onnxruntime/archive/refs/tags/v{ONNXRUNTIME_VERSION}.tar.gz',
        f'onnxruntime-{ONNXRUNTIME_VERSION}.tar.gz',
        'a7e84230b5d509e48fbd6b73c2453a56345ccb22da34a46dac1f0cb4a2d6507b', 'MIT'),
    'dawn': (
        f'https://github.com/google/dawn/archive/refs/tags/{DAWN_VERSION}.zip',
        f'dawn-{DAWN_VERSION}.zip',
        '507949fd45d7ca0cfc672617fd1e06ee02ce23c4f32856b342c48133e71d682e', 'BSD-3-Clause'),
    'spirv-headers': (
        'https://github.com/KhronosGroup/SPIRV-Headers/archive/'
        '04fd3caa1e8267e4d95c806cad901181728e1006.tar.gz',
        'SPIRV-Headers-04fd3caa1e8267e4d95c806cad901181728e1006.tar.gz',
        '392f4801409aad9c4f1b77745f179952fd6264e4c8bd0fc1bc45dfa6807bf6d0', 'MIT (Khronos)'),
    'spirv-tools': (
        'https://github.com/KhronosGroup/SPIRV-Tools/archive/'
        '25318da789b94854908a15b4c718145e4e63fc87.tar.gz',
        'SPIRV-Tools-25318da789b94854908a15b4c718145e4e63fc87.tar.gz',
        'dd0f42179f4cb339ff116f4f225f8388feeedd1ad6d250620ebc4845822e9997', 'Apache-2.0'),
    'vulkan-headers': (
        'https://github.com/KhronosGroup/Vulkan-Headers/archive/'
        'ee2ec5fd83dafce291024683b50dc89219333076.tar.gz',
        'Vulkan-Headers-ee2ec5fd83dafce291024683b50dc89219333076.tar.gz',
        'df7a152381a7fdaf98e36de7716b8d6d6ead776764bc76d1a1aef9049d1bca89',
        'Apache-2.0 OR MIT'),
    'vulkan-utility-libraries': (
        'https://github.com/KhronosGroup/Vulkan-Utility-Libraries/archive/'
        '930a38bce146cf85c5bd7cb00fa33a66c640c0c6.tar.gz',
        'Vulkan-Utility-Libraries-930a38bce146cf85c5bd7cb00fa33a66c640c0c6.tar.gz',
        '6d1f6fa01e756c0a3bf4e902e80c43b01aa77c8887ff252daa04425d2c0340bf', 'Apache-2.0'),
    'jinja2': (
        'https://files.pythonhosted.org/packages/df/bf/'
        'f7da0350254c0ed7c72f3e33cef02e048281fec7ecec5f032d4aac52226b/jinja2-3.1.6.tar.gz',
        'jinja2-3.1.6.tar.gz',
        '0137fb05990d35f1275a587e9aee6d56da821fc83491a0fb838183be43f66d6d', 'BSD-3-Clause'),
    'markupsafe': (
        'https://files.pythonhosted.org/packages/b2/97/'
        '5d42485e71dfc078108a86d6de8fa46db44a1a9295e89c5d6d4a06e23a62/markupsafe-3.0.2.tar.gz',
        'markupsafe-3.0.2.tar.gz',
        'ee55d3edf80167e48ea11a923c7386f4669df67d7994554387f84e7d8b0a2bf0', 'BSD-3-Clause'),
    'uasm': (
        'https://github.com/Terraspace/UASM/archive/refs/tags/v2.57r.tar.gz',
        'UASM-v2.57r.tar.gz',
        '09fa69445f2af47551e82819d024e6b4b629fcfd47af4a22ccffbf37714230e5',
        'Sybase Open Watcom Public License 1.0 (a build tool, not shipped)'),
}
UASM_SOURCES = '''main.c apiemu.c orgfixup.c assemble.c assume.c atofloat.c backptch.c bin.c
    branch.c cmdline.c codegen.c codegenv2.c coff.c condasm.c context.c cpumodel.c data.c dbgcv.c
    directiv.c elf.c end.c equate.c errmsg.c expans.c expreval.c extern.c fastpass.c fixup.c
    fpfixup.c hll.c input.c invoke.c label.c linnum.c listing.c loop.c lqueue.c ltype.c macho64.c
    macro.c macrolib.c mangle.c memalloc.c msgtext.c omf.c omffixup.c omfint.c option.c parser.c
    posndir.c preproc.c proc.c queue.c reswords.c safeseh.c segment.c simd.c simsegm.c string.c
    symbols.c tbyte.c pseudoFilter.c tokenize.c types.c'''.split()
PROTOC = {
    'macos': ('https://github.com/protocolbuffers/protobuf/releases/download/v33.6/'
              'protoc-33.6-osx-universal_binary.zip',
              '988cbd03f38013ee833c6a12544a965739345924735d45fc2f0ba96c5973fce6'),
    'linux-arm64': ('https://github.com/protocolbuffers/protobuf/releases/download/v33.6/'
                    'protoc-33.6-linux-aarch_64.zip',
                    '4016cd2ad24c6a2405332a2ef7e04b719240e40d811587c6a1c4bbe514cd668c'),
    'linux-x86_64': ('https://github.com/protocolbuffers/protobuf/releases/download/v33.6/'
                     'protoc-33.6-linux-x86_64.zip',
                     '9c49962391ff8b5754342509efc3885db91dfe11a358e1e98c9a71518f0ad199'),
}
CMAKE = ('https://github.com/Kitware/CMake/releases/download/v4.4.3/cmake-4.4.3.tar.gz',
         'c46400618b4f1f2b43507f24fb22f3ae830c3416cf23b776e16e1d413aa892f0')
DEPENDENCIES = {
    'abseil_cpp': ('https://github.com/abseil/abseil-cpp/archive/refs/tags/20250814.0.zip',
                   'b2bdcf6682d8cb53df365bcc5d6c318a22e55821d9978a10fdb61404c026daff',
                   'Apache-2.0', ('LICENSE',), 'all'),
    'date': ('https://github.com/HowardHinnant/date/archive/refs/tags/v3.0.1.zip',
             'f4300b96f7a304d4ef9bf6e0fa3ded72159f7f2d0f605bdde3e030a0dba7cf9f',
             'MIT', ('LICENSE.txt',), 'all'),
    'eigen': ('https://github.com/eigen-mirror/eigen/archive/1d8b82b0740839c0de7f1242a3585e3390ff5f33/'
              'eigen-1d8b82b0740839c0de7f1242a3585e3390ff5f33.zip',
              '6a60d76351f97132669daeeb721d6bf14b008101883ad2d687a3201c5c461eb0',
              'MPL-2.0 (EIGEN_MPL2_ONLY)',
              ('COPYING.README', 'COPYING.MPL2', 'COPYING.BSD', 'COPYING.APACHE',
               'COPYING.MINPACK'), 'all'),
    'flatbuffers': ('https://github.com/google/flatbuffers/archive/refs/tags/v23.5.26.zip',
                    '57bd580c0772fd1a726c34ab8bf05325293bc5f9c165060a898afa1feeeb95e1',
                    'Apache-2.0', ('LICENSE',), 'all'),
    'json': ('https://github.com/nlohmann/json/archive/refs/tags/v3.11.3.zip',
             '04022b05d806eb5ff73023c280b68697d12b93e1b7267a0b22a1a39ec7578069',
             'MIT', ('LICENSE.MIT',), 'all'),
    'microsoft_gsl': ('https://github.com/microsoft/GSL/archive/refs/tags/v4.2.1.zip',
                      'c9291d95f5f6e5c561990d06a589b01d89e553d0f366f0ce723dd1788e7a6076',
                      'MIT', ('LICENSE',), 'all'),
    'mp11': ('https://github.com/boostorg/mp11/archive/refs/tags/boost-1.82.0.zip',
             '81431bdc44c439a324e02c07ed067f8f556419fd86f2d8b486ff568df6aac899',
             'BSL-1.0 (asks no notice of programs)', (), 'all'),
    'onnx': ('https://github.com/onnx/onnx/archive/refs/tags/v1.22.0.zip',
             '8dc1181d33529a1249e031226126d0699ac9bdfc571ee530ee3a12f4656f2be3',
             'Apache-2.0', ('LICENSE', 'NOTICE'), 'all'),
    'protobuf': ('https://github.com/protocolbuffers/protobuf/releases/download/v33.6/'
                 'protobuf-33.6.tar.gz',
                 '16498d7dc7967e9b100632138babd4b86b61592beeccdd556f67539d9c231355',
                 'BSD-3-Clause', ('LICENSE',), 'all'),
    'pytorch_cpuinfo': ('https://github.com/pytorch/cpuinfo/archive/'
                        '66ee79c038d70dad9f08705b2c9b3e58f6d8f512.zip',
                        'b93044263ee072e9be3577bda52f48d5a4dd9fcb80091529471c8d2bfe59219d',
                        'BSD-2-Clause', ('LICENSE',), 'all'),
    're2': ('https://github.com/google/re2/archive/refs/tags/2024-07-02.zip',
            'a835fe55fbdcd8e80f38584ab22d0840662c67f2feb36bd679402da9641dc71e',
            'BSD-3-Clause', ('LICENSE',), 'all'),
    'safeint': ('https://github.com/dcleblanc/SafeInt/archive/refs/tags/3.0.28.zip',
                '3ffbd9a2fdff45da77da3e7269e9aa512ea43bed5c38ce8fd8f3d1068a032c3f',
                'MIT', ('LICENSE',), 'all'),
    'kleidiai': ('https://github.com/ARM-software/kleidiai/archive/refs/tags/v1.30.0.tar.gz',
                 'a5b3a7195b5302d3d68a067e19db63e663f9dfc8d19b46bd5253a68a7b8f1247',
                 'Apache-2.0', ('LICENSES/Apache-2.0.txt', 'LICENSES/BSD-3-Clause.txt'),
                 'kleidiai'),
    'microsoft_wil': ('https://github.com/microsoft/wil/archive/refs/tags/v1.0.250325.1.zip',
                      '48f7fdc3c7d0b284efae783c1266836b61b63fd0c94749098a60dc8ec78b0725',
                      'MIT', ('LICENSE',), 'windows'),
}
FETCHCONTENT_NAMES = {'json': 'nlohmann_json', 'microsoft_gsl': 'gsl', 'eigen': 'eigen3'}

TARGETS = {
    'macos-arm64': ('macos', 'arm64'), 'macos-x86_64': ('macos', 'x86_64'),
    'windows-amd64': ('windows', 'amd64'), 'windows-arm64': ('windows', 'arm64'),
    'linux-arm64': ('linux', 'arm64'), 'linux-x86_64': ('linux', 'x86_64'),
}
TRIPLES = {'amd64': 'x86_64-w64-mingw32', 'arm64': 'aarch64-w64-mingw32'}

PROBE_CMAKE = r'''
if(PROJECT_NAME STREQUAL "onnxruntime" AND NOT COMMAND dewarper_add_link_probe)
  function(dewarper_add_link_probe)
    add_executable(dewarper_link_probe "${DEWARPER_LINK_PROBE_SOURCE}")
    target_include_directories(dewarper_link_probe PRIVATE
      "${REPO_ROOT}/include/onnxruntime/core/session")
    target_link_libraries(dewarper_link_probe PRIVATE onnxruntime dawn::dawn_native dawn::dawn_proc)
    if(TARGET dawn::dawn_platform)
      target_link_libraries(dewarper_link_probe PRIVATE dawn::dawn_platform)
    endif()
  endfunction()
  cmake_language(DEFER CALL dewarper_add_link_probe)
endif()
'''
PROBE_SOURCE = r'''// Links ONNX Runtime and Dawn as Dewarper does (packaging/build-dawn-onnxruntime.py).
#include <onnxruntime_c_api.h>
#include <dawn/dawn_proc.h>
#include <dawn/native/DawnNative.h>
#include <dawn/platform/DawnPlatform.h>
#include <memory>

namespace {
// A platform of the program's own, as the renderer's (src/gpu_dawn.cpp).
class Platform final : public dawn::platform::Platform {};
}

int main() {
    dawnProcSetProcs(&dawn::native::GetProcs());
    auto platform = std::make_unique<Platform>();
    const OrtApiBase *base = OrtGetApiBase();
    return base != nullptr && base->GetApi(ORT_API_VERSION) != nullptr && platform ? 0 : 1;
}
'''
PROBE_CMAKE_SHARED = r'''
if(PROJECT_NAME STREQUAL "onnxruntime" AND NOT COMMAND dewarper_add_link_probe)
  function(dewarper_add_link_probe)
    add_executable(dewarper_link_probe "${DEWARPER_LINK_PROBE_SOURCE}")
    target_include_directories(dewarper_link_probe PRIVATE
      "${REPO_ROOT}/include/onnxruntime/core/session")
    target_link_libraries(dewarper_link_probe PRIVATE onnxruntime dawn::webgpu_dawn
      dawn::dawn_platform)
  endfunction()
  cmake_language(DEFER CALL dewarper_add_link_probe)
endif()
'''
PROBE_SOURCE_SHARED = r'''// Links ONNX Runtime and Dawn as Dewarper's macOS app does (packaging/build-dawn-onnxruntime.py --shared).
#include <onnxruntime_c_api.h>
#include <dawn/native/DawnNative.h>
#include <dawn/platform/DawnPlatform.h>
#include <memory>

namespace {
// A platform of the program's own, as the renderer's (src/gpu_dawn.cpp).
class Platform final : public dawn::platform::Platform {};
}

int main() {
    auto platform = std::make_unique<Platform>();
    dawn::native::DawnInstanceDescriptor dawn_descriptor{};
    dawn_descriptor.platform = platform.get();
    WGPUInstanceDescriptor descriptor{};
    descriptor.nextInChain = reinterpret_cast<WGPUChainedStruct *>(&dawn_descriptor);
    WGPUInstance instance = wgpuCreateInstance(&descriptor);
    const OrtApiBase *base = OrtGetApiBase();
    const bool linked = base != nullptr && base->GetApi(ORT_API_VERSION) != nullptr;
    if (instance)
        wgpuInstanceRelease(instance);
    return linked && instance ? 0 : 1;
}
'''


def run(command, cwd=None, environment=None, log=None):
    command = [str(part) for part in command]
    print('+', ' '.join(shlex.quote(part) for part in command), flush=True)
    if log is None or os.environ.get('DEWARPER_BUILD_VERBOSE'):
        subprocess.run(command, cwd=cwd, env=environment, check=True)
        return
    with open(log, 'a') as stream:
        result = subprocess.run(command, cwd=cwd, env=environment, stdout=stream,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        lines = Path(log).read_text(errors='replace').splitlines()
        sys.stdout.write('\n'.join(failure_summary(lines)) + '\n')
        raise SystemExit(f'Failed ({result.returncode}): see {log}')


def failure_summary(lines):
    summary = []
    failed = False
    for line in lines:
        if line.startswith('FAILED: '):
            failed = True
            summary.append(line)
        elif re.match(r'\[\d+/\d+\] ', line):
            failed = False
        elif failed and re.search(r'error|undefined reference|fatal', line, re.IGNORECASE) \
                and len(summary) < 200:
            summary.append(line)
    return summary + ['...'] + lines[-30:]


def windows_module():
    sys.path.insert(0, str(ROOT / 'packaging/windows'))
    import windows_targets  # noqa: E402
    return windows_targets


def host_protoc():
    system, machine = platform.system(), platform.machine().lower()
    if system == 'Darwin':
        return 'macos'
    if system == 'Linux' and machine in ('aarch64', 'arm64'):
        return 'linux-arm64'
    if system == 'Linux' and machine in ('x86_64', 'amd64'):
        return 'linux-x86_64'
    raise SystemExit(f'No pinned protoc for this machine ({system} {machine})')


def dependencies_for(system, arch):
    kinds = {'all'}
    if system == 'windows':
        kinds.add('windows')
    elif arch == 'arm64':
        kinds.add('kleidiai')
    return {name: value for name, value in DEPENDENCIES.items() if value[4] in kinds}


# Raise when source preparation changes.
SOURCES_RECIPE = 1


def recipe_digest(target, minimum_macos, shared=False):
    digest = hashlib.sha256()
    digest.update(json.dumps([SOURCES_RECIPE, SOURCES, DEPENDENCIES, target, minimum_macos],
                             sort_keys=True).encode())
    for patch in sorted(PATCHES.glob('*.patch')):
        digest.update(patch.name.encode() + patch.read_bytes())
    if shared:
        digest.update(b'shared')
    return digest.hexdigest()


def download_sources(target, cache):
    system = TARGETS[target][0]
    archives = {}
    for name, (url, file, digest, _license) in SOURCES.items():
        if system != 'windows' and system != 'linux' and name in (
                'spirv-tools', 'vulkan-headers', 'vulkan-utility-libraries'):
            continue
        if name == 'uasm' and target != 'windows-amd64':
            continue
        archives[name] = pinned.download(url, cache / name / file, digest)
    return archives


def download_dependencies(target, cache):
    return {url: pinned.download(url, cache / 'onnxruntime-deps' / name / url.rsplit('/', 1)[1], digest)
            for name, (url, digest, *_rest) in dependencies_for(*TARGETS[target]).items()}


def download_cmake(cache):
    url, digest = CMAKE
    return pinned.download(url, cache / 'cmake' / url.rsplit('/', 1)[1], digest)


def linux_archives(cache):
    return sorted({download_cmake(cache)} | {
        archive for target in ('linux-arm64', 'linux-x86_64')
        for download in (download_sources, download_dependencies)
        for archive in download(target, cache).values()})


def prepare_sources(arguments, system, work, cache):
    sources = work / 'sources'
    stamp = work / 'sources.json'
    recipe = recipe_digest(arguments.target, arguments.minimum_macos, arguments.shared)
    if stamp.is_file() and json.loads(stamp.read_text()).get('recipe') == recipe:
        return sources
    for folder in (sources, work / 'build', work / 'uasm'):
        if folder.exists():
            shutil.rmtree(folder)
    archives = download_sources(arguments.target, cache)
    pinned.unpack(archives['dawn'], sources / 'dawn', skip=('test',))
    pinned.unpack(archives['onnxruntime'], sources / 'onnxruntime')
    for name in ('spirv-headers', 'spirv-tools', 'vulkan-headers', 'vulkan-utility-libraries',
                 'jinja2', 'markupsafe', 'uasm'):
        if name in archives:
            pinned.unpack(archives[name], sources / name)
    patches = []
    if system == 'windows':
        patches += [('dawn', 'dawn-mingw.patch'), ('onnxruntime', 'onnxruntime-mingw.patch'),
                    ('onnxruntime', 'onnxruntime-mingw-no-amx.patch')]
    if 'uasm' in archives:
        patches += [('uasm', 'uasm-2.57r.patch')]
    if system == 'macos':
        patches += [('onnxruntime', 'onnxruntime-macos11-to-chars.patch')]
    if system == 'linux':
        patches += [('dawn', 'linux/dawn-gcc12.patch')]
    for folder, patch in patches:
        run(['patch', '-p1', '--forward', '--batch', '--input', PATCHES / patch],
            cwd=sources / folder)
    stamp.write_text(json.dumps({'recipe': recipe, 'patches': [p for _, p in patches]},
                                indent=2) + '\n')
    return sources


def prepare_mirror(target, cache, work):
    mirror = work / 'mirror'
    for url, archive in download_dependencies(target, cache).items():
        place = mirror / re.sub(r'^https://', '', url)
        place.parent.mkdir(parents=True, exist_ok=True)
        if place.is_symlink() or place.exists():
            place.unlink()
        place.symlink_to(archive)
    return mirror


def prepare_protoc(cache, work):
    host = host_protoc()
    url, digest = PROTOC[host]
    archive = pinned.download(url, cache / 'protoc' / url.rsplit('/', 1)[1], digest)
    folder = pinned.unpack(archive, work / f'protoc-{host}', strip=0)
    protoc = folder / 'bin/protoc'
    protoc.chmod(0o755)
    return protoc


def prepare_cmake(cache, work, jobs):
    version = subprocess.run(['cmake', '--version'], check=True, capture_output=True, text=True).stdout
    if tuple(map(int, re.search(r'(\d+)\.(\d+)', version).groups())) >= (3, 28):
        return
    prefix = work / 'cmake'
    if not (prefix / 'bin/cmake').is_file():
        source = pinned.unpack(download_cmake(cache), work / 'cmake-source')
        (source / 'bootstrap').chmod(0o755)
        run([source / 'bootstrap', f'--prefix={prefix}', f'--parallel={jobs}', '--',
             '-DCMAKE_USE_OPENSSL=OFF', '-DBUILD_TESTING=OFF'], cwd=source, log=work / 'cmake.log')
        run(['make', f'-j{jobs}', 'install'], cwd=source, log=work / 'cmake.log')
    os.environ['PATH'] = f'{prefix / "bin"}:{os.environ["PATH"]}'


def build_uasm(sources, work):
    folder = work / 'uasm'
    uasm = folder / 'uasm'
    if uasm.is_file():
        return uasm
    folder.mkdir(parents=True, exist_ok=True)
    source = sources / 'uasm'
    compiler = ['xcrun', 'clang'] if platform.system() == 'Darwin' else ['cc']
    run(compiler + ['-std=gnu11', '-O2', '-DNDEBUG', '-D__UNIX__', '-funsigned-char',
                    '-fno-strict-aliasing', '-fwrapv', '-w', f'-ffile-prefix-map={source}=UASM-2.57r',
                    '-Wno-error=implicit-function-declaration',
                    '-Wno-error=incompatible-function-pointer-types', '-Wno-error=int-conversion',
                    f'-I{source / "H"}', '-o', folder / 'uasm.partial']
        + [source / name for name in UASM_SOURCES],
        environment={**os.environ, 'SOURCE_DATE_EPOCH': '1723325597'}, log=work / 'uasm.log')
    (folder / 'smoke.asm').write_text(
        '    .x64\n    .model flat\n    option evex:1\n    .code\n'
        '    vfmadd231ps ymm4,ymm3,ymm0\n    vpbroadcastw zmm7,esi\n'
        '    vfmadd231ps zmm1,zmm2,DWORD BCST [rcx+4]\n    end\n')
    run([folder / 'uasm.partial', '-q', '-bin', f'-Fo{folder / "smoke.bin"}', folder / 'smoke.asm'],
        cwd=folder, log=work / 'uasm.log')
    if (folder / 'smoke.bin').read_bytes().hex() != 'c4e265b8e062f27d487bfe62f26d58b84901':
        raise SystemExit(f'UASM, as built, encodes wrongly: see {folder}')
    (folder / 'uasm.partial').rename(uasm)
    return uasm


def windows_toolchain(work, arch, toolchain, uasm, shared=False):
    windows_targets = windows_module()
    triple = TRIPLES[arch]
    flags = ' '.join(windows_targets.compile_definitions(arch))
    links = ' '.join(windows_targets.link_flags(arch))
    bin_folder = toolchain / 'bin'
    if not (bin_folder / f'{triple}-clang++').exists():
        raise SystemExit(f'No LLVM-MinGW compiler {triple}-clang++ in {bin_folder}')
    lines = [
        'set(CMAKE_SYSTEM_NAME Windows)',
        f'set(CMAKE_SYSTEM_PROCESSOR {"AMD64" if arch == "amd64" else "ARM64"})',
        f'set(CMAKE_C_COMPILER "{bin_folder / (triple + "-clang")}")',
        f'set(CMAKE_CXX_COMPILER "{bin_folder / (triple + "-clang++")}")',
        f'set(CMAKE_RC_COMPILER "{bin_folder / (triple + "-windres")}")',
        f'set(CMAKE_AR "{bin_folder / "llvm-ar"}")',
        f'set(CMAKE_RANLIB "{bin_folder / "llvm-ranlib"}")',
        f'set(CMAKE_C_FLAGS_INIT "{flags}")',
        f'set(CMAKE_CXX_FLAGS_INIT "{flags}")',
        f'set(CMAKE_EXE_LINKER_FLAGS_INIT "{"" if shared else "-static "}{links}")',
        f'set(CMAKE_FIND_ROOT_PATH "{toolchain / triple}")',
        'set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)',
        'set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)',
        'set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)',
        'set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)',
    ]
    if arch == 'amd64':
        lines += [
            f'set(CMAKE_ASM_MASM_COMPILER "{uasm}")',
            'set(CMAKE_ASM_MASM_FLAGS_INIT "-win64 -q")',
        ]
    path = work / 'toolchain.cmake'
    path.write_text('\n'.join(lines) + '\n')
    return path


WINDOWS_RENAMED_NAMESPACES = ['-DEigen=onnxruntime_eigen', '-DOrt=onnxruntime_ort']


def configure(arguments, system, arch, sources, mirror, protoc, work):
    build = work / 'build'
    probe = work / 'probe'
    probe.mkdir(parents=True, exist_ok=True)
    (probe / 'probe.cmake').write_text(PROBE_CMAKE_SHARED if arguments.shared else PROBE_CMAKE)
    (probe / 'probe.cc').write_text(PROBE_SOURCE_SHARED if arguments.shared else PROBE_SOURCE)
    vulkan = system in ('windows', 'linux')
    options = [
        '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_POLICY_VERSION_MINIMUM=3.5',
        '-DFETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER',
        '-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF',
        f'-Donnxruntime_CMAKE_DEPS_MIRROR_DIR={mirror}',
        f'-DONNX_CUSTOM_PROTOC_EXECUTABLE={protoc or ""}',
        f'-Donnxruntime_CUSTOM_DAWN_SRC_PATH={sources / "dawn"}',
        f'-DDAWN_JINJA2_DIR={sources / "jinja2/src/jinja2"}',
        f'-DDAWN_MARKUPSAFE_DIR={sources / "markupsafe/src/markupsafe"}',
        f'-DDAWN_SPIRV_HEADERS_DIR={sources / "spirv-headers"}',
        f'-DCMAKE_PROJECT_INCLUDE={probe / "probe.cmake"}',
        f'-DDEWARPER_LINK_PROBE_SOURCE={probe / "probe.cc"}',
        '-Donnxruntime_USE_TELEMETRY=OFF', '-Donnxruntime_USE_WINDOWS_TELEMETRY=OFF',
        '-Donnxruntime_BUILD_SHARED_LIB=OFF', '-Donnxruntime_BUILD_UNIT_TESTS=OFF',
        '-Donnxruntime_RUN_ONNX_TESTS=OFF', '-Donnxruntime_GENERATE_TEST_REPORTS=OFF',
        '-Donnxruntime_BUILD_BENCHMARKS=OFF', '-Donnxruntime_USE_VCPKG=OFF',
        '-Donnxruntime_USE_MIMALLOC=OFF', '-Donnxruntime_ENABLE_PYTHON=OFF',
        '-Donnxruntime_BUILD_CSHARP=OFF', '-Donnxruntime_BUILD_JAVA=OFF',
        '-Donnxruntime_BUILD_NODEJS=OFF', '-Donnxruntime_BUILD_OBJC=OFF',
        '-Donnxruntime_BUILD_APPLE_FRAMEWORK=OFF', '-Donnxruntime_USE_COREML=OFF',
        '-Donnxruntime_USE_XNNPACK=OFF', '-Donnxruntime_DISABLE_RTTI=OFF',
        '-Donnxruntime_DISABLE_EXCEPTIONS=OFF', '-Donnxruntime_MINIMAL_BUILD=OFF',
        '-Donnxruntime_REDUCED_OPS_BUILD=OFF', '-Donnxruntime_ENABLE_LTO=OFF',
        '-Donnxruntime_ENABLE_CPU_FP16_OPS=OFF', '-Donnxruntime_ENABLE_TRAINING=OFF',
        '-Donnxruntime_USE_WEBGPU=ON', '-Donnxruntime_USE_EP_API_ADAPTERS=OFF',
        '-Donnxruntime_WEBGPU_STATIC_PLUGIN=OFF', '-Donnxruntime_USE_EXTERNAL_DAWN=OFF',
        '-Donnxruntime_BUILD_DAWN_SHARED_LIBRARY=OFF', '-DDAWN_USE_AGILITY_SDK=OFF',
        '-Donnxruntime_USE_KLEIDIAI=' + ('ON' if system != 'windows' and arch == 'arm64' else 'OFF'),
        '-Donnxruntime_USE_SVE=' + ('ON' if system == 'linux' and arch == 'arm64' else 'OFF'),
    ]
    if vulkan:
        options += [
            f'-DDAWN_SPIRV_TOOLS_DIR={sources / "spirv-tools"}',
            f'-DDAWN_VULKAN_HEADERS_DIR={sources / "vulkan-headers"}',
            f'-DDAWN_VULKAN_UTILITY_LIBRARIES_DIR={sources / "vulkan-utility-libraries"}',
        ]
    if system == 'linux':
        options += [f'-DCMAKE_{language}_COMPILER={os.environ[variable]}'
                    for language, variable in (('C', 'CC'), ('CXX', 'CXX'))
                    if os.environ.get(variable)]
        compiler = subprocess.run([os.environ.get('CXX', 'c++'), '--version'], check=True,
                                  capture_output=True, text=True).stdout
        if 'clang' not in compiler:
            options += ['-DCMAKE_CXX_FLAGS=-fno-gnu-unique']
    if system == 'macos':
        options += [
            f'-DCMAKE_OSX_DEPLOYMENT_TARGET={arguments.minimum_macos}',
            f'-DCMAKE_OSX_ARCHITECTURES={arch}',
            '-DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew;/usr/local',
        ]
        if platform.machine() != arch:
            options += ['-DCMAKE_SYSTEM_NAME=Darwin', f'-DCMAKE_SYSTEM_PROCESSOR={arch}']
    elif system == 'windows':
        uasm = build_uasm(sources, work) if arch == 'amd64' else None
        toolchain_file = windows_toolchain(work, arch, arguments.toolchain.resolve(), uasm,
                                           arguments.shared)
        options += [
            f'-DCMAKE_TOOLCHAIN_FILE={toolchain_file}',
            '-Donnxruntime_ENABLE_DAWN_BACKEND_D3D12=ON',
            '-Donnxruntime_ENABLE_DAWN_BACKEND_VULKAN=ON',
            '-Donnxruntime_DISABLE_DEVICE_DISCOVERY=ON',
            '-Donnxruntime_ENABLE_DELAY_LOADING_WIN_DLLS=OFF',
            '-DDAWN_FORCE_SYSTEM_COMPONENT_LOAD=ON',
            '-DCMAKE_CXX_FLAGS=' + ' '.join(
                windows_module().compile_definitions(arch)
                + ['-DNOGDI', '-DNOMINMAX', '-D_USE_MATH_DEFINES', '-D_NO_W32_PSEUDO_MODIFIERS']
                + WINDOWS_RENAMED_NAMESPACES),
        ]
    if arguments.shared:
        options = [{'-Donnxruntime_BUILD_SHARED_LIB=OFF': '-Donnxruntime_BUILD_SHARED_LIB=ON',
                    '-Donnxruntime_BUILD_DAWN_SHARED_LIBRARY=OFF':
                        '-Donnxruntime_BUILD_DAWN_SHARED_LIBRARY=ON'}.get(option, option)
                   for option in options]
    build.mkdir(parents=True, exist_ok=True)
    command = [str(part) for part in ['cmake', '-S', sources / 'onnxruntime/cmake', '-B', build,
                                      '--compile-no-warning-as-error'] + options]
    record = work / 'configure.json'
    if not (build / 'build.ninja').is_file() or not record.is_file() or \
            json.loads(record.read_text()) != command:
        if record.is_file():
            record.unlink()
        run(command, log=work / 'configure.log')
        record.write_text(json.dumps(command, indent=2) + '\n')
    check_mirrored(build, mirror)
    return build


def check_mirrored(build, mirror):
    unpinned = []
    for listing in (build / '_deps').glob('*-subbuild/CMakeLists.txt'):
        for url in re.findall(r'URL\s+"?([^"\s]+)', listing.read_text()):
            if not url.startswith(str(mirror) + '/'):
                unpinned.append(f'{listing.parent.name}: {url}')
    if unpinned:
        raise SystemExit('ONNX Runtime fetched dependencies that are not pinned here '
                         '(add them to DEPENDENCIES):\n  ' + '\n  '.join(unpinned))


def link_line(build):
    output = subprocess.run(['ninja', '-C', str(build), '-t', 'commands', 'dewarper_link_probe'],
                            check=True, capture_output=True, text=True).stdout
    command = shlex.split(output.strip().splitlines()[-1])
    responses = [build / part[1:] for part in command if part.startswith('@')]
    if any(not response.is_file() for response in responses):
        for probe in (build / 'dewarper_link_probe', build / 'dewarper_link_probe.exe'):
            if probe.exists():
                probe.unlink()
        subprocess.run(['ninja', '-C', str(build), '-d', 'keeprsp', 'dewarper_link_probe'],
                       check=True, capture_output=True)
    arguments = []
    for part in command:
        if part.startswith('@'):
            arguments += shlex.split((build / part[1:]).read_text())
        else:
            arguments.append(part)
    return arguments


def libraries_of(arguments, build, shared=False):
    entries = []
    index = 0
    skip_value = {'-o', '-arch', '-isysroot', '-target', '-MF', '-MT'}
    while index < len(arguments):
        part = arguments[index]
        index += 1
        if part in skip_value:
            index += 1
            continue
        if part == '-framework':
            entries.append(f'-framework {arguments[index]}')
            index += 1
        elif part.startswith('-Wl,-framework,'):
            entries.append('-framework ' + part.split(',')[2])
        elif part.startswith('-l') or part in ('-pthread',):
            entries.append(part)
        elif part.startswith('-'):
            continue
        elif part.endswith('.a') or part.endswith('.lib') or re.search(
                r'\.(so(\.[0-9.]+)?|dylib|tbd)$', part):
            named = Path(part)
            path = (named if named.is_absolute() else build / named).resolve()
            if path.is_relative_to(build.resolve()) and (
                    path.suffix in ('.a', '.lib') or (shared and path.suffix == '.dylib')):
                entries.append(path)
            else:
                name = re.sub(r'\.(a|lib|so(\.[0-9.]+)?|dylib|tbd)$', '', named.name)
                entries.append('-l' + name.removeprefix('lib'))
    return entries


SHARED_LIBRARIES = ('libonnxruntime', 'libwebgpu_dawn')


def shared_library(path):
    return path.suffix == '.dylib' or path.name.endswith('.dll.a')


def install_import_library(source, build, prefix, toolchain):
    members = subprocess.run([str(toolchain.resolve() / 'bin/llvm-ar'), 't', str(source)],
                             check=True, capture_output=True, text=True).stdout.split()
    names = sorted({member for member in members if member.lower().endswith('.dll')})
    if len(names) != 1:
        raise SystemExit(f'{source} names no single DLL: {names}')
    built = [path for path in build.rglob(names[0]) if 'CMakeFiles' not in path.parts]
    if len({pinned.sha256(path) for path in built}) != 1:
        raise SystemExit(f'Cannot find the one {names[0]} of {source}: {built}')
    (prefix / 'bin').mkdir(exist_ok=True)
    shutil.copyfile(built[0], prefix / 'bin' / names[0])
    shutil.copyfile(source, prefix / 'lib' / source.name)
    return source.name


def install_shared_library(source, prefix, names):
    target = prefix / 'lib' / source.name
    shutil.copyfile(source, target)
    target.chmod(0o755)
    changes = ['-id', '@rpath/' + source.name]
    loads = subprocess.run(['otool', '-L', str(target)], check=True, capture_output=True,
                           text=True).stdout.splitlines()[1:]
    for line in loads:
        load = line.strip().split(' (compatibility')[0]
        base = load.rsplit('/', 1)[-1]
        if base in names and load != '@rpath/' + base and base != source.name:
            changes += ['-change', load, '@rpath/' + base]
    commands = subprocess.run(['otool', '-l', str(target)], check=True, capture_output=True,
                              text=True).stdout.splitlines()
    paths = [commands[index + 2].strip().split()[1] for index, line in enumerate(commands)
             if line.strip() == 'cmd LC_RPATH']
    for path in paths:
        if path.startswith('/'):
            changes += ['-delete_rpath', path]
    if '@loader_path' not in paths:
        changes += ['-add_rpath', '@loader_path']
    run(['install_name_tool', *changes, target])
    run(['codesign', '--force', '--sign', '-', '--timestamp=none', target])
    return target


def unrenamed(names):
    return [name for name in names if re.search(r'(?<![0-9])5Eigen|N3Ort[0-9A-Z]|^_?_ZN?K?3Ort[0-9A-Z]', name)]


def check_renamed(libraries, toolchain):
    nm = toolchain.resolve() / 'bin/llvm-nm'
    left = []
    for archive in sorted(libraries.glob('*.a')):
        output = subprocess.run([str(nm), str(archive)], check=True, capture_output=True,
                                text=True).stdout
        names = [line.split()[-1] for line in output.splitlines() if line.split()]
        left += [f'{archive.name}: {name}' for name in unrenamed(names)]
    if left:
        raise SystemExit('ONNX Runtime still names Eigen or its C++ API as the programs do:\n  '
                         + '\n  '.join(left[:20]))


def global_symbols(path):
    output = subprocess.run(['nm', '-g', '--defined-only', str(path)], check=True,
                            capture_output=True, text=True).stdout
    return sorted(line.split()[-1] for line in output.splitlines()
                  if line.strip() and not line.endswith(':'))


def own_archives(build, entries):
    dawn, abseil = build / '_deps/dawn-build', build / '_deps/abseil_cpp-build'
    return [entry for entry in entries if isinstance(entry, Path) and entry.suffix == '.a'
            and not entry.is_relative_to(dawn) and not entry.is_relative_to(abseil)]


def isolated_list(entries, own, archive):
    first = next(index for index, entry in enumerate(entries) if isinstance(entry, Path))
    return entries[:first] + [archive] + [entry for entry in entries[first:] if entry not in own]


def isolate_onnxruntime(arguments, system, arch, build, entries, work):
    own = own_archives(build, entries)
    folder = work / 'onnxruntime-prelinked'
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir()
    prelinked = folder / 'onnxruntime.o'
    archive = folder / 'libonnxruntime_prelinked.a'
    log = work / 'install.log'
    if system == 'macos':
        entry_point = '_OrtGetApiBase'
        exports = folder / 'exports.txt'
        exports.write_text(entry_point + '\n')
        sdk = subprocess.run(['xcrun', '--show-sdk-version'], check=True, capture_output=True,
                             text=True).stdout.strip()
        run(['ld', '-r', '-arch', arch, '-platform_version', 'macos', arguments.minimum_macos, sdk,
             '-o', prelinked, '-exported_symbols_list', exports, '-u', entry_point, *own], log=log)
        run(['libtool', '-static', '-o', archive, prelinked], log=log)
    else:
        entry_point = 'OrtGetApiBase'
        run(['ld', '-r', '--force-group-allocation', '-z', 'noexecstack', '-u', entry_point,
             '-o', prelinked, '--start-group', *own, '--end-group'], log=log)
        groups = subprocess.run(['readelf', '-S', '--wide', str(prelinked)], check=True,
                                capture_output=True, text=True).stdout.count(' GROUP ')
        if groups:
            raise SystemExit(f'{prelinked} keeps {groups} section groups')
        run(['objcopy', '--keep-global-symbol=' + entry_point, prelinked], log=log)
        run(['ar', 'rcs', archive, prelinked], log=log)
    defined = global_symbols(prelinked)
    if defined != [entry_point]:
        raise SystemExit(f'{prelinked} defines other global symbols: {defined[:10]}')
    all_defined = subprocess.run(['nm', '--defined-only', str(prelinked)], check=True,
                                 capture_output=True, text=True).stdout.split('\n')
    dawn = [line.split()[-1] for line in all_defined
            if line.split() and re.search(r'^_?wgpu[A-Z]|_ZN4dawn|_ZN4tint', line.split()[-1])]
    if dawn:
        raise SystemExit(f'{prelinked} holds Dawn\'s code: {dawn[:10]}')
    isolated = isolated_list(entries, own, archive)
    command = link_line(build)
    segments, segment = [], []
    for part in command + ['&&']:
        if part == '&&':
            segments.append(segment)
            segment = []
        else:
            segment.append(part)
    command = next(segment for segment in segments if '-o' in segment)
    output = command.index('-o')
    command[output + 1] = str(folder / 'dewarper_link_probe')

    def library(part):
        return not part.startswith('-') and part.endswith(('.a', '.lib'))

    def owned(part):
        return Path(part if Path(part).is_absolute() else build / part).resolve() in own
    position = next(index for index, part in enumerate(command) if library(part))
    command = [part for part in command if not owned(part)]
    command.insert(position, str(archive))
    run(command, cwd=build, log=log)
    return isolated


def install(arguments, system, sources, build, prefix):
    if not (build / 'dewarper_link_probe').exists() and not (
            build / 'dewarper_link_probe.exe').exists():
        raise SystemExit('The link probe was not built')
    entries = libraries_of(link_line(build), build, arguments.shared)
    if system in ('macos', 'linux') and not arguments.shared:
        entries = isolate_onnxruntime(arguments, system, TARGETS[arguments.target][1], build,
                                      entries, arguments.work)
    for old in (prefix / 'lib/libwgpu_native.a', prefix / 'include/webgpu/wgpu.h'):
        if old.exists():
            old.unlink()
    if (prefix / 'share/wgpu-native').exists():
        shutil.rmtree(prefix / 'share/wgpu-native')
    libraries = prefix / 'lib/dawn-onnxruntime'
    share = prefix / 'share/dawn-onnxruntime'
    for folder in (libraries, share, prefix / 'include/onnxruntime', prefix / 'include/dawn'):
        if folder.exists():
            shutil.rmtree(folder)
    for old in sorted([*(prefix / 'lib').glob('*.dylib'), *(prefix / 'lib').glob('*.dll.a'),
                       *(prefix / 'bin').glob('*.dll')]):
        if old.name.startswith(SHARED_LIBRARIES):
            old.unlink()
    libraries.mkdir(parents=True)
    share.mkdir(parents=True)
    names = {}
    lines = []
    dylibs = {entry.name for entry in entries if isinstance(entry, Path) and shared_library(entry)}
    for entry in entries:
        if isinstance(entry, str):
            lines.append(entry)
            continue
        if arguments.shared and shared_library(entry):
            if not entry.name.startswith(SHARED_LIBRARIES):
                raise SystemExit(f'The link probe linked an unexpected library of the build: {entry}')
            if entry not in names:
                names[entry] = (install_import_library(entry, build, prefix, arguments.toolchain)
                                if system == 'windows'
                                else install_shared_library(entry, prefix, dylibs).name)
            lines.append(f'lib/{names[entry]}')
            continue
        if entry not in names:
            name = entry.name
            if name in names.values():
                name = f'{entry.parent.name}-{name}'
            names[entry] = name
            shutil.copyfile(entry, libraries / name)
        lines.append(f'lib/dawn-onnxruntime/{names[entry]}')
    if arguments.shared and {name for name in names.values()
                             if name.endswith(('.dylib', '.dll.a'))} != dylibs:
        raise SystemExit(f'The link probe did not link both shared libraries: {sorted(dylibs)}')
    (share / 'link-libraries.txt').write_text('\n'.join(lines) + '\n')
    headers = prefix / 'include/onnxruntime'
    headers.mkdir(parents=True)
    session = sources / 'onnxruntime/include/onnxruntime/core/session'
    for header in sorted(session.iterdir()):
        if header.name.startswith('onnxruntime_') and header.suffix in ('.h', '.inc'):
            shutil.copyfile(header, headers / header.name)
    generated = build / '_deps/dawn-build/gen/include'
    for top in (sources / 'dawn/include', generated):
        for folder in ('dawn', 'webgpu'):
            if (top / folder).is_dir():
                shutil.copytree(top / folder, prefix / 'include' / folder, dirs_exist_ok=True)
    copy_licenses(system, sources, build, share / 'licenses')
    (share / 'NOTICES.txt').write_text(notices(share / 'licenses'))
    record = {
        'onnxruntime': ONNXRUNTIME_VERSION, 'dawn': DAWN_VERSION, 'target': arguments.target,
        'minimum_macos': arguments.minimum_macos if system == 'macos' else None,
        'sources': {name: {'url': url, 'sha256': digest, 'license': license}
                    for name, (url, _file, digest, license) in SOURCES.items()},
        'onnxruntime_dependencies': {
            name: {'url': url, 'sha256': digest, 'license': license}
            for name, (url, digest, license, _files, _kind)
            in dependencies_for(system, TARGETS[arguments.target][1]).items()},
        'patches': json.loads((arguments.work / 'sources.json').read_text())['patches'],
        'libraries': {name: pinned.sha256((prefix / 'lib' if name.endswith(('.dylib', '.dll.a'))
                                           else libraries) / name)
                      for name in sorted(names.values())},
    }
    if arguments.shared:
        record['linkage'] = 'shared'
        record['onnxruntime_isolation'] = 'dll' if system == 'windows' else 'dylib'
    elif system == 'windows':
        check_renamed(libraries, arguments.toolchain)
        record['onnxruntime_isolation'] = 'renamed'
    else:
        record['onnxruntime_isolation'] = 'prelinked'
    (share / 'build.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'Dawn {DAWN_VERSION} and ONNX Runtime {ONNXRUNTIME_VERSION} ({arguments.target}) '
          f'installed in {prefix}: {len(names)} libraries', flush=True)


def copy_licenses(system, sources, build, destination):
    destination.mkdir(parents=True)

    def copy(name, folder, files):
        target = destination / name
        target.mkdir(exist_ok=True)
        for file, copy_name in files:
            if not (folder / file).is_file():
                raise SystemExit(f'No license file {folder / file}')
            shutil.copyfile(folder / file, target / copy_name)

    def same(*files):
        return [(file, Path(file).name) for file in files]

    copy('onnxruntime', sources / 'onnxruntime', same('LICENSE', 'ThirdPartyNotices.txt'))
    copy('dawn', sources / 'dawn', same('LICENSE')
         + [('third_party/renderdoc/LICENSE.md', 'LICENSE.renderdoc.md')])
    copy('spirv-headers', sources / 'spirv-headers', same('LICENSE'))
    if system in ('windows', 'linux'):
        copy('spirv-tools', sources / 'spirv-tools', same('LICENSE'))
        copy('vulkan-headers', sources / 'vulkan-headers',
             same('LICENSE.md', 'LICENSES/Apache-2.0.txt', 'LICENSES/MIT.txt'))
        copy('vulkan-utility-libraries', sources / 'vulkan-utility-libraries',
             same('LICENSE.md', 'LICENSES/Apache-2.0.txt'))
    for name, (_url, _digest, _license, files, _kind) in DEPENDENCIES.items():
        folder = build / '_deps' / (FETCHCONTENT_NAMES.get(name, name) + '-src')
        if folder.is_dir() and files:
            copy(name, folder, same(*files))


TITLES = {
    'dawn': (f'Dawn {DAWN_VERSION}', 'https://dawn.googlesource.com/dawn',
             'BSD-3-Clause; the RenderDoc API header it compiles in, MIT'),
    'onnxruntime': (f'ONNX Runtime {ONNXRUNTIME_VERSION}', 'https://github.com/microsoft/onnxruntime',
                    'MIT'),
    'spirv-headers': ('SPIRV-Headers', SOURCES['spirv-headers'][0], 'MIT (Khronos)'),
    'spirv-tools': ('SPIRV-Tools', SOURCES['spirv-tools'][0], 'Apache-2.0'),
    'vulkan-headers': ('Vulkan-Headers', SOURCES['vulkan-headers'][0], 'Apache-2.0 OR MIT'),
    'vulkan-utility-libraries': ('Vulkan-Utility-Libraries', SOURCES['vulkan-utility-libraries'][0],
                                 'Apache-2.0'),
}


def notices(licenses):
    names = sorted(path.name for path in licenses.iterdir() if path.is_dir())
    names = [name for name in ('dawn', 'onnxruntime') if name in names] + \
        [name for name in names if name not in ('dawn', 'onnxruntime')]
    parts = [f'Dawn {DAWN_VERSION} and ONNX Runtime {ONNXRUNTIME_VERSION}, built together from '
             'source and linked into the programs, with the libraries they include.']
    for name in names:
        if name in TITLES:
            title, url, license = TITLES[name]
        else:
            url, _digest, license, _files, _kind = DEPENDENCIES[name]
            title = f'{name} (in ONNX Runtime)'
        texts = [path.read_text(errors='replace').strip()
                 for path in sorted((licenses / name).iterdir()) if path.is_file()]
        heading = f'{title}: {license}\n{url}'
        parts.append(heading + '\n' + '-' * min(78, len(heading.splitlines()[0])) + '\n\n' +
                     '\n\n'.join(texts))
    return '\n\n\n'.join(parts) + '\n'


def main():
    parser = argparse.ArgumentParser()
    linux = platform.system() == 'Linux'
    parser.add_argument('--target', required=not linux, choices=sorted(TARGETS),
                        default=host_protoc() if linux else None,
                        help='on Linux, this machine\'s own by default')
    parser.add_argument('--prefix', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--toolchain', type=Path, help='LLVM-MinGW (Windows targets)')
    parser.add_argument('--minimum-macos', default=None)
    parser.add_argument('--shared', action='store_true',
                        help='ONNX Runtime and Dawn as shared libraries (the macOS app\'s and the '
                             'installed Windows programs\' SDKs)')
    parser.add_argument('--build-tools', action='store_true',
                        help='compile protoc, and CMake where the system\'s is too old, from the '
                             'pinned sources (native builds)')
    parser.add_argument('--jobs', type=int,
                        default=int(os.environ.get('DEWARPER_BUILD_JOBS', os.cpu_count() or 4)))
    arguments = parser.parse_args()
    system, arch = TARGETS[arguments.target]
    if system == 'macos' and not arguments.minimum_macos:
        sys.path.insert(0, str(ROOT / 'packaging/macos'))
        from deployment_targets import minimum_macos  # noqa: E402
        arguments.minimum_macos = minimum_macos(arch)
    if system == 'windows' and not arguments.toolchain:
        raise SystemExit('Windows targets need --toolchain (LLVM-MinGW)')
    if arguments.shared and system == 'linux':
        raise SystemExit('--shared is for macOS and Windows targets (the macOS app\'s and the '
                         'installed Windows programs\' SDKs): Linux links Dawn and ONNX Runtime in')
    arguments.work = arguments.work.resolve()
    work = arguments.work
    cache = (arguments.cache or work / 'downloads').resolve()
    prefix = arguments.prefix.resolve()
    work.mkdir(parents=True, exist_ok=True)
    sources = prepare_sources(arguments, system, work, cache)
    mirror = prepare_mirror(arguments.target, cache, work)
    protoc = None if arguments.build_tools else prepare_protoc(cache, work)
    if arguments.build_tools:
        prepare_cmake(cache, work, arguments.jobs)
    build = configure(arguments, system, arch, sources, mirror, protoc, work)
    run(['cmake', '--build', build, '--parallel', arguments.jobs], log=work / 'build.log')
    run(['cmake', '--build', build, '--parallel', arguments.jobs, '--target', 'dewarper_link_probe'],
        log=work / 'build.log')
    install(arguments, system, sources, build, prefix)


if __name__ == '__main__':
    main()
