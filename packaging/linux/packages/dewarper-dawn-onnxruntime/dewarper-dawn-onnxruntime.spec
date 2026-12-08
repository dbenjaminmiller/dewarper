%global debug_package %{nil}
%global __os_install_post %{nil}

Name:           dewarper-dawn-onnxruntime
Version:        1.31.0
Release:        1%{?dist}
Summary:        Automatic page dewarping software (Dawn and ONNX Runtime)
License:        MIT AND Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MPL-2.0
URL:            https://github.com/dbenjaminmiller/dewarper
Source0:        %{name}-%{version}.tar.gz
ExclusiveArch:  x86_64 x86_64_v2 aarch64

BuildRequires:  /usr/bin/ninja
BuildRequires:  binutils
BuildRequires:  cmake >= 3.28
BuildRequires:  gcc-c++
BuildRequires:  patch
BuildRequires:  python3

%description
Dewarper is a program for flattening and correcting photographs of sheet music
and other documents.

%prep
%autosetup

%build
unset CFLAGS CXXFLAGS LDFLAGS
DEWARPER_BUILD_VERBOSE=1 python3 packaging/build-dawn-onnxruntime.py --build-tools \
    --cache downloads --work work --prefix %{name}

%install
install -d %{buildroot}%{_prefix}/lib
cp -a %{name} %{buildroot}%{_prefix}/lib

%files
%{_prefix}/lib/%{name}

%changelog
* Mon Dec 07 2026 Daniel Benjamin Miller <dbmiller@dbmiller.org> - 1.31.0-1
- Initial release.
