%global dawn_onnxruntime %{_prefix}/lib/dewarper-dawn-onnxruntime
%global _lto_cflags %{nil}
%global debug_package %{nil}

Name:           dewarper
Version:        1.1.4
Release:        1%{?dist}
Summary:        Automatic page dewarping software
License:        0BSD AND Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT AND MPL-2.0 AND Zlib
URL:            https://github.com/dbenjaminmiller/dewarper
Source0:        %{name}-%{version}.tar.gz
ExclusiveArch:  x86_64 x86_64_v2 aarch64

BuildRequires:  cmake >= 3.20
BuildRequires:  dewarper-dawn-onnxruntime >= 1.31.0
BuildRequires:  gcc-c++
BuildRequires:  gettext
BuildRequires:  make
BuildRequires:  python3
BuildRequires:  (pkgconfig(opencv5) or pkgconfig(opencv4))
BuildRequires:  (wxGTK-devel or wxGTK3-3_2-devel or lib64wxgtku3.2-devel)
BuildRequires:  pkgconfig(MagickWand)
BuildRequires:  pkgconfig(gio-2.0)
BuildRequires:  pkgconfig(gtk+-3.0)
BuildRequires:  pkgconfig(libglog)
%if 0%{?fedora}
BuildRequires:  cmake(gflags)
%endif
%if 0%{?suse_version}
BuildRequires:  pkgconfig(libcurl)
%endif
BuildRequires:  pkgconfig(libtiff-4)
BuildRequires:  pkgconfig(libzstd)
BuildRequires:  pkgconfig(nlohmann_json)
BuildRequires:  pkgconfig(tbb)
BuildRequires:  pkgconfig(tesseract)
Requires:       dewarper-models = %{version}-%{release}
Requires:       libvulkan.so.1()(64bit)
Requires:       yelp
Recommends:     ImageMagick-heic
Recommends:     libheif-ffmpeg
Obsoletes:      autodewarp < 1.0.0

%description
Dewarper is a program for flattening and correcting photographs of sheet music
and other documents.

%package -n dewarper-models
Summary:        Automatic page dewarping software (models)
License:        Apache-2.0
BuildArch:      noarch

%description -n dewarper-models
Dewarper is a program for flattening and correcting photographs of sheet music
and other documents.

%prep
%autosetup

%build
%set_build_flags
python3 packaging/linux/compiled_notices.py notices --dawn-onnxruntime %{dawn_onnxruntime}
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=%{_prefix} \
    -DBUILD_TESTING=OFF -DDEWARPER_EMBED_MODELS=OFF -DCMAKE_PREFIX_PATH=%{dawn_onnxruntime} \
    -DDEWARPER_EIGEN_ARCHIVE=$PWD/archives/eigen.tar.gz \
    -DDEWARPER_CERES_ARCHIVE=$PWD/archives/ceres.tar.gz \
    -DDEWARPER_ACKNOWLEDGMENTS_HEADER=$PWD/notices/acknowledgments.hpp
cmake --build build %{?_smp_mflags}

%install
DESTDIR=%{buildroot} cmake --install build

%files
%license COPYING
%{_bindir}/autodewarp
%{_bindir}/autodewarp-batch
%{_bindir}/dewarper
%{_datadir}/applications/org.dbmiller.dewarper.desktop
%dir %{_datadir}/dewarper
%{_datadir}/dewarper/ImageMagick
%{_datadir}/doc/dewarper
%{_datadir}/help/C/dewarper
%{_datadir}/icons/hicolor/*/apps/org.dbmiller.dewarper.png
%{_datadir}/mime/packages/org.dbmiller.dewarper.xml

%files -n dewarper-models
%license resources/ocr/COPYING
%dir %{_datadir}/dewarper
%{_datadir}/dewarper/models

%changelog
* Tue Dec 22 2026 Daniel Benjamin Miller <dbmiller@dbmiller.org> - 1.1.4-1
- Improved dewarping and cropping algorithms.
- Improved GPU acceleration.

* Fri Dec 18 2026 Daniel Benjamin Miller <dbmiller@dbmiller.org> - 1.1.3-1
- Improved dewarping and cropping algorithms.

* Fri Dec 18 2026 Daniel Benjamin Miller <dbmiller@dbmiller.org> - 1.1.2-1
- Fixes issue with session mesh formats.

* Fri Dec 18 2026 Daniel Benjamin Miller <dbmiller@dbmiller.org> - 1.1.1-1
- Improved dewarping and cropping algorithms.

* Tue Dec 15 2026 Daniel Benjamin Miller <dbmiller@dbmiller.org> - 1.1.0-1
- Added option for perspective-only correction.
- Project reopening has been made quicker.
- General algorithm improvements.

* Tue Dec 08 2026 Daniel Benjamin Miller <dbmiller@dbmiller.org> - 1.0.1-1
- Corrected guide and perspective rectangle editing behavior.

* Tue Dec 08 2026 Daniel Benjamin Miller <dbmiller@dbmiller.org> - 1.0.0-2
- Build with gflags-devel on Fedora and libcurl-devel on openSUSE.

* Mon Dec 07 2026 Daniel Benjamin Miller <dbmiller@dbmiller.org> - 1.0.0-1
- Initial release.
