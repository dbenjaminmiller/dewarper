CMAKE ?= cmake
BUILD_DIR ?= build
BUILD_TYPE ?= Release
PREFIX ?= /usr/local
JOBS ?= 2
GUI ?= ON
CMAKE_ARGS ?=
LINUX_PACKAGES ?= build/linux-packages

.PHONY: all configure install clean help deb-src srpm

all: configure
	$(CMAKE) --build "$(BUILD_DIR)" --parallel $(JOBS)

configure:
	$(CMAKE) -S . -B "$(BUILD_DIR)" \
		-DCMAKE_BUILD_TYPE="$(BUILD_TYPE)" \
		-DCMAKE_INSTALL_PREFIX="$(PREFIX)" \
		-DDEWARPER_BUILD_GUI="$(GUI)" -DBUILD_TESTING=OFF $(CMAKE_ARGS)

install: all
	DESTDIR="$(DESTDIR)" $(CMAKE) --install "$(BUILD_DIR)"

clean:
	@if [ -f "$(BUILD_DIR)/CMakeCache.txt" ]; then \
		$(CMAKE) --build "$(BUILD_DIR)" --target clean; \
	fi

help:
	@printf '%s\n' \
		'make                    Configure and build the CLI and GUI.' \
		'make install            Build and install under PREFIX (default /usr/local).' \
		'make clean              Remove compiled files from the build directory.' \
		'make deb-src            Make the unsigned source packages for the PPA.' \
		'make srpm               Make the source packages for the COPR.' \
		'Source package option: LINUX_PACKAGES=build/linux-packages' \
		'Options: BUILD_DIR=build BUILD_TYPE=Release PREFIX=/usr/local JOBS=2 GUI=ON' \
		'Additional CMake options: CMAKE_ARGS="-DOpenCV_DIR=..."' \
		'Packaging install root: DESTDIR=/path/to/staging make install'

deb-src:
	python3 packaging/linux/source-packages.py deb --output "$(LINUX_PACKAGES)"

srpm:
	python3 packaging/linux/source-packages.py rpm --output "$(LINUX_PACKAGES)"
