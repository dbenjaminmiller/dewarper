srpm:
	dnf -y install git-core python3 rpm-build
	git config --global --add safe.directory "*"
	python3 packaging/linux/source-packages.py rpm $(basename $(notdir $(spec))) --output build/copr
	cp build/copr/copr/*.src.rpm $(outdir)
