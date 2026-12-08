# Dewarper

Dewarper takes photographs of pieces of paper and uses their content to flatten them. Dewarper was mainly designed to work with sheet music, but works (to some extent) with text as well. Most pages should dewarp automatically, but some may require adjustment. Once the pages are dewarped and cropped to your liking, you can export the dewarped versions. After exporting, you can use another program to post-process the images for your intended use.

# Installation

## MacOS/Windows

MacOS and Windows downloads are available in the "Releases" tab. The MacOS program and installer-based version of Dewarper on Windows have automatic updates. (A portable version is also available for Windows, but without automatic updates.)

## Linux

Fedora/RPM-based distributions:

```
sudo dnf copr enable dbenjaminmiller/dewarper
sudo dnf install dewarper
```

Ubuntu:

```
sudo apt-add-repository ppa:dbmiller/dewarper
sudo apt install dewarper
```

## Command-line version

`autodewarp` is a command-line program based on the same backend (though without the ability to make graphical edits, preview items, etc.); for information on how to use it, run `autodewarp --help` or `autodewarp-batch --help`. Installing the Linux packages (as described above) will include the command-line utilities. The Windows installer puts the command-line utilities in the same folder where Dewarper is installed; the downloadable portable versions also include copies. To install on Mac, use [Homebrew](https://brew.sh): `brew install dbenjaminmiller/tap/autodewarp`.